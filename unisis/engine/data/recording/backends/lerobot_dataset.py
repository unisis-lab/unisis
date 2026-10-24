"""
Recording backend that writes directly through the official LeRobotDataset API.
"""

import os
import shutil
from typing import Any, Dict, List, Optional, Type

import numpy as np

from .base import RecordingBackend


def _load_lerobot_dataset_class() -> Type[Any]:
    """Import LeRobotDataset lazily so projects without lerobot can still import this module."""
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as exc:
        raise ImportError(
            "LeRobotDatasetBackend requires the 'lerobot' package. "
            "Run 'uv sync' to install LeRobot dataset dependencies."
        ) from exc

    return LeRobotDataset


class LeRobotDatasetBackend(RecordingBackend):
    """Recording backend that writes frames directly to LeRobotDataset."""

    def __init__(
        self,
        output_dir: str,
        repo_id: str,
        fps: int,
        task: str = "",
        robot_type: str = "unknown",
        features: Optional[Dict[str, Dict[str, Any]]] = None,
        use_videos: bool = False,
        tolerance_s: float = 1e-4,
        batch_encoding_size: int = 1,
        streaming_encoding: bool = False,
        vcodec: str = "libsvtav1",
        dataset_cls: Optional[Type[Any]] = None,
        resume: bool = False,
    ):
        self.output_dir = output_dir
        self.repo_id = repo_id
        self.fps = fps
        self.task = task
        self.robot_type = robot_type
        self.use_videos = use_videos
        self.tolerance_s = tolerance_s
        self.batch_encoding_size = batch_encoding_size
        self.streaming_encoding = streaming_encoding
        self.vcodec = vcodec
        self.features = features
        self._dataset_cls = dataset_cls or _load_lerobot_dataset_class()
        self._resume = resume
        self._dataset = None
        self._current_episode = None
        self._finalized = False

        os.makedirs(self.output_dir, exist_ok=True)
        self.root = os.path.join(self.output_dir, self.repo_id)

    def _infer_features_from_frame(
        self, frame: Dict[str, Any]
    ) -> Dict[str, Dict[str, Any]]:
        features = {
            "action": {
                "dtype": "float32",
                "shape": tuple(frame["action"].shape),
                "names": None,
            },
        }
        if "observation.state" in frame:
            features["observation.state"] = {
                "dtype": "float32",
                "shape": tuple(frame["observation.state"].shape),
                "names": None,
            }

        for key, value in frame.items():
            if not key.startswith("observation.images."):
                continue
            features[key] = {
                "dtype": "video" if self.use_videos else "image",
                "shape": tuple(value.shape),
                "names": ["height", "width", "channel"],
            }

        return features

    def _ensure_dataset(self, frame: Optional[Dict[str, Any]] = None) -> Any:
        if self._dataset is not None:
            return self._dataset

        from lerobot.configs.video import RGBEncoderConfig

        common_kwargs = {
            "repo_id": self.repo_id,
            "root": self.root,
            "tolerance_s": self.tolerance_s,
            "batch_encoding_size": self.batch_encoding_size,
            "streaming_encoding": self.streaming_encoding,
            "rgb_encoder": RGBEncoderConfig(vcodec=self.vcodec),
            "image_writer_threads": 4,
            "image_writer_processes": 0,
        }
        local_meta = os.path.isfile(os.path.join(self.root, "meta", "info.json"))
        if self._resume and local_meta:
            self._dataset = self._dataset_cls.resume(**common_kwargs)
        else:
            sidecar = self._lift_sidecar_dirs()
            features = self.features
            if features is None:
                if frame is None:
                    raise RuntimeError(
                        "Cannot initialize LeRobotDataset without either explicit features "
                        "or a first frame to infer them from."
                    )
                features = self._infer_features_from_frame(frame)
            self._dataset = self._dataset_cls.create(
                fps=self.fps,
                features=features,
                robot_type=self.robot_type,
                use_videos=self.use_videos,
                **common_kwargs,
            )
            self._restore_sidecar_dirs(sidecar)

        return self._dataset

    def _lift_sidecar_dirs(self) -> str | None:
        """Move pre-created scene_init/traces aside so LeRobot can mkdir the root."""
        if not os.path.isdir(self.root):
            return None
        if os.path.isfile(os.path.join(self.root, "meta", "info.json")):
            return None
        sidecar = self.root + ".sidecar"
        if os.path.isdir(sidecar):
            shutil.rmtree(sidecar)
        os.rename(self.root, sidecar)
        return sidecar

    def _restore_sidecar_dirs(self, sidecar: str | None) -> None:
        if not sidecar or not os.path.isdir(sidecar):
            return
        for name in ("meta", "debug_traces"):
            src = os.path.join(sidecar, name)
            if not os.path.isdir(src):
                continue
            dst = os.path.join(self.root, name)
            os.makedirs(dst, exist_ok=True)
            for entry in os.listdir(src):
                src_entry = os.path.join(src, entry)
                dst_entry = os.path.join(dst, entry)
                if os.path.exists(dst_entry):
                    continue
                shutil.move(src_entry, dst_entry)
        shutil.rmtree(sidecar, ignore_errors=True)

    @staticmethod
    def _normalize_numeric_list(value: Any) -> np.ndarray:
        if value is None:
            return np.asarray([], dtype=np.float32)
        if hasattr(value, "tolist"):
            value = value.tolist()
        if isinstance(value, tuple):
            value = list(value)
        if not isinstance(value, list):
            return np.asarray([float(value)], dtype=np.float32)
        return np.asarray([float(item) for item in value], dtype=np.float32)

    @staticmethod
    def _normalize_image(value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, np.ndarray):
            image = value
        elif hasattr(value, "cpu") and hasattr(value, "numpy"):
            image = value.cpu().numpy()
        else:
            image = np.asarray(value)

        if image.dtype != np.uint8:
            image = image.astype(np.uint8)
        return image

    def _fit_image(self, feature_key: str, value: Any) -> Any:
        image = self._normalize_image(value)
        if image is None:
            return None
        shape = (self.features or {}).get(feature_key, {}).get("shape")
        if not shape or len(shape) < 2:
            return image
        height, width = int(shape[0]), int(shape[1])
        if int(image.shape[0]) == height and int(image.shape[1]) == width:
            return image
        import cv2

        return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)

    def _frame_from_step(
        self,
        observation: Dict[str, Any],
        action: Optional[List[float]],
        language_instruction: Optional[str] = None,
    ) -> Dict[str, Any]:
        obs_payload = observation.get("observation", observation)
        images = obs_payload.get("images", {})

        frame = {
            "task": language_instruction
            or observation.get("language_instruction")
            or self.task,
            "action": self._normalize_numeric_list(action),
        }
        if "state" in obs_payload:
            frame["observation.state"] = self._normalize_numeric_list(
                obs_payload["state"]
            )

        for image_key, image_value in images.items():
            full_key = f"observation.images.{image_key}"
            frame[full_key] = self._fit_image(full_key, image_value)

        return frame

    def start_episode(self, episode: int) -> None:
        self._current_episode = episode

    def record_step(
        self,
        observation: Dict[str, Any],
        action: Optional[List[float]],
        language_instruction: Optional[str] = None,
    ) -> None:
        frame = self._frame_from_step(observation, action, language_instruction)
        dataset = self._ensure_dataset(frame=frame)
        dataset.add_frame(frame)

    def discard_episode(self) -> None:
        dataset = self._dataset
        if dataset is None:
            return
        clear = getattr(dataset, "clear_episode_buffer", None)
        if callable(clear) and dataset.has_pending_frames():
            clear(delete_images=True)

    def finish_episode(self) -> int:
        if self._dataset is None:
            return 0
        dataset = self._dataset

        if not dataset.has_pending_frames():
            return 0
        num_frames = dataset.writer.episode_buffer["size"]
        dataset.save_episode(parallel_encoding=True)
        return num_frames

    def finalize(self) -> str:
        if not self._finalized and self._dataset is not None:
            self._dataset.finalize()
            self._finalized = True
        return self.root
