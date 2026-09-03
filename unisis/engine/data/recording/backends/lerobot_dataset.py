"""
Recording backend that writes directly through the official LeRobotDataset API.
"""

import inspect
import os
from typing import Any, Dict, List, Optional, Sequence, Type

import numpy as np

from .base import RecordingBackend


def _filter_supported_kwargs(func: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Filter keyword arguments to match a callable's supported parameters."""
    signature = inspect.signature(func)
    if any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    ):
        return dict(kwargs)
    return {key: value for key, value in kwargs.items() if key in signature.parameters}


def _load_lerobot_dataset_class() -> Type[Any]:
    """Import LeRobotDataset lazily so projects without lerobot can still import this module."""
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as exc:
        raise ImportError(
            "LeRobotDatasetBackend requires the 'lerobot' package. "
            "Install it with the project's lerobot-related extras before using this backend."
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
        image_keys: Optional[Sequence[str]] = None,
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
        self.image_keys = list(image_keys or [])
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

        dataset_cls = self._dataset_cls
        features = self.features
        if features is None:
            if frame is None:
                raise RuntimeError(
                    "Cannot initialize LeRobotDataset without either explicit features "
                    "or a first frame to infer them from."
                )
            features = self._infer_features_from_frame(frame)
        common_kwargs = {
            "repo_id": self.repo_id,
            "root": self.root,
            "fps": self.fps,
            "features": features,
            "robot_type": self.robot_type,
            "use_videos": self.use_videos,
            "tolerance_s": self.tolerance_s,
            "batch_encoding_size": self.batch_encoding_size,
            "streaming_encoding": self.streaming_encoding,
            "vcodec": self.vcodec,
        }

        image_writer_kwargs = {
            "image_writer_threads": 4,
            "image_writer_processes": 0,
        }
        common_kwargs.update(image_writer_kwargs)

        if self._resume:
            if not hasattr(dataset_cls, "resume"):
                raise AttributeError(
                    "Configured LeRobotDataset class does not provide resume()."
                )
            self._dataset = dataset_cls.resume(
                **_filter_supported_kwargs(dataset_cls.resume, common_kwargs)
            )
        else:
            if not hasattr(dataset_cls, "create"):
                raise AttributeError(
                    "Configured LeRobotDataset class does not provide create()."
                )
            self._dataset = dataset_cls.create(
                **_filter_supported_kwargs(dataset_cls.create, common_kwargs)
            )

        return self._dataset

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
            frame[f"observation.images.{image_key}"] = self._normalize_image(
                image_value
            )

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

    def finish_episode(self) -> int:
        if self._dataset is None:
            return 0
        dataset = self._dataset

        pending_frames = None
        if hasattr(dataset, "has_pending_frames"):
            pending_frames = dataset.has_pending_frames()

        if pending_frames is False:
            return 0

        episode_data = getattr(getattr(dataset, "writer", None), "episode_buffer", None)
        num_frames = episode_data["size"] if isinstance(episode_data, dict) else 0

        save_kwargs = _filter_supported_kwargs(
            dataset.save_episode, {"parallel_encoding": True}
        )
        dataset.save_episode(**save_kwargs)
        return num_frames

    def record_episode_timing(self, num_frames: int, elapsed_seconds: float) -> None:
        # LeRobotDataset manages timestamps internally based on fps and frame ordering.
        return None

    def export_recordings(
        self,
        starting_episode: int,
        total_episodes: int,
        video_keys: List[str],
        camera_configs: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> str:
        self.finalize()
        return self.root

    def finalize(self) -> None:
        if self._finalized or self._dataset is None:
            return
        self._dataset.finalize()
        self._finalized = True

    def cleanup(self) -> None:
        self.finalize()
