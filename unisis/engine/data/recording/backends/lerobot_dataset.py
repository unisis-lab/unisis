"""
Recording backend that writes directly through the official LeRobotDataset API.

Standard Unisis VLA path: prefer constructing this via
``unisis.engine.data.recording.RecordingSpec`` /
``register_standard_recorder`` so features, camera keys, and video dtype match
SmolVLA / LeRobotDataset v3.
"""

from __future__ import annotations

import inspect
import os
from typing import Any, Dict, List, Optional, Sequence, Type

import numpy as np

from ..schema import image_feature_key, normalize_camera_key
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


def _parquet_footer_ok(path: str) -> bool:
    """True if file ends with Parquet magic ``PAR1`` (truncated writes fail this)."""
    try:
        size = os.path.getsize(path)
        if size < 8:
            return False
        with open(path, "rb") as fh:
            fh.seek(-4, os.SEEK_END)
            return fh.read(4) == b"PAR1"
    except OSError:
        return False


def _quarantine_corrupt_lerobot_shards(root: str) -> list[str]:
    """Move truncated parquet/video shards aside and rewrite ``meta/info.json``.

    Abrupt process kill during ``save_episode`` can leave ``file-00N.parquet``
    without a footer; LeRobot ``resume()`` then crashes. Quarantine those shards
    and shrink totals to whatever episode meta still loads.
    """
    import shutil
    import time

    moved: list[str] = []
    if not os.path.isdir(root):
        return moved

    stamp = time.strftime("%Y%m%d-%H%M%S")
    quarantine = os.path.join(root, f"_corrupted_interrupted_{stamp}")

    def _move(src: str) -> None:
        if not os.path.isfile(src):
            return
        os.makedirs(quarantine, exist_ok=True)
        dest = os.path.join(quarantine, os.path.relpath(src, root).replace(os.sep, "__"))
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.move(src, dest)
        moved.append(src)

    # Episode meta + data parquet
    for sub in (
        os.path.join(root, "meta", "episodes"),
        os.path.join(root, "data"),
    ):
        if not os.path.isdir(sub):
            continue
        for dirpath, _dirnames, filenames in os.walk(sub):
            for name in filenames:
                if not name.endswith(".parquet"):
                    continue
                path = os.path.join(dirpath, name)
                if not _parquet_footer_ok(path):
                    _move(path)

    if not moved:
        return moved

    # Orphan video files whose sibling data parquet was removed (same file-xxx index).
    bad_stems = set()
    for src in moved:
        base = os.path.basename(src)
        if base.startswith("file-") and base.endswith(".parquet"):
            bad_stems.add(base[: -len(".parquet")])  # file-002
    videos_root = os.path.join(root, "videos")
    if bad_stems and os.path.isdir(videos_root):
        for dirpath, _dirnames, filenames in os.walk(videos_root):
            for name in filenames:
                if not name.endswith(".mp4"):
                    continue
                stem = name[: -len(".mp4")]
                if stem in bad_stems:
                    _move(os.path.join(dirpath, name))

    # Drop incomplete PNG buffers from a kill mid-episode.
    images_root = os.path.join(root, "images")
    if os.path.isdir(images_root):
        for dirpath, dirnames, _filenames in os.walk(images_root):
            for d in list(dirnames):
                if d.startswith("episode-"):
                    _move_dir = os.path.join(dirpath, d)
                    os.makedirs(quarantine, exist_ok=True)
                    dest = os.path.join(
                        quarantine, os.path.relpath(_move_dir, root).replace(os.sep, "__")
                    )
                    shutil.move(_move_dir, dest)
                    moved.append(_move_dir)

    # Recount from remaining episode meta.
    try:
        import pyarrow.parquet as pq
    except Exception:
        print(
            f"[RECORD] quarantined {len(moved)} corrupt path(s) under {quarantine}; "
            "could not recount episodes (pyarrow missing)",
            flush=True,
        )
        return moved

    episodes_dir = os.path.join(root, "meta", "episodes")
    total_episodes = 0
    total_frames = 0
    if os.path.isdir(episodes_dir):
        paths = []
        for dirpath, _dirnames, filenames in os.walk(episodes_dir):
            for name in filenames:
                if name.endswith(".parquet"):
                    paths.append(os.path.join(dirpath, name))
        for path in sorted(paths):
            if not _parquet_footer_ok(path):
                continue
            try:
                table = pq.read_table(path)
            except Exception:
                _move(path)
                continue
            total_episodes += table.num_rows
            if "length" in table.column_names:
                total_frames += sum(int(x) for x in table.column("length").to_pylist())

    info_path = os.path.join(root, "meta", "info.json")
    if os.path.isfile(info_path):
        import json

        try:
            with open(info_path, encoding="utf-8") as fh:
                info = json.load(fh)
            info["total_episodes"] = int(total_episodes)
            info["total_frames"] = int(total_frames)
            info["splits"] = {"train": f"0:{int(total_episodes)}"}
            with open(info_path, "w", encoding="utf-8") as fh:
                json.dump(info, fh, indent=4)
                fh.write("\n")
                fh.flush()
                os.fsync(fh.fileno())
        except Exception as exc:
            print(f"[RECORD] failed to rewrite info.json after quarantine: {exc}", flush=True)

    print(
        f"[RECORD] interrupted write left corrupt shards — quarantined {len(moved)} "
        f"path(s) → {quarantine}; kept {total_episodes} intact episode(s), "
        f"{total_frames} frames. Resume will append from there.",
        flush=True,
    )
    return moved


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
        use_videos: bool = True,
        image_keys: Optional[Sequence[str]] = None,
        tolerance_s: float = 1e-4,
        batch_encoding_size: int = 1,
        streaming_encoding: bool = False,
        vcodec: str = "libsvtav1",
        dataset_cls: Optional[Type[Any]] = None,
        resume: bool = False,
        require_state: bool = True,
    ):
        self.output_dir = output_dir
        self.repo_id = repo_id
        self.fps = int(fps)
        self.task = task
        self.robot_type = robot_type
        self.use_videos = bool(use_videos)
        self.image_keys = [normalize_camera_key(k) for k in (image_keys or [])]
        self.tolerance_s = tolerance_s
        self.batch_encoding_size = batch_encoding_size
        self.streaming_encoding = streaming_encoding
        self.vcodec = vcodec
        self.features = features
        self.require_state = bool(require_state)
        self._dataset_cls = dataset_cls or _load_lerobot_dataset_class()
        self._resume = resume
        self._dataset = None
        self._current_episode = None
        self._finalized = False
        self._state_dim: Optional[int] = None
        self._action_dim: Optional[int] = None

        if self.features is not None:
            self._cache_dims_from_features(self.features)

        os.makedirs(self.output_dir, exist_ok=True)
        self.root = os.path.join(self.output_dir, self.repo_id)

    def _cache_dims_from_features(self, features: Dict[str, Dict[str, Any]]) -> None:
        self._image_hw_by_key: Dict[str, tuple[int, int]] = {}
        for key, meta in features.items():
            if not key.startswith("observation.images."):
                continue
            shape = meta.get("shape") if isinstance(meta, dict) else None
            if isinstance(shape, (list, tuple)) and len(shape) >= 2:
                self._image_hw_by_key[key] = (int(shape[0]), int(shape[1]))
        state = features.get("observation.state")
        action = features.get("action")
        if state is not None:
            shape = state.get("shape")
            if shape is not None and len(shape) >= 1:
                self._state_dim = int(shape[0])
        if action is not None:
            shape = action.get("shape")
            if shape is not None and len(shape) >= 1:
                self._action_dim = int(shape[0])

    def _infer_features_from_frame(
        self, frame: Dict[str, Any]
    ) -> Dict[str, Dict[str, Any]]:
        if "action" not in frame:
            raise ValueError("Cannot infer features: frame missing 'action'")
        features: Dict[str, Dict[str, Any]] = {
            "action": {
                "dtype": "float32",
                "shape": tuple(np.asarray(frame["action"]).shape),
                "names": None,
                "fps": self.fps,
            },
        }
        if "observation.state" in frame:
            features["observation.state"] = {
                "dtype": "float32",
                "shape": tuple(np.asarray(frame["observation.state"]).shape),
                "names": None,
                "fps": self.fps,
            }

        for key, value in frame.items():
            if not key.startswith("observation.images."):
                continue
            # Normalize / reject truncated keys.
            short = normalize_camera_key(key)
            full = image_feature_key(short)
            arr = np.asarray(value)
            if arr.ndim != 3 or arr.shape[-1] != 3:
                raise ValueError(
                    f"{full} must be HxWx3 RGB, got shape {getattr(arr, 'shape', None)}"
                )
            features[full] = {
                "dtype": "video" if self.use_videos else "image",
                "shape": tuple(arr.shape),
                "names": ["height", "width", "channels"],
            }

        return features

    def _dataset_info_path(self) -> str:
        return os.path.join(self.root, "meta", "info.json")

    def _existing_dataset_ready(self) -> bool:
        return os.path.isfile(self._dataset_info_path())

    def _retire_stale_root(self) -> None:
        """Move a non-dataset leftover root aside so create() can mkdir."""
        import time

        if not os.path.exists(self.root):
            return
        bak = f"{self.root}.stale-{time.strftime('%Y%m%d-%H%M%S')}"
        os.rename(self.root, bak)
        print(
            f"[RECORD] moved incomplete dataset root aside → {bak}",
            flush=True,
        )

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
            self.features = features
            self._cache_dims_from_features(features)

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

        # Local-only recording: never call Hugging Face Hub (SSL/proxy kills demos).
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"

        local_ready = self._existing_dataset_ready()
        # ``resume=True`` only means "append if a local dataset exists".
        use_resume = bool(local_ready)
        if self._resume and not local_ready:
            print(
                f"[RECORD] no local dataset at {self.root} — creating fresh "
                "(will not contact Hugging Face Hub)",
                flush=True,
            )
        elif use_resume:
            print(
                f"[RECORD] local dataset found at {self.root} — resuming "
                "(appending episodes, Hub offline)",
                flush=True,
            )
        if not use_resume and os.path.exists(self.root):
            self._retire_stale_root()

        if use_resume:
            if not hasattr(dataset_cls, "resume"):
                raise AttributeError(
                    "Configured LeRobotDataset class does not provide resume()."
                )
            # Kill mid-save leaves truncated parquet; quarantine so resume works.
            _quarantine_corrupt_lerobot_shards(self.root)
            try:
                self._dataset = dataset_cls.resume(
                    **_filter_supported_kwargs(dataset_cls.resume, common_kwargs)
                )
            except Exception as exc:
                _quarantine_corrupt_lerobot_shards(self.root)
                if not self._existing_dataset_ready():
                    print(
                        f"[RECORD] resume failed ({type(exc).__name__}: {exc}); "
                        "local meta unusable — creating a new dataset",
                        flush=True,
                    )
                    if os.path.exists(self.root):
                        self._retire_stale_root()
                    if not hasattr(dataset_cls, "create"):
                        raise
                    self._dataset = dataset_cls.create(
                        **_filter_supported_kwargs(dataset_cls.create, common_kwargs)
                    )
                else:
                    print(
                        f"[RECORD] resume failed ({type(exc).__name__}: {exc}); "
                        "retried quarantine — attempting resume again",
                        flush=True,
                    )
                    self._dataset = dataset_cls.resume(
                        **_filter_supported_kwargs(dataset_cls.resume, common_kwargs)
                    )
        else:
            if not hasattr(dataset_cls, "create"):
                raise AttributeError(
                    "Configured LeRobotDataset class does not provide create()."
                )
            try:
                self._dataset = dataset_cls.create(
                    **_filter_supported_kwargs(dataset_cls.create, common_kwargs)
                )
            except FileExistsError:
                if self._existing_dataset_ready() and hasattr(dataset_cls, "resume"):
                    print(
                        f"[RECORD] create hit existing root {self.root} — resuming",
                        flush=True,
                    )
                    _quarantine_corrupt_lerobot_shards(self.root)
                    self._dataset = dataset_cls.resume(
                        **_filter_supported_kwargs(dataset_cls.resume, common_kwargs)
                    )
                else:
                    self._retire_stale_root()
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
    def _resize_hw(image: np.ndarray, height: int, width: int) -> np.ndarray:
        if int(image.shape[0]) == int(height) and int(image.shape[1]) == int(width):
            return image
        try:
            import cv2

            return cv2.resize(image, (int(width), int(height)), interpolation=cv2.INTER_AREA)
        except Exception:
            from PIL import Image

            return np.asarray(
                Image.fromarray(image).resize((int(width), int(height)), Image.BILINEAR)
            )

    def _normalize_image(self, value: Any, *, feature_key: Optional[str] = None) -> Any:
        if value is None:
            return None
        if isinstance(value, np.ndarray):
            image = value
        elif hasattr(value, "cpu") and hasattr(value, "numpy"):
            image = value.cpu().numpy()
        else:
            image = np.asarray(value)

        if image.ndim == 4 and image.shape[0] == 1:
            image = image[0]
        if image.ndim == 3 and image.shape[-1] == 4:
            image = image[..., :3]

        if image.dtype != np.uint8:
            # Float images in [0,1] → uint8; otherwise clip cast.
            if np.issubdtype(image.dtype, np.floating) and float(np.nanmax(image)) <= 1.0:
                image = (np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
            else:
                image = np.clip(image, 0, 255).astype(np.uint8)

        hw = getattr(self, "_image_hw_by_key", {}).get(feature_key) if feature_key else None
        if hw is not None:
            image = self._resize_hw(image, hw[0], hw[1])
        return image
    def _frame_from_step(
        self,
        observation: Dict[str, Any],
        action: Optional[List[float]],
        language_instruction: Optional[str] = None,
    ) -> Dict[str, Any]:
        obs_payload = observation.get("observation", observation)
        images = obs_payload.get("images", {}) or {}

        frame: Dict[str, Any] = {
            "task": language_instruction
            or observation.get("language_instruction")
            or self.task,
            "action": self._normalize_numeric_list(action),
        }
        if "state" in obs_payload:
            frame["observation.state"] = self._normalize_numeric_list(
                obs_payload["state"]
            )
        elif self.require_state:
            raise ValueError(
                "Standard LeRobot recording requires observation.state "
                "(provide observation_state_provider / collector state)."
            )

        if self._action_dim is not None and int(frame["action"].shape[0]) != self._action_dim:
            raise ValueError(
                f"action dim {frame['action'].shape[0]} != features action dim "
                f"{self._action_dim}"
            )
        if (
            self._state_dim is not None
            and "observation.state" in frame
            and int(frame["observation.state"].shape[0]) != self._state_dim
        ):
            raise ValueError(
                f"observation.state dim {frame['observation.state'].shape[0]} != "
                f"features state dim {self._state_dim}"
            )

        # Prefer declared image_keys order; still accept extras from collector.
        keys = list(self.image_keys) if self.image_keys else list(images.keys())
        for image_key in keys:
            short = normalize_camera_key(image_key)
            if short not in images:
                raise ValueError(
                    f"Missing image for camera key {short!r}; "
                    f"collector images={list(images.keys())}"
                )
            full = image_feature_key(short)
            frame[full] = self._normalize_image(images[short], feature_key=full)

        for image_key, image_value in images.items():
            short = normalize_camera_key(image_key)
            full = image_feature_key(short)
            if full not in frame:
                frame[full] = self._normalize_image(image_value, feature_key=full)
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
        # Best-effort durability: flush info.json so a kill loses at most the
        # in-flight episode, not the ability to resume prior ones.
        info_path = os.path.join(self.root, "meta", "info.json")
        try:
            if os.path.isfile(info_path):
                with open(info_path, "rb") as fh:
                    os.fsync(fh.fileno())
        except OSError:
            pass
        return num_frames

    def discard_episode(self) -> None:
        """Drop the in-progress episode buffer without writing a parquet/video shard."""
        if self._dataset is None:
            return
        dataset = self._dataset
        if hasattr(dataset, "clear_episode_buffer"):
            dataset.clear_episode_buffer(delete_images=True)
            return
        writer = getattr(dataset, "writer", None)
        buf = getattr(writer, "episode_buffer", None)
        if isinstance(buf, dict):
            buf.clear()
            buf["size"] = 0
        self._current_episode = None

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
