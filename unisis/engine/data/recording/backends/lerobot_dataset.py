"""
Recording backend that writes directly through the official LeRobotDataset API.
"""
import json
import logging
import os
import re
import shutil
import tempfile
from copy import deepcopy
from typing import Any, Dict, List, Optional, Type

import numpy as np

from .base import RecordingBackend

logger = logging.getLogger(__name__)


def _parquet_complete(path: str) -> bool:
    """True when a parquet file has a finished ``PAR1`` footer and readable schema."""
    try:
        size = os.path.getsize(path)
    except OSError:
        return False
    if size < 8:
        return False
    try:
        with open(path, "rb") as handle:
            head = handle.read(4)
            handle.seek(-4, os.SEEK_END)
            tail = handle.read(4)
    except OSError:
        return False
    if head != b"PAR1" or tail != b"PAR1":
        return False
    try:
        import pyarrow.parquet as pq

        pq.read_schema(path)
    except Exception:
        return False
    return True


def drop_interrupted_dataset_files(root: str) -> None:
    """Delete files left by an interrupted writer and rewind ``meta/info.json``.

    Only mutates files on disk when corrupt/unreferenced files or orphan
    episode rows are detected.
    """
    info_path = os.path.join(root, "meta", "info.json")
    if not os.path.isfile(info_path):
        return
    with open(info_path, encoding="utf-8") as handle:
        info = json.load(handle)

    removed: list[str] = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            if not name.endswith(".parquet"):
                continue
            path = os.path.join(dirpath, name)
            if _parquet_complete(path):
                continue
            os.remove(path)
            removed.append(path)

    episodes_dir = os.path.join(root, "meta", "episodes")
    if not os.path.isdir(episodes_dir):
        episode_files = []
    else:
        episode_files = sorted(
            os.path.join(dirpath, name)
            for dirpath, _dirnames, filenames in os.walk(episodes_dir)
            for name in filenames
            if name.endswith(".parquet")
        )
    import pyarrow as pa
    import pyarrow.parquet as pq

    tables: list[Any] = []
    rows: list[dict[str, Any]] = []
    for path in episode_files:
        table = pq.read_table(path)
        tables.append((path, table))
        rows.extend(table.to_pylist())
    rows.sort(key=lambda row: int(row["episode_index"]))

    data_path_tmpl = info.get("data_path") or ""
    kept: list[dict[str, Any]] = []
    expected = 0
    for row in rows:
        if int(row["episode_index"]) != expected:
            break
        if data_path_tmpl:
            rel = data_path_tmpl.format(
                chunk_index=int(row["data/chunk_index"]),
                file_index=int(row["data/file_index"]),
            )
            if not _parquet_complete(os.path.join(root, rel)):
                break
        kept.append(row)
        expected += 1
    kept_ids = {int(row["episode_index"]) for row in kept}

    if len(kept) != len(rows):
        for path, table in tables:
            indices = [
                index
                for index, episode_index in enumerate(
                    table.column("episode_index").to_pylist()
                )
                if int(episode_index) in kept_ids
            ]
            if len(indices) == table.num_rows:
                continue
            if not indices:
                os.remove(path)
            else:
                pq.write_table(table.take(pa.array(indices)), path)
            removed.append(path)

    referenced_data: set[str] = set()
    referenced_videos: set[str] = set()
    video_path_tmpl = info.get("video_path") or ""
    video_keys = [
        key
        for key, spec in (info.get("features") or {}).items()
        if isinstance(spec, dict) and spec.get("dtype") == "video"
    ]
    for row in kept:
        if data_path_tmpl:
            referenced_data.add(
                data_path_tmpl.format(
                    chunk_index=int(row["data/chunk_index"]),
                    file_index=int(row["data/file_index"]),
                )
            )
        if not video_path_tmpl:
            continue
        for key in video_keys:
            chunk_key = f"videos/{key}/chunk_index"
            file_key = f"videos/{key}/file_index"
            if chunk_key not in row or file_key not in row:
                continue
            referenced_videos.add(
                video_path_tmpl.format(
                    video_key=key,
                    chunk_index=int(row[chunk_key]),
                    file_index=int(row[file_key]),
                )
            )

    data_root = os.path.join(root, "data")
    if os.path.isdir(data_root) and data_path_tmpl:
        for dirpath, _dirnames, filenames in os.walk(data_root):
            for name in filenames:
                if not name.endswith(".parquet"):
                    continue
                path = os.path.join(dirpath, name)
                rel = os.path.relpath(path, root).replace(os.sep, "/")
                if rel not in referenced_data:
                    os.remove(path)
                    removed.append(path)

    videos_root = os.path.join(root, "videos")
    if os.path.isdir(videos_root) and video_path_tmpl:
        for dirpath, _dirnames, filenames in os.walk(videos_root):
            for name in filenames:
                if not name.endswith(".mp4"):
                    continue
                path = os.path.join(dirpath, name)
                rel = os.path.relpath(path, root).replace(os.sep, "/")
                if rel not in referenced_videos:
                    os.remove(path)
                    removed.append(path)

    episode_file_re = re.compile(r"episode_(\d+)")
    for sidecar in (
        os.path.join(root, "meta", "scene_init"),
        os.path.join(root, "debug_traces"),
    ):
        if not os.path.isdir(sidecar):
            continue
        for name in os.listdir(sidecar):
            match = episode_file_re.search(name)
            if match is None or int(match.group(1)) in kept_ids:
                continue
            path = os.path.join(sidecar, name)
            if os.path.isfile(path):
                os.remove(path)
                removed.append(path)

    for name in os.listdir(root):
        path = os.path.join(root, name)
        if name.startswith("tmp") and os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)
            removed.append(path)

    total_episodes = len(kept)
    total_frames = int(kept[-1]["dataset_to_index"]) if kept else 0
    splits = {"train": f"0:{total_episodes}"}
    if removed and (
        int(info.get("total_episodes") or 0) != total_episodes
        or int(info.get("total_frames") or 0) != total_frames
        or info.get("splits") != splits
    ):
        info["total_episodes"] = total_episodes
        info["total_frames"] = total_frames
        info["splits"] = splits
        with open(info_path, "w", encoding="utf-8") as handle:
            json.dump(info, handle, indent=4)
            handle.write("\n")

    if removed:
        logger.info(f"[record] dropped {len(removed)} interrupted file(s); "
            f"kept {total_episodes} episodes")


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
        root: Optional[str] = None,
        action_bounds: Optional[tuple] = None,
        language_required: bool = False,
        encoder_queue_maxsize: Optional[int] = None,
        metadata_buffer_size: Optional[int] = None,
        video_files_size_in_mb: Optional[int] = None,
    ):
        self.output_dir = output_dir
        self.repo_id = repo_id
        if not np.isfinite(fps) or fps <= 0 or int(fps) != fps:
            raise ValueError("fps must be a positive integer")
        self.fps = int(fps)
        self.task = task
        self.robot_type = robot_type
        self.use_videos = use_videos
        self.tolerance_s = tolerance_s
        self.batch_encoding_size = batch_encoding_size
        self.streaming_encoding = streaming_encoding
        self.encoder_queue_maxsize = encoder_queue_maxsize
        self.metadata_buffer_size = metadata_buffer_size
        self.video_files_size_in_mb = video_files_size_in_mb
        self.vcodec = vcodec
        self.features = deepcopy(features)
        self.action_bounds = action_bounds
        self.language_required = language_required
        self._dataset_cls = dataset_cls or _load_lerobot_dataset_class()
        self._resume = resume
        self._dataset = None
        self._pending_frames = 0
        self._saved_episodes = []
        self._closed = False
        self._finalized = False
        self._verified = False

        os.makedirs(self.output_dir, exist_ok=True)
        self.root = (
            os.fspath(root)
            if root is not None
            else os.path.join(self.output_dir, self.repo_id)
        )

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
                "names": ["height", "width", "channels"],
            }

        return features

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("Dataset writer has already been closed")

    def _check_metadata(self, metadata) -> None:
        if metadata.fps != self.fps:
            raise ValueError("Dataset fps differs from recording fps")
        for key, feature in (self.features or {}).items():
            actual = metadata.features.get(key, {})
            if (
                tuple(actual.get("shape", ())) != tuple(feature["shape"])
                or actual.get("dtype") != feature["dtype"]
                or actual.get("names") != feature.get("names")
            ):
                raise ValueError(f"Dataset feature contract differs: {key}")

    def _ensure_dataset(self, frame: Optional[Dict[str, Any]] = None) -> Any:
        self._check_open()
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
            "video_backend": "pyav",
        }
        if self.encoder_queue_maxsize is not None:
            common_kwargs["encoder_queue_maxsize"] = int(self.encoder_queue_maxsize)
        if self.metadata_buffer_size is not None:
            common_kwargs["metadata_buffer_size"] = int(self.metadata_buffer_size)
        if self.video_files_size_in_mb is not None:
            common_kwargs["video_files_size_in_mb"] = int(self.video_files_size_in_mb)
        info_path = os.path.join(self.root, "meta", "info.json")
        local_meta = os.path.isfile(info_path)
        if self._resume and local_meta:
            from types import SimpleNamespace

            from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
            from lerobot.utils.constants import DEFAULT_FEATURES

            # Check fps/features contract from info.json before removing interrupted files.
            with open(info_path, encoding="utf-8") as handle:
                raw_info = json.load(handle)
            self._check_metadata(
                SimpleNamespace(
                    fps=raw_info.get("fps"),
                    features=raw_info.get("features") or {},
                )
            )
            drop_interrupted_dataset_files(self.root)
            metadata = LeRobotDatasetMetadata(self.repo_id, root=self.root)
            self._check_metadata(metadata)
            if self.features is None:
                self.features = {
                    k: v
                    for k, v in metadata.features.items()
                    if k not in DEFAULT_FEATURES
                }
            self._dataset = self._dataset_cls.resume(**common_kwargs)
        else:
            features = self.features
            if features is None:
                if frame is None:
                    raise RuntimeError(
                        "Dataset initialization requires features or a first frame"
                    )
                features = self._infer_features_from_frame(frame)
            self.features = deepcopy(features)
            sidecar = self._lift_sidecar_dirs()
            try:
                dataset = self._dataset_cls.create(
                    fps=self.fps,
                    features=features,
                    robot_type=self.robot_type,
                    use_videos=self.use_videos,
                    **common_kwargs,
                )
                self._restore_sidecar_dirs(sidecar)
            except BaseException:
                # The original directory remains authoritative until creation completes.
                if sidecar and os.path.isdir(sidecar):
                    if os.path.isdir(self.root):
                        shutil.rmtree(self.root)
                    os.rename(sidecar, self.root)
                raise
            self._dataset = dataset

        return self._dataset

    def _lift_sidecar_dirs(self) -> str | None:
        """Move pre-created scene_init/traces aside so LeRobot can mkdir the root."""
        if not os.path.isdir(self.root):
            return None
        if os.path.isfile(os.path.join(self.root, "meta", "info.json")):
            return None
        sidecar = tempfile.mkdtemp(
            prefix=os.path.basename(self.root) + ".sidecar-",
            dir=os.path.dirname(self.root),
        )
        os.rmdir(sidecar)
        os.rename(self.root, sidecar)
        return sidecar

    def _restore_sidecar_dirs(self, sidecar: str | None) -> None:
        if not sidecar:
            return
        # Preserve sidecars while retaining the newly generated metadata.
        for directory, _, files in os.walk(sidecar):
            relative = os.path.relpath(directory, sidecar)
            destination = (
                self.root if relative == "." else os.path.join(self.root, relative)
            )
            os.makedirs(destination, exist_ok=True)
            for name in files:
                target = os.path.join(destination, name)
                if os.path.exists(target):
                    raise FileExistsError(
                        f"Dataset creation conflicts with preserved file: {target}"
                    )
                shutil.copy2(os.path.join(directory, name), target)
        shutil.rmtree(sidecar)

    @staticmethod
    def _normalize_numeric_list(value: Any) -> np.ndarray:
        if value is None:
            return np.asarray([], dtype=np.float32)
        if hasattr(value, "tolist"):
            value = value.tolist()
        array = np.asarray(value, dtype=np.float32)
        if array.ndim != 1 or not np.isfinite(array).all():
            raise ValueError("Recorded state and action must be finite numeric vectors")
        return array.copy()

    @staticmethod
    def _normalize_image(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            image = value
        elif hasattr(value, "cpu") and hasattr(value, "numpy"):
            image = value.cpu().numpy()
        else:
            image = np.asarray(value)

        if (
            image.dtype != np.uint8
            or image.ndim != 3
            or image.shape[-1] != 3
            or 0 in image.shape
        ):
            raise ValueError("Recorded cameras must be nonempty uint8 HWC RGB images")
        return image

    def _fit_image(self, feature_key: str, value: Any) -> Any:
        image = self._normalize_image(value)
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
            "action": action,
        }
        if "state" in obs_payload:
            frame["observation.state"] = obs_payload["state"]

        for image_key, image_value in images.items():
            full_key = f"observation.images.{image_key}"
            frame[full_key] = self._fit_image(full_key, image_value)

        return frame

    def start_episode(self, episode: int) -> None:
        self._check_open()
        if self._pending_frames:
            raise RuntimeError(
                "Save or discard the current episode before starting another"
            )

    def record_frame(self, frame: Dict[str, Any]) -> None:
        """Submit a flat LeRobot frame; the official library owns schema and storage."""
        from lerobot.datasets.feature_utils import validate_frame

        self._check_open()
        frame = dict(frame)
        task = frame.get("task")
        if not isinstance(task, str) or (self.language_required and not task.strip()):
            raise ValueError("Recorded frame must contain its task instruction")
        for key in ("action", "observation.state"):
            if key in frame:
                frame[key] = self._normalize_numeric_list(frame[key])
        for key in frame:
            if key.startswith("observation.images."):
                frame[key] = self._normalize_image(frame[key]).copy()
        features = (
            self.features
            if self.features is not None
            else self._infer_features_from_frame(frame)
        )
        validate_frame(frame, features)
        if self.action_bounds is not None:
            low, high = self.action_bounds
            if np.any(frame["action"] < low) or np.any(frame["action"] > high):
                raise ValueError("Applied action exceeds declared task bounds")
        dataset = self._ensure_dataset(frame=frame)
        dataset.add_frame(frame)
        self._pending_frames += 1

    def record_step(
        self,
        observation: Dict[str, Any],
        action: Optional[List[float]],
        language_instruction: Optional[str] = None,
    ) -> None:
        frame = self._frame_from_step(observation, action, language_instruction)
        self.record_frame(frame)

    def discard_episode(self) -> None:
        self._check_open()
        if self._dataset is not None:
            self._dataset.clear_episode_buffer()
        self._pending_frames = 0

    def finish_episode(self) -> int:
        self._check_open()
        if not self._pending_frames:
            return 0
        dataset = self._dataset
        num_frames = self._pending_frames
        boundary = (dataset.num_episodes, dataset.num_frames, num_frames)
        dataset.save_episode(parallel_encoding=False)
        self._saved_episodes.append(boundary)
        self._pending_frames = 0
        return num_frames

    def finalize(self) -> str:
        """Discard unsaved frames, close official writers, and read back saved boundaries."""
        if not self._finalized:
            try:
                try:
                    if self._dataset is not None:
                        self._dataset.clear_episode_buffer()
                except BaseException as exc:
                    if self._dataset is not None:
                        try:
                            self._dataset.finalize()
                        except Exception as cleanup:
                            exc.add_note(f"Dataset close also failed: {cleanup}")
                    raise
                if self._dataset is not None:
                    self._dataset.finalize()
                self._finalized = True
            finally:
                self._closed = True
                self._pending_frames = 0
        if not self._verified and self._saved_episodes:
            loaded = self._dataset_cls(
                self.repo_id, root=self.root, video_backend="pyav"
            )
            last_episode, offset, size = self._saved_episodes[-1]
            if len(loaded) != offset + size or loaded.num_episodes != last_episode + 1:
                raise ValueError("Saved frame/episode counts differ from recording")
            self._check_metadata(loaded)
            for episode, offset, size in self._saved_episodes:
                for index in {offset, offset + size - 1}:
                    frame = loaded[index]
                    if int(frame["episode_index"]) != episode:
                        raise ValueError(
                            "Saved episode boundaries differ from recording"
                        )
                    for key, feature in self.features.items():
                        array = np.asarray(frame[key])
                        shape = tuple(feature["shape"])
                        if feature["dtype"] in {"image", "video"}:
                            shape = (shape[2], shape[0], shape[1])
                        else:
                            array = np.atleast_1d(array)
                        if array.shape != shape or not np.isfinite(array).all():
                            raise ValueError(
                                f"Saved feature violates recording contract: {key}"
                            )
            self._verified = True
        return self.root
