"""
Lerobot format exporter for robot learning datasets.
https://huggingface.co/docs/lerobot/lerobot-dataset-v3

v3 has three pillars:
1. Tabular data:
    Low‑dimensional, high‑frequency signals (states, actions, timestamps) stored in Apache Parquet.
    Access is memory‑mapped or streamed via the datasets stack.
2. Visual data:
    Camera frames concatenated and encoded into MP4.
    Frames from the same episode are grouped; videos are sharded per camera for practical sizes.
3. Metadata:
    JSON/Parquet records describing schema (feature names, dtypes, shapes), frame rates, normalization stats, and episode segmentation (start/end offsets into shared Parquet/MP4 files).

Directory layout (simplified):
- meta/info.json: canonical schema (features, shapes/dtypes), FPS, codebase version, and path templates to locate data/video shards.
- meta/stats.json: global feature statistics (mean/std/min/max) used for normalization; exposed as dataset.meta.stats.
- meta/tasks.jsonl: natural‑language task descriptions mapped to integer IDs for task‑conditioned policies.
- meta/episodes/: per‑episode records (lengths, tasks, offsets) stored as chunked Parquet for scalability.
- data/: frame‑by‑frame Parquet shards; each file typically contains many episodes.
- videos/: MP4 shards per camera; each file typically contains many episodes.

Data Example:
https://huggingface.co/datasets/lerobot/pusht
https://huggingface.co/datasets/yaak-ai/L2D-v3
"""

import json
import os
from typing import Any, Dict, List, Optional, Tuple


class LerobotExporter:
    """Exports recorded data in lerobot-compatible format."""

    # Default features schema
    DEFAULT_FEATURES = {
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "observation.state": {"dtype": "float32", "shape": [-1], "names": None},
        "observation.images": {"dtype": "video", "shape": [448, 448, 3], "names": None},
        "action": {"dtype": "float32", "shape": [-1], "names": None},
    }

    def __init__(
        self,
        repo_id: Optional[str] = None,
        hub_token: Optional[str] = None,
    ):
        """
        Initialize lerobot exporter.

        Args:
            repo_id: HuggingFace repository ID (e.g., "user/dataset")
            hub_token: HuggingFace authentication token
        """
        self.repo_id = repo_id
        self.hub_token = hub_token

    def export(
        self,
        frames: List[Dict[str, Any]],
        output_dir: str,
        repo_id: str = "unisis/dataset",
        fps: int = 60,
        video_key: str = "observation.images",
        episode_index: int = 0,
        video_path: Optional[str] = None,
        video_width: int = 96,
        video_height: int = 96,
        video_channels: int = 3,
        append: bool = False,
        total_episodes_so_far: int = 0,
        total_frames_so_far: int = 0,
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Export frames to lerobot format.

        Args:
            frames: List of frame dictionaries from DataRecorder
            output_dir: Output directory for dataset
            repo_id: Dataset name (format: namespace/repo_name)
            fps: Frame rate for video
            video_key: Key name for video (e.g., "observation.images", "observation.image")
            episode_index: Episode index
            video_path: Optional path to video file for calculating timestamps
            video_width: Video frame width (default: 96)
            video_height: Video frame height (default: 96)
            video_channels: Video frame channels (default: 3, use 1 for grayscale)
            append: If True, append to existing dataset (for multi-episode export)
            total_episodes_so_far: Number of episodes already exported (for calculating offsets)
            total_frames_so_far: Number of frames already exported (for calculating offsets)

        Returns:
            Tuple of (output_path, metadata)
        """
        import math

        # Constants
        CHUNK_SIZE = 1000  # Episodes per chunk (lerobot default)

        # Parse repo_id to get namespace and name
        parts = repo_id.split("/")
        dataset_name = parts[-1] if parts else "dataset"

        # Create output structure (lerobot format)
        dataset_dir = os.path.join(output_dir, repo_id)
        data_dir = os.path.join(dataset_dir, "data")
        meta_dir = os.path.join(dataset_dir, "meta")
        videos_dir = os.path.join(dataset_dir, "videos")

        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(meta_dir, exist_ok=True)
        os.makedirs(videos_dir, exist_ok=True)

        # Calculate chunk
        chunk_index = episode_index // CHUNK_SIZE

        # Calculate dataset_from_index for this episode (cumulative offset)
        dataset_from_index = total_frames_so_far
        dataset_to_index = total_frames_so_far + len(frames)

        # Create chunk directories
        chunk_data_dir = os.path.join(data_dir, f"chunk-{chunk_index:03d}")
        # Lerobot format: videos/{video_key}/chunk-XXX/file-XXX.mp4
        chunk_videos_dir = os.path.join(
            videos_dir, video_key, f"chunk-{chunk_index:03d}"
        )

        os.makedirs(chunk_data_dir, exist_ok=True)
        os.makedirs(chunk_videos_dir, exist_ok=True)

        # Check if video data exists
        has_video = video_path is not None and os.path.exists(video_path)
        video_chunk_index = chunk_index if has_video else 0
        video_file_index = 0
        from_timestamp = 0.0
        # to_timestamp should be the last valid timestamp (inclusive), not exclusive end
        # For 100 frames at 60fps: last frame (99) is at timestamp 99/60 = 1.65s
        to_timestamp = (len(frames) - 1) / fps if has_video and len(frames) > 0 else 0.0

        # Process frames to lerobot format
        lerobot_data = self._convert_frames(
            frames,
            videos_dir=videos_dir,
            episode_index=episode_index,
            chunk_index=chunk_index,
            video_key=video_key,
            video_chunk_index=video_chunk_index,
            video_file_index=video_file_index,
            from_timestamp=from_timestamp,
            to_timestamp=to_timestamp,
            has_video=has_video,
        )

        # Save data as parquet (video metadata is stored in episodes parquet, not here)
        output_path = self._save_dataset(
            lerobot_data,
            chunk_data_dir,
            dataset_name,
            episode_index,
            chunk_index,
            append=append,
        )

        # Save meta files (including video metadata in episodes parquet)
        self._save_meta_files(
            frames=frames,
            meta_dir=meta_dir,
            dataset_name=dataset_name,
            repo_id=repo_id,
            num_frames=len(lerobot_data),
            episode_index=episode_index,
            fps=fps,
            video_key=video_key,
            chunk_index=chunk_index,
            has_video=has_video,
            video_chunk_index=video_chunk_index,
            video_file_index=video_file_index,
            from_timestamp=from_timestamp,
            to_timestamp=to_timestamp,
            dataset_from_index=dataset_from_index,
            dataset_to_index=dataset_to_index,
            total_episodes_so_far=total_episodes_so_far,
            total_frames_so_far=total_frames_so_far,
            append=append,
            video_width=video_width,
            video_height=video_height,
            video_channels=video_channels,
        )

        return output_path, {}

    def _convert_frames(
        self,
        frames: List[Dict[str, Any]],
        videos_dir: str = "",
        episode_index: int = 0,
        chunk_index: int = 0,
        video_key: str = "observation.images",
        video_chunk_index: int = 0,
        video_file_index: int = 0,
        from_timestamp: float = 0.0,
        to_timestamp: float = 0.0,
        has_video: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Convert recorded frames to lerobot format.

        Args:
            frames: List of frame dictionaries or FrameData objects
            videos_dir: Directory for video files
            episode_index: Episode index
            chunk_index: Chunk index for organizing parquet files
            video_key: Key name for video field (e.g., "observation.images")
            video_chunk_index: Chunk index for video files
            video_file_index: File index within video chunk
            from_timestamp: Start timestamp in video file (seconds)
            to_timestamp: End timestamp in video file (seconds)
            has_video: Whether video data is present

        Returns:
            List of lerobot-formatted samples
        """
        lerobot_samples = []
        global_index = 0
        frame_duration = 1.0 / 60.0  # Assume 60fps by default

        for i, frame in enumerate(frames):
            # Convert FrameData to dict if needed
            if hasattr(frame, "to_dict"):
                frame = frame.to_dict()

            observation = frame.get("observation", {})
            action = frame.get("action", [])
            timestamp = frame.get("timestamp", 0.0)
            language_instruction = frame.get("language_instruction", "")

            # Create sample in lerobot format
            # Use episode_index from frame data if available, otherwise use parameter
            frame_episode_index = frame.get("_episode_index", episode_index)
            sample = {
                "frame_index": frame.get("frame_index", i),
                "timestamp": timestamp,
                "episode_index": frame_episode_index,
                "index": global_index,
                "task_index": 0,  # Default task index, can be updated based on language_instruction
                "action": action,
                "language_instruction": language_instruction,
            }

            # Note: video metadata (chunk_index, file_index, from_timestamp, to_timestamp)
            # is stored in meta/episodes parquet, not in data parquet

            # Add observation state (flatten if dict)
            state = observation.get("state", {})
            if isinstance(state, dict):
                # Flatten state values
                state_values = []
                for v in state.values():
                    if isinstance(v, list):
                        state_values.extend(v)
                    else:
                        state_values.append(v)
                sample["observation.state"] = state_values
            else:
                sample["observation.state"] = state if isinstance(state, list) else []

            # Note: Video metadata (chunk_index, file_index, from_timestamp, to_timestamp)
            # is stored in meta/episodes parquet, NOT in data parquet.
            # The data parquet should NOT contain the video field.

            lerobot_samples.append(sample)
            global_index += 1

        return lerobot_samples

    def _save_dataset(
        self,
        data: List[Dict[str, Any]],
        dataset_dir: str,
        dataset_name: str,
        episode_index: int = 0,
        chunk_index: int = 0,
        append: bool = False,
    ) -> str:
        """
        Save dataset to directory in lerobot format.

        Args:
            data: List of lerobot-formatted samples
            dataset_dir: Output directory
            dataset_name: Dataset name
            episode_index: Episode index for naming
            chunk_index: Chunk index for organizing files
            append: If True, append to existing parquet file

        Returns:
            Path to output file
        """
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq

            # Save as Parquet (lerobot default format)
            # Use chunk/file pattern: chunk-XXX/file-XXX.parquet
            output_path = os.path.join(dataset_dir, f"file-{chunk_index:03d}.parquet")

            if not data:
                # Empty dataset - create empty table with proper schema
                fields = [
                    ("frame_index", pa.int64()),
                    ("timestamp", pa.float32()),
                    ("episode_index", pa.int64()),
                    ("index", pa.int64()),
                    ("task_index", pa.int64()),
                    ("action", pa.list_(pa.float32())),
                    ("language_instruction", pa.string()),
                    ("observation.state", pa.list_(pa.float32())),
                ]
                schema = pa.schema(fields)
                table = pa.Table.from_pydict(
                    {
                        "frame_index": [],
                        "timestamp": [],
                        "episode_index": [],
                        "index": [],
                        "task_index": [],
                        "action": [],
                        "language_instruction": [],
                        "observation.state": [],
                    },
                    schema=schema,
                )
                pq.write_table(table, output_path)
                return output_path

            # Collect all keys and their types from all samples
            all_keys = set()
            for sample in data:
                all_keys.update(sample.keys())

            # Build column data (video metadata is in episodes parquet, not here)
            columns = {key: [] for key in all_keys}
            for sample in data:
                for key in all_keys:
                    value = sample.get(key)
                    if isinstance(value, list):
                        columns[key].append(value)
                    elif value is not None:
                        columns[key].append(value)
                    else:
                        columns[key].append(None)

            # Convert to PyArrow arrays with proper types
            arrow_columns = {}
            for key, values in columns.items():
                if key in ("frame_index", "episode_index", "index", "task_index"):
                    arrow_columns[key] = pa.array(values, type=pa.int64())
                elif key == "timestamp":
                    arrow_columns[key] = pa.array(values, type=pa.float32())
                elif key == "action" or key == "observation.state":
                    # List of floats
                    arrow_columns[key] = pa.array(values, type=pa.list_(pa.float32()))
                elif key == "language_instruction":
                    arrow_columns[key] = pa.array(values, type=pa.string())
                else:
                    arrow_columns[key] = pa.array(values)

            # Create table with correct field order matching lerobot expected schema
            # Order: frame_index, timestamp, episode_index, index, task_index, observation.state, action, language_instruction
            # Note: video metadata is stored in meta/episodes parquet, not here
            field_order = [
                "frame_index",
                "timestamp",
                "episode_index",
                "index",
                "task_index",
                "observation.state",
                "action",
                "language_instruction",
            ]

            # Reorder columns
            ordered_columns = {
                key: arrow_columns[key] for key in field_order if key in arrow_columns
            }
            new_table = pa.Table.from_pydict(ordered_columns)

            # Append to existing parquet if needed
            if append and os.path.exists(output_path):
                try:
                    existing_table = pq.read_table(output_path)
                    combined_table = pa.concat_tables([existing_table, new_table])
                    pq.write_table(combined_table, output_path)
                except Exception as e:
                    print(
                        f"[LerobotExporter] Warning: Could not append to existing data.parquet: {e}"
                    )
                    pq.write_table(new_table, output_path)
            else:
                pq.write_table(new_table, output_path)

            return output_path

        except ImportError:
            # Fallback to JSONL if pyarrow not available
            output_path = os.path.join(
                dataset_dir, f"episode_{episode_index:06d}.jsonl"
            )
            with open(output_path, "w") as f:
                for sample in data:
                    f.write(json.dumps(sample) + "\n")
            return output_path

    def _save_meta_files(
        self,
        frames: List[Dict[str, Any]],
        meta_dir: str,
        dataset_name: str,
        repo_id: str,
        num_frames: int,
        episode_index: int,
        fps: int,
        video_key: str,
        chunk_index: int,
        has_video: bool = False,
        video_chunk_index: int = 0,
        video_file_index: int = 0,
        from_timestamp: float = 0.0,
        to_timestamp: float = 0.0,
        dataset_from_index: int = 0,
        dataset_to_index: int = 0,
        total_episodes_so_far: int = 0,
        total_frames_so_far: int = 0,
        append: bool = False,
        video_width: int = 96,
        video_height: int = 96,
        video_channels: int = 3,
    ):
        """Save meta files (info.json, episodes.parquet, tasks.parquet, episodes_stats.parquet)."""
        import numpy as np
        import pyarrow as pa
        import pyarrow.parquet as pq

        # Collect tasks/instructions
        instructions = set()
        for frame in frames:
            if hasattr(frame, "to_dict"):
                frame = frame.to_dict()
            if frame.get("language_instruction"):
                instructions.add(frame.get("language_instruction"))

        # Calculate total values for this export
        total_episodes = (
            total_episodes_so_far + 1 if not append else total_episodes_so_far + 1
        )
        total_frames = total_frames_so_far + num_frames

        # Build features dict
        features = {
            "frame_index": {
                "dtype": "int64",
                "shape": [1],
                "names": None,
            },
            "timestamp": {
                "dtype": "float32",
                "shape": [1],
                "names": None,
            },
            "episode_index": {
                "dtype": "int64",
                "shape": [1],
                "names": None,
            },
            "index": {
                "dtype": "int64",
                "shape": [1],
                "names": None,
            },
            "task_index": {
                "dtype": "int64",
                "shape": [1],
                "names": None,
            },
            "observation.state": {
                "dtype": "float32",
                "shape": [-1],
                "names": None,
            },
            "action": {
                "dtype": "float32",
                "shape": [-1],
                "names": None,
            },
            "language_instruction": {
                "dtype": "string",
                "shape": [1],
                "names": None,
            },
        }

        # Only add video feature if video data exists
        if has_video:
            # Use [channel, height, width] format matching L2D-v3 reference
            features[video_key] = {
                "dtype": "video",
                "shape": [video_channels, video_height, video_width],
                "names": ["channel", "height", "width"],
            }

        # Save info.json - use template format matching L2D-v3 reference
        info_path = os.path.join(meta_dir, "info.json")
        info = {
            "codebase_version": "v3.0",
            "robot_type": "unknown",
            "total_episodes": total_episodes_so_far + 1
            if not append
            else total_episodes_so_far,
            "total_frames": total_frames,
            "total_tasks": len(instructions),
            "chunks_size": 1000,
            "fps": fps,
            "splits": {"train": f"0:{total_episodes_so_far + 1}"},
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            "features": features,
        }

        with open(info_path, "w") as f:
            json.dump(info, f, indent=2)

        # Save episodes.parquet (lerobot v3.0 format)
        # Required fields: episode_index, tasks, length, data/chunk_index, data/file_index,
        # meta/episodes/chunk_index, meta/episodes/file_index, dataset_from_index, dataset_to_index
        # Video metadata: videos/{video_key}/chunk_index, videos/{video_key}/file_index,
        # videos/{video_key}/from_timestamp, videos/{video_key}/to_timestamp
        episodes_dir = os.path.join(meta_dir, "episodes", "chunk-000")
        os.makedirs(episodes_dir, exist_ok=True)
        episodes_path = os.path.join(episodes_dir, "file-000.parquet")
        task_list = list(instructions) if instructions else ["unknown"]

        # Use the passed dataset_from_index and dataset_to_index (cumulative offsets)
        # Build episodes table data - add data/chunk_index and data/file_index (pusht style)
        episodes_data = {
            "episode_index": [episode_index],
            "tasks": [task_list],
            "length": [num_frames],
            "data/chunk_index": [chunk_index],
            "data/file_index": [0],
            "dataset_from_index": [dataset_from_index],
            "dataset_to_index": [dataset_to_index],
        }

        # Add meta/episodes location info (L2D-v3 style)
        episodes_data["meta/episodes/chunk_index"] = [0]
        episodes_data["meta/episodes/file_index"] = [0]

        # Add video metadata if video exists
        if has_video:
            episodes_data[f"videos/{video_key}/chunk_index"] = [video_chunk_index]
            episodes_data[f"videos/{video_key}/file_index"] = [video_file_index]
            episodes_data[f"videos/{video_key}/from_timestamp"] = [from_timestamp]
            episodes_data[f"videos/{video_key}/to_timestamp"] = [to_timestamp]

        # Build per-episode stats matching pusht format (nested in episodes parquet)
        episode_stats = self._build_episode_stats(
            frames,
            episode_index,
            video_key,
            has_video,
            video_height,
            video_width,
            video_channels,
        )
        if episode_stats:
            for key, value in episode_stats.items():
                episodes_data[key] = value

        # Check if episodes parquet already exists and append
        if os.path.exists(episodes_path):
            try:
                existing_table = pq.read_table(episodes_path)
                new_table = pa.Table.from_pydict(episodes_data)
                combined_table = pa.concat_tables([existing_table, new_table])
                pq.write_table(combined_table, episodes_path)
            except Exception as e:
                print(
                    f"[LerobotExporter] Warning: Could not append to existing episodes.parquet: {e}"
                )
                episodes_table = pa.Table.from_pydict(episodes_data)
                pq.write_table(episodes_table, episodes_path)
        else:
            episodes_table = pa.Table.from_pydict(episodes_data)
            pq.write_table(episodes_table, episodes_path)

        # Save tasks.parquet (lerobot v3.0 format)
        tasks_path = os.path.join(meta_dir, "tasks.parquet")
        task_items = sorted(instructions) if instructions else ["unknown"]
        tasks_table = pa.Table.from_pydict(
            {
                "task_index": list(range(len(task_items))),
                "task": task_items,
            }
        )
        pq.write_table(tasks_table, tasks_path)

        # Save stats.json (global feature statistics)
        self._save_stats_json(frames, meta_dir, video_key, has_video)

        # Note: Per-episode stats are now embedded in episodes.parquet via _build_episode_stats
        # The separate episodes_stats.parquet is not required for lerobot v3 compatibility

    def export_multi_camera(
        self,
        frames: List[Dict[str, Any]],
        output_dir: str,
        repo_id: str = "unisis/dataset",
        fps: int = 60,
        video_paths: Optional[Dict[str, str]] = None,
        episode_index: int = 0,
        append: bool = False,
        total_episodes_so_far: int = 0,
        total_frames_so_far: int = 0,
        camera_configs: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Export frames with multiple camera videos to lerobot format.

        Args:
            frames: List of frame dictionaries from DataRecorder
            output_dir: Output directory for dataset
            repo_id: Dataset name (format: namespace/repo_name)
            fps: Frame rate for video
            video_paths: Dict mapping video_key -> video_path for each camera
            episode_index: Episode index
            append: If True, append to existing dataset (for multi-episode export)
            total_episodes_so_far: Number of episodes already exported
            total_frames_so_far: Number of frames already exported
            camera_configs: Dict mapping video_key -> config dict (width, height, channels)

        Returns:
            Tuple of (output_path, metadata)
        """
        if video_paths is None:
            video_paths = {}
        if camera_configs is None:
            camera_configs = {}

        # Determine primary video key
        primary_video_key = "observation.images"
        primary_video_path = video_paths.get(primary_video_key)

        # Get video dimensions for primary video
        video_width = 96
        video_height = 96
        video_channels = 3
        if primary_video_path and os.path.exists(primary_video_path):
            try:
                import ffmpeg

                probe = ffmpeg.probe(primary_video_path)
                video_stream = next(
                    s for s in probe["streams"] if s["codec_type"] == "video"
                )
                video_width = int(video_stream.get("width", 96))
                video_height = int(video_stream.get("height", 96))
                pix_fmt = video_stream.get("pix_fmt", "yuv420p")
                video_channels = 3 if "yuv" in pix_fmt else 1
            except Exception:
                pass  # Use defaults

        # Save camera configs for multi-camera support
        all_camera_configs = {}
        for vk, vp in video_paths.items():
            if vk in camera_configs:
                all_camera_configs[vk] = camera_configs[vk]
            else:
                all_camera_configs[vk] = {
                    "width": video_width,
                    "height": video_height,
                    "channels": video_channels,
                }

        # Modify export to use multi-camera version of _save_meta_files
        # First, we need to modify _save_meta_files to accept multi-camera info
        # For now, we'll call the main export and add additional video features manually

        result = self.export(
            frames=frames,
            output_dir=output_dir,
            repo_id=repo_id,
            fps=fps,
            video_key=primary_video_key,
            episode_index=episode_index,
            video_path=primary_video_path,
            video_width=video_width,
            video_height=video_height,
            video_channels=video_channels,
            append=append,
            total_episodes_so_far=total_episodes_so_far,
            total_frames_so_far=total_frames_so_far,
        )

        # Add additional camera features to info.json if there are more cameras
        if len(video_paths) > 1:
            self._add_multi_camera_features(
                output_dir=output_dir,
                repo_id=repo_id,
                video_paths=video_paths,
                camera_configs=all_camera_configs,
                fps=fps,
                episode_index=episode_index,
            )

        return result

    def _add_multi_camera_features(
        self,
        output_dir: str,
        repo_id: str,
        video_paths: Dict[str, str],
        camera_configs: Dict[str, Dict[str, Any]],
        fps: int,
        episode_index: int = 0,
    ) -> None:
        """
        Add features for additional cameras to info.json.

        Args:
            output_dir: Output directory for dataset
            repo_id: Dataset name
            video_paths: Dict mapping video_key -> video_path
            camera_configs: Dict mapping video_key -> config dict
            fps: Frame rate
        """
        import pyarrow as pa
        import pyarrow.parquet as pq

        # Parse repo_id to get namespace and name
        parts = repo_id.split("/")
        dataset_name = parts[-1] if parts else "dataset"

        meta_dir = os.path.join(output_dir, repo_id, "meta")
        info_path = os.path.join(meta_dir, "info.json")
        episodes_dir = os.path.join(meta_dir, "episodes", "chunk-000")
        episodes_path = os.path.join(episodes_dir, "file-000.parquet")

        # Read existing info.json
        if not os.path.exists(info_path):
            return

        with open(info_path, "r") as f:
            info = json.load(f)

        # Add features for each additional camera
        chunk_index = 0  # Default chunk index

        for vk, vp in video_paths.items():
            if vk == "observation.images":
                continue  # Already added

            config = camera_configs.get(vk, {})
            width = config.get("width", 96)
            height = config.get("height", 96)
            channels = config.get("channels", 3)

            # Add video feature with [channel, height, width] format matching L2D-v3
            info["features"][vk] = {
                "dtype": "video",
                "shape": [channels, height, width],
                "names": ["channel", "height", "width"],
            }

        # Save updated info.json
        with open(info_path, "w") as f:
            json.dump(info, f, indent=2)

        # Update episodes.parquet with additional camera metadata
        if os.path.exists(episodes_path):
            try:
                existing_table = pq.read_table(episodes_path)
                num_rows = existing_table.num_rows

                # Calculate video info for the current episode
                chunk_idx = episode_index // 1000
                file_idx = episode_index % 1000
                from_timestamp = 0.0
                to_timestamp = (
                    (num_rows - 1) / fps if num_rows > 0 else 0.0
                )  # Approximate

                new_columns = {}
                for vk, vp in video_paths.items():
                    if vk == "observation.images":
                        continue
                    col_name_chunk = f"videos/{vk}/chunk_index"
                    col_name_file = f"videos/{vk}/file_index"
                    col_name_from = f"videos/{vk}/from_timestamp"
                    col_name_to = f"videos/{vk}/to_timestamp"

                    if col_name_chunk not in existing_table.column_names:
                        # Create arrays with correct length (one value per row)
                        new_columns[col_name_chunk] = pa.array(
                            [chunk_idx] * num_rows, type=pa.int64()
                        )
                        new_columns[col_name_file] = pa.array(
                            [file_idx] * num_rows, type=pa.int64()
                        )
                        new_columns[col_name_from] = pa.array(
                            [from_timestamp] * num_rows, type=pa.float32()
                        )
                        new_columns[col_name_to] = pa.array(
                            [to_timestamp] * num_rows, type=pa.float32()
                        )

                # Add new columns to existing table
                if new_columns:
                    combined_table = existing_table
                    for col_name, col_array in new_columns.items():
                        combined_table = combined_table.add_column(
                            combined_table.num_columns, col_name, col_array
                        )
                    pq.write_table(combined_table, episodes_path)
                    print(
                        f"[LerobotExporter] Added {len(new_columns)} columns ({num_rows} rows) to episodes.parquet"
                    )
            except Exception as e:
                print(
                    f"[LerobotExporter] Warning: Could not update episodes.parquet: {e}"
                )

    def export_to_huggingface(
        self,
        frames: List[Dict[str, Any]],
        output_dir: str,
        dataset_name: str = "unisis_dataset",
    ) -> str:
        """
        Export dataset in HuggingFace-compatible format.

        Args:
            frames: List of frame dictionaries
            output_dir: Output directory
            dataset_name: Name of dataset

        Returns:
            Path to output directory
        """
        # Create full HF-compatible structure
        dataset_dir = os.path.join(output_dir, dataset_name)

        # Export data
        output_path, _ = self.export(frames, output_dir, dataset_name)

        # Create README.md for HuggingFace Hub
        readme_content = self._generate_readme(dataset_name)
        readme_path = os.path.join(dataset_dir, "README.md")
        with open(readme_path, "w") as f:
            f.write(readme_content)

        return dataset_dir

    def _save_stats_json(
        self,
        frames: List[Dict[str, Any]],
        meta_dir: str,
        video_key: str = "observation.image",
        has_video: bool = False,
    ):
        """
        Save global statistics to stats.json matching lerobot format.

        Args:
            frames: List of frame dictionaries
            meta_dir: Meta directory path
            video_key: Key name for video field
            has_video: Whether video data is present
        """
        import numpy as np

        # Collect all values for each feature
        frame_indices = []
        episode_indices = []
        timestamps = []
        task_indices = []
        indices = []
        actions = []  # Keep as list of lists to preserve per-dimension stats
        states = []  # Keep as list of lists to preserve per-dimension stats
        rewards = []
        dones = []
        successes = []

        for i, frame in enumerate(frames):
            if hasattr(frame, "to_dict"):
                frame = frame.to_dict()

            frame_indices.append(frame.get("frame_index", 0))
            episode_indices.append(frame.get("episode_index", 0))
            timestamps.append(frame.get("timestamp", 0.0))
            task_indices.append(frame.get("task_index", 0))
            indices.append(frame.get("index", i))

            action = frame.get("action", [])
            action = action if isinstance(action, list) else []
            actions.append(action)

            state = frame.get("observation", {}).get("state", [])
            state = state if isinstance(state, list) else []
            states.append(state)

            rewards.append(frame.get("next_reward", frame.get("reward", 0.0)))
            dones.append(frame.get("next_done", frame.get("done", False)))
            successes.append(frame.get("next_success", frame.get("success", False)))

        # Helper to compute stats for list of lists (per-dimension stats)
        def compute_per_dim_stats(list_of_lists):
            if not list_of_lists or not any(list_of_lists):
                return {"min": [], "max": [], "mean": [], "std": [], "count": [0]}
            # Find max dimension length
            max_dim = max(len(lst) for lst in list_of_lists if lst)
            if max_dim == 0:
                return {"min": [], "max": [], "mean": [], "std": [], "count": [0]}
            # Pad each list to same length and compute stats per dimension
            result = {
                "min": [],
                "max": [],
                "mean": [],
                "std": [],
                "count": [len(list_of_lists)],
            }
            for dim in range(max_dim):
                dim_values = [
                    lst[dim] for lst in list_of_lists if lst and dim < len(lst)
                ]
                if dim_values:
                    arr = np.array(dim_values)
                    result["min"].append(float(np.min(arr)))
                    result["max"].append(float(np.max(arr)))
                    result["mean"].append(float(np.mean(arr)))
                    result["std"].append(float(np.std(arr)))
                else:
                    result["min"].append(0.0)
                    result["max"].append(0.0)
                    result["mean"].append(0.0)
                    result["std"].append(0.0)
            return result

        # Helper to compute stats for list of scalars
        def compute_scalar_stats(values):
            if not values:
                return {"min": [], "max": [], "mean": [], "std": [], "count": []}
            arr = np.array(values)
            is_int = np.issubdtype(arr.dtype, np.integer)
            return {
                "min": [int(np.min(arr))] if is_int else [float(np.min(arr))],
                "max": [int(np.max(arr))] if is_int else [float(np.max(arr))],
                "mean": [float(np.mean(arr))],
                "std": [float(np.std(arr))],
                "count": [len(values)],
            }

        # Build stats dictionary matching pusht field order:
        # index, next.success, observation.state, next.done, observation.image,
        # timestamp, episode_index, frame_index, action, task_index, next.reward
        stats = {
            "index": compute_scalar_stats(indices),
            "next.success": {
                "min": [any(successes)],
                "max": [any(successes)],
                "mean": [float(np.mean(successes)) if successes else 0.0],
                "std": [float(np.std(successes)) if successes else 0.0],
                "count": [len(successes)],
            },
        }

        # Add observation state stats if present
        if states:
            stats["observation.state"] = compute_per_dim_stats(states)

        stats["next.done"] = {
            "min": [any(dones)],
            "max": [any(dones)],
            "mean": [float(np.mean(dones)) if dones else 0.0],
            "std": [float(np.std(dones)) if dones else 0.0],
            "count": [len(dones)],
        }

        # Add video stats placeholder if video exists
        if has_video:
            # Video stats are complex - use placeholder structure matching lerobot format
            stats[video_key] = {
                "min": [[[[0.0]]]],
                "max": [[[[1.0]]]],
                "mean": [[[[0.5]]]],
                "std": [[[[0.5]]]],
                "count": [len(frames)],
            }

        stats["timestamp"] = compute_scalar_stats(timestamps)
        stats["episode_index"] = compute_scalar_stats(episode_indices)
        stats["frame_index"] = compute_scalar_stats(frame_indices)
        stats["action"] = compute_per_dim_stats(actions)
        stats["task_index"] = compute_scalar_stats(task_indices)
        stats["next.reward"] = compute_scalar_stats(rewards)

        # Save stats.json
        stats_path = os.path.join(meta_dir, "stats.json")
        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=2)

    def _generate_readme(self, dataset_name: str) -> str:
        """Generate README.md content for HuggingFace Hub."""
        return f"""---
language:
- en
license: apache-2.0
pretty_name: {dataset_name}
annotations_creators:
- machine-generated
source:
- generated
---

# {dataset_name}

Robot learning dataset created with Unisis.

## Format

This dataset follows the [LeRobot](https://github.com/huggingface/lerobot) format,
which is compatible with HuggingFace datasets.

## Usage

```python
from datasets import load_dataset

dataset = load_dataset("path/to/{dataset_name}")
```
"""

    def _build_episode_stats(
        self,
        frames: List[Dict[str, Any]],
        episode_index: int,
        video_key: str,
        has_video: bool = False,
        video_height: int = 96,
        video_width: int = 96,
        video_channels: int = 3,
    ) -> Dict[str, Any]:
        """
        Build per-episode statistics matching pusht format (embedded in episodes.parquet).

        Args:
            frames: List of frame dictionaries
            episode_index: Current episode index
            video_key: Key name for video field
            has_video: Whether video data is present
            video_height: Video frame height
            video_width: Video frame width
            video_channels: Video frame channels

        Returns:
            Dictionary of stats columns for episodes parquet
        """
        import numpy as np

        # Collect data from frames
        actions = []
        states = []
        timestamps = []
        rewards = []
        dones = []
        successes = []
        indices = []
        frame_indices = []
        episode_indices = []
        task_indices = []

        for i, frame in enumerate(frames):
            if hasattr(frame, "to_dict"):
                frame = frame.to_dict()

            action = frame.get("action", [])
            state = frame.get("observation", {}).get("state", [])
            timestamp = frame.get("timestamp", 0.0)
            reward = frame.get("next_reward", frame.get("reward", 0.0))
            done = frame.get("next_done", frame.get("done", False))
            success = frame.get("next_success", frame.get("success", False))
            index = frame.get("index", i)
            frame_idx = frame.get("frame_index", i)
            ep_idx = frame.get("episode_index", episode_index)
            task_idx = frame.get("task_index", 0)

            actions.append(action if isinstance(action, list) else [])
            states.append(state if isinstance(state, list) else [])
            timestamps.append(timestamp)
            rewards.append(reward)
            dones.append(done)
            successes.append(success)
            indices.append(index)
            frame_indices.append(frame_idx)
            episode_indices.append(ep_idx)
            task_indices.append(task_idx)

        # Helper function to compute stats for a list of values
        def compute_stats(values):
            if not values:
                return {"min": [], "max": [], "mean": [], "std": [], "count": []}
            arr = np.array(values)
            is_int = np.issubdtype(arr.dtype, np.integer)
            min_vals = np.min(arr)
            max_vals = np.max(arr)
            mean_vals = np.mean(arr)
            std_vals = np.std(arr)
            # Handle scalar case (0-dimensional array)
            if arr.ndim == 0 or (arr.ndim == 1 and len(arr) == 1):
                return {
                    "min": [int(min_vals)] if is_int else [float(min_vals)],
                    "max": [int(max_vals)] if is_int else [float(max_vals)],
                    "mean": [float(mean_vals)],
                    "std": [0.0],
                    "count": [1],
                }
            # Multi-dimensional case
            min_list = min_vals.tolist()
            max_list = max_vals.tolist()
            mean_list = mean_vals.tolist()
            std_list = std_vals.tolist()
            return {
                "min": [int(x) for x in min_list]
                if is_int and isinstance(min_list, list)
                else min_list,
                "max": [int(x) for x in max_list]
                if is_int and isinstance(max_list, list)
                else max_list,
                "mean": mean_list if isinstance(mean_list, list) else [mean_list],
                "std": std_list if isinstance(std_list, list) else [std_list],
                "count": [len(values)],
            }

        # Build stats structure matching pusht format
        episode_stats = {}

        # Stats for observation state
        if states:
            states_flat = [s for state in states for s in state]
            if states_flat:
                episode_stats[f"stats/observation.state/min"] = [
                    compute_stats(states_flat)["min"]
                ]
                episode_stats[f"stats/observation.state/max"] = [
                    compute_stats(states_flat)["max"]
                ]
                episode_stats[f"stats/observation.state/mean"] = [
                    compute_stats(states_flat)["mean"]
                ]
                episode_stats[f"stats/observation.state/std"] = [
                    compute_stats(states_flat)["std"]
                ]
                episode_stats[f"stats/observation.state/count"] = [len(states_flat)]
            else:
                episode_stats[f"stats/observation.state/min"] = [[]]
                episode_stats[f"stats/observation.state/max"] = [[]]
                episode_stats[f"stats/observation.state/mean"] = [[]]
                episode_stats[f"stats/observation.state/std"] = [[]]
                episode_stats[f"stats/observation.state/count"] = [len(states)]

        # Stats for action
        actions_flat = [a for action in actions for a in action]
        if actions_flat:
            episode_stats["stats/action/min"] = [compute_stats(actions_flat)["min"]]
            episode_stats["stats/action/max"] = [compute_stats(actions_flat)["max"]]
            episode_stats["stats/action/mean"] = [compute_stats(actions_flat)["mean"]]
            episode_stats["stats/action/std"] = [compute_stats(actions_flat)["std"]]
            episode_stats["stats/action/count"] = [len(actions_flat)]
        else:
            episode_stats["stats/action/min"] = [[]]
            episode_stats["stats/action/max"] = [[]]
            episode_stats["stats/action/mean"] = [[]]
            episode_stats["stats/action/std"] = [[]]
            episode_stats["stats/action/count"] = [0]

        # Stats for timestamp
        episode_stats["stats/timestamp/min"] = [compute_stats(timestamps)["min"]]
        episode_stats["stats/timestamp/max"] = [compute_stats(timestamps)["max"]]
        episode_stats["stats/timestamp/mean"] = [compute_stats(timestamps)["mean"]]
        episode_stats["stats/timestamp/std"] = [compute_stats(timestamps)["std"]]
        episode_stats["stats/timestamp/count"] = [len(timestamps)]

        # Stats for index
        episode_stats["stats/index/min"] = [compute_stats(indices)["min"]]
        episode_stats["stats/index/max"] = [compute_stats(indices)["max"]]
        episode_stats["stats/index/mean"] = [compute_stats(indices)["mean"]]
        episode_stats["stats/index/std"] = [compute_stats(indices)["std"]]
        episode_stats["stats/index/count"] = [len(indices)]

        # Stats for episode_index
        episode_stats["stats/episode_index/min"] = [
            compute_stats(episode_indices)["min"]
        ]
        episode_stats["stats/episode_index/max"] = [
            compute_stats(episode_indices)["max"]
        ]
        episode_stats["stats/episode_index/mean"] = [
            compute_stats(episode_indices)["mean"]
        ]
        episode_stats["stats/episode_index/std"] = [
            compute_stats(episode_indices)["std"]
        ]
        episode_stats["stats/episode_index/count"] = [len(episode_indices)]

        # Stats for frame_index
        episode_stats["stats/frame_index/min"] = [compute_stats(frame_indices)["min"]]
        episode_stats["stats/frame_index/max"] = [compute_stats(frame_indices)["max"]]
        episode_stats["stats/frame_index/mean"] = [compute_stats(frame_indices)["mean"]]
        episode_stats["stats/frame_index/std"] = [compute_stats(frame_indices)["std"]]
        episode_stats["stats/frame_index/count"] = [len(frames)]

        # Stats for task_index
        episode_stats["stats/task_index/min"] = [compute_stats(task_indices)["min"]]
        episode_stats["stats/task_index/max"] = [compute_stats(task_indices)["max"]]
        episode_stats["stats/task_index/mean"] = [compute_stats(task_indices)["mean"]]
        episode_stats["stats/task_index/std"] = [compute_stats(task_indices)["std"]]
        episode_stats["stats/task_index/count"] = [len(task_indices)]

        # Stats for next.reward
        episode_stats["stats/next.reward/min"] = [compute_stats(rewards)["min"]]
        episode_stats["stats/next.reward/max"] = [compute_stats(rewards)["max"]]
        episode_stats["stats/next.reward/mean"] = [compute_stats(rewards)["mean"]]
        episode_stats["stats/next.reward/std"] = [compute_stats(rewards)["std"]]
        episode_stats["stats/next.reward/count"] = [len(rewards)]

        # Stats for next.done (bool)
        episode_stats["stats/next.done/min"] = [any(dones)]
        episode_stats["stats/next.done/max"] = [any(dones)]
        episode_stats["stats/next.done/mean"] = [
            float(np.mean(dones)) if dones else 0.0
        ]
        episode_stats["stats/next.done/std"] = [float(np.std(dones)) if dones else 0.0]
        episode_stats["stats/next.done/count"] = [len(dones)]

        # Stats for next.success (bool)
        episode_stats["stats/next.success/min"] = [any(successes)]
        episode_stats["stats/next.success/max"] = [any(successes)]
        episode_stats["stats/next.success/mean"] = [
            float(np.mean(successes)) if successes else 0.0
        ]
        episode_stats["stats/next.success/std"] = [
            float(np.std(successes)) if successes else 0.0
        ]
        episode_stats["stats/next.success/count"] = [len(successes)]

        # Stats for observation.image (video stats - placeholder structure)
        if has_video:
            # Video stats structure matches pusht format with nested lists
            # [channel][height][width] -> we store a small sample structure
            video_shape = [video_channels, video_height, video_width]
            episode_stats[f"stats/{video_key}/min"] = [
                [
                    [[0.0] * video_width for _ in range(video_height)]
                    for _ in range(video_channels)
                ]
            ]
            episode_stats[f"stats/{video_key}/max"] = [
                [
                    [[1.0] * video_width for _ in range(video_height)]
                    for _ in range(video_channels)
                ]
            ]
            episode_stats[f"stats/{video_key}/mean"] = [
                [
                    [[0.5] * video_width for _ in range(video_height)]
                    for _ in range(video_channels)
                ]
            ]
            episode_stats[f"stats/{video_key}/std"] = [
                [
                    [[0.5] * video_width for _ in range(video_height)]
                    for _ in range(video_channels)
                ]
            ]
            episode_stats[f"stats/{video_key}/count"] = [len(frames)]

        return episode_stats
