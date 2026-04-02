"""
Legacy recording backend that preserves the current DataRecorder + LerobotExporter flow.
"""

import json
import os
import shutil
from typing import Any, Dict, List, Optional

from unisis.engine.data.exporters import LerobotExporter
from unisis.engine.data.recorder import DataRecorder

from .base import RecordingBackend


class LegacyRecordingBackend(RecordingBackend):
    """
    Recording backend that keeps the current CLI-compatible recording behavior.

    Flow:
    - Record each episode into a temporary `.temp_recording/episode_x/frames.jsonl`
    - At the end, export all episodes into lerobot v3 format
    """

    def __init__(
        self,
        output_dir: str,
        repo_id: str,
        language_instruction: str = "",
        max_frames: Optional[int] = None,
    ):
        self.output_dir = output_dir
        self.repo_id = repo_id
        self.language_instruction = language_instruction
        self.max_frames = max_frames

        self.temp_dir = os.path.join(output_dir, ".temp_recording")
        self._recorder = DataRecorder(
            output_dir=self.temp_dir,
            max_frames=max_frames,
            language_instruction=language_instruction,
            save_interval=999999,
        )
        self._episode_elapsed = 0.0
        self._episode_frames = 0

    def start_episode(self, episode: int) -> None:
        self._recorder.start(episode=episode)

    def record_step(
        self,
        observation: Dict[str, Any],
        action: Optional[List[float]],
        language_instruction: Optional[str] = None,
    ) -> None:
        self._recorder.record_frame(
            observation=observation,
            action=action,
            language_instruction=language_instruction,
        )

    def finish_episode(self) -> int:
        return self._recorder.stop()

    def record_episode_timing(self, num_frames: int, elapsed_seconds: float) -> None:
        self._episode_frames += num_frames
        self._episode_elapsed += elapsed_seconds

    def export_recordings(
        self,
        starting_episode: int,
        total_episodes: int,
        video_keys: List[str],
        camera_configs: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> str:
        camera_configs = camera_configs or {}
        total_episodes_so_far = 0
        total_frames_so_far = 0
        overall_actual_fps = (
            self._episode_frames / self._episode_elapsed
            if self._episode_elapsed > 0
            else 60
        )

        for ep_idx in range(starting_episode, starting_episode + total_episodes):
            episode_dir = os.path.join(self.temp_dir, f"episode_{ep_idx}")
            frames_file = os.path.join(episode_dir, "frames.jsonl")

            if not os.path.exists(frames_file):
                continue

            episode_frames = []
            with open(frames_file, "r") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        episode_frames.append(json.loads(line))

            if not episode_frames:
                continue

            chunk_idx = ep_idx // 1000
            file_idx = ep_idx % 1000
            video_paths = {}

            for video_key in video_keys:
                video_path = os.path.join(
                    self.output_dir,
                    self.repo_id,
                    "videos",
                    video_key,
                    f"chunk-{chunk_idx:03d}",
                    f"file-{file_idx:03d}.mp4",
                )
                if os.path.exists(video_path):
                    video_paths[video_key] = video_path

            exporter = LerobotExporter()
            exporter.export_multi_camera(
                episode_frames,
                output_dir=self.output_dir,
                repo_id=self.repo_id,
                fps=overall_actual_fps,
                video_paths=video_paths,
                episode_index=ep_idx,
                append=ep_idx > starting_episode,
                total_episodes_so_far=total_episodes_so_far,
                total_frames_so_far=total_frames_so_far,
                camera_configs=camera_configs,
            )

            total_episodes_so_far += 1
            total_frames_so_far += len(episode_frames)

        return os.path.join(self.output_dir, self.repo_id)

    def cleanup(self) -> None:
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
