"""
Recorder controller that connects a collector, backend, and Unisis step hooks.
"""

import time
from typing import Any, Dict, Optional


class RecorderController:
    """Manage recording lifecycle for a Unisis instance."""

    def __init__(
        self,
        sim: Any,
        backend: Any,
        collector: Any,
        record_timing: str = "after",
        camera_configs: Optional[Dict[str, Dict[str, Any]]] = None,
    ):
        if record_timing not in {"before", "after"}:
            raise ValueError("record_timing must be 'before' or 'after'")

        self.sim = sim
        self.backend = backend
        self.collector = collector
        self.record_timing = record_timing
        self.camera_configs = camera_configs or {}

        self._is_recording = False
        self._current_episode: Optional[int] = None
        self._starting_episode: Optional[int] = None
        self._completed_episodes = 0
        self._episode_start_time = 0.0
        self._pending_action = None
        self._pending_language_instruction: Optional[str] = None

    @property
    def is_recording(self) -> bool:
        return self._is_recording

    def start_episode(
        self,
        episode: int = 0,
        task: Optional[str] = None,
    ) -> None:
        self.backend.start_episode(episode)
        self._current_episode = episode
        if self._starting_episode is None:
            self._starting_episode = episode
        self._episode_start_time = time.time()
        self._pending_language_instruction = task
        self._is_recording = True

    def stop_episode(self) -> int:
        if not self._is_recording:
            return 0

        elapsed_seconds = time.time() - self._episode_start_time
        num_frames = self.backend.finish_episode()
        self.backend.record_episode_timing(
            num_frames=num_frames, elapsed_seconds=elapsed_seconds
        )
        self._completed_episodes += 1
        self._is_recording = False
        self._pending_action = None
        self._pending_language_instruction = None
        return num_frames

    def finalize(self) -> str:
        if self._is_recording:
            self.stop_episode()

        output_path = self.backend.export_recordings(
            starting_episode=self._starting_episode or 0,
            total_episodes=self._completed_episodes,
            video_keys=self.collector.get_video_keys(),
            camera_configs=self.camera_configs,
        )
        self.backend.cleanup()
        return output_path

    def set_pending_action(
        self, action: Any, language_instruction: Optional[str] = None
    ) -> None:
        self._pending_action = action
        if language_instruction is not None:
            self._pending_language_instruction = language_instruction

    def on_step(self, sim: Any, step_index: int) -> None:
        if not self._is_recording:
            return

        observation = self.collector.collect()
        observation["_step_index"] = step_index
        if self._current_episode is not None:
            observation["_episode_index"] = self._current_episode
        if self._pending_language_instruction:
            observation["language_instruction"] = self._pending_language_instruction

        self.backend.record_step(
            observation=observation,
            action=self._pending_action,
            language_instruction=self._pending_language_instruction,
        )
