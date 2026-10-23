"""
Recorder controller that connects a collector, backend, and Unisis step hooks.
"""

import time
from typing import Any, Callable, Dict, Optional


class RecorderController:
    """Manage recording lifecycle for a Unisis instance."""

    def __init__(
        self,
        sim: Any,
        backend: Any,
        collector: Any,
        record_timing: str = "after",
        camera_configs: Optional[Dict[str, Dict[str, Any]]] = None,
        record_hz: Optional[float] = None,
        record_clock: str = "sim",
        action_provider: Optional[Callable[[Any, int], Any]] = None,
        align_action_with_previous_observation: bool = False,
    ):
        if record_timing not in {"before", "after"}:
            raise ValueError("record_timing must be 'before' or 'after'")
        if record_hz is not None and float(record_hz) <= 0.0:
            raise ValueError("record_hz must be positive when provided")
        clock = str(record_clock or "sim").strip().lower()
        if clock not in {"sim", "wall"}:
            raise ValueError("record_clock must be 'sim' or 'wall'")

        self.sim = sim
        self.backend = backend
        self.collector = collector
        self.record_timing = record_timing
        self.camera_configs = camera_configs or {}
        self.record_hz = None if record_hz is None else float(record_hz)
        self.record_clock = clock
        self.action_provider = action_provider
        self.align_action_with_previous_observation = (
            align_action_with_previous_observation
        )

        self._is_recording = False
        self._current_episode: Optional[int] = None
        self._starting_episode: Optional[int] = None
        self._completed_episodes = 0
        self._episode_start_time = 0.0
        self._pending_action = None
        self._pending_language_instruction: Optional[str] = None
        self._episode_step_counter = 0
        self._record_interval_steps = 1
        self._wall_origin = 0.0
        self._wall_frames_committed = 0
        self._previous_observation = None
        self._previous_language_instruction: Optional[str] = None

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
        self._episode_step_counter = 0
        self._record_interval_steps = self._resolve_record_interval_steps()
        # Wall clock origin for repeating frames so N/fps matches real seconds.
        self._wall_origin = time.monotonic()
        self._wall_frames_committed = 0
        self._previous_observation = None
        self._previous_language_instruction = None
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
        self._previous_observation = None
        self._previous_language_instruction = None
        return num_frames

    def discard_episode(self) -> None:
        """Abort the current episode without saving (failed / cancelled rollout)."""
        if not self._is_recording:
            return
        discard = getattr(self.backend, "discard_episode", None)
        if callable(discard):
            discard()
        self._is_recording = False
        self._pending_action = None
        self._pending_language_instruction = None
        self._previous_observation = None
        self._previous_language_instruction = None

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

    def _resolve_record_interval_steps(self) -> int:
        if self.record_hz is None:
            return 1
        dt = None
        if hasattr(self.sim, "get_sim_dt_seconds"):
            dt = self.sim.get_sim_dt_seconds()
        if dt is None:
            dt = getattr(self.sim, "_sim_dt_seconds", None)
        if dt is None:
            raise RuntimeError(
                "record_hz requires the simulator to expose get_sim_dt_seconds()."
            )
        dt = float(dt)
        if dt <= 0.0:
            raise RuntimeError("Simulation dt must be positive when using record_hz.")
        return max(1, int(round(1.0 / (self.record_hz * dt))))

    def _frames_due(self) -> int:
        """How many dataset frames to write on this tick.

        Wall clock: the sim loop is often slower than ``record_hz``. Writing one
        frame per tick and letting LeRobot stamp them at 1/fps compresses a
        29s demo into 16s. Repeat the current pose until ``count/fps`` catches
        the real elapsed time.
        """
        if self.record_clock != "wall" or self.record_hz is None:
            if (self._episode_step_counter - 1) % self._record_interval_steps != 0:
                return 0
            return 1
        elapsed = max(0.0, time.monotonic() - float(self._wall_origin))
        hz = float(self.record_hz)
        target = int(elapsed * hz) + 1
        behind = target - int(self._wall_frames_committed)
        if behind <= 0:
            return 0
        cap = max(1, int(round(hz)))
        if behind > cap:
            self._wall_frames_committed = target - cap
            behind = cap
        return int(behind)

    def _commit_frame(self, sim: Any, step_index: int) -> bool:
        observation = self.collector.collect()
        observation["_step_index"] = step_index
        if self._current_episode is not None:
            observation["_episode_index"] = self._current_episode
        if self._pending_language_instruction:
            observation["language_instruction"] = self._pending_language_instruction
        action = (
            self.action_provider(sim, step_index)
            if self.action_provider is not None
            else self._pending_action
        )

        if self.align_action_with_previous_observation:
            previous_observation = self._previous_observation
            previous_language_instruction = self._previous_language_instruction
            self._previous_observation = observation
            self._previous_language_instruction = self._pending_language_instruction
            if previous_observation is None:
                return False
            observation = previous_observation
            language_instruction = previous_language_instruction
        else:
            language_instruction = self._pending_language_instruction

        self.backend.record_step(
            observation=observation,
            action=action,
            language_instruction=language_instruction,
        )
        return True

    def on_step(self, sim: Any, step_index: int) -> None:
        if not self._is_recording:
            return
        self._episode_step_counter += 1
        due = self._frames_due()
        if due <= 0:
            return
        for _ in range(due):
            if not self._commit_frame(sim, step_index):
                # First sample only seeds action/obs alignment.
                return
            if self.record_clock == "wall" and self.record_hz is not None:
                self._wall_frames_committed += 1
