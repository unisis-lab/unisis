"""
Recorder controller that connects a collector, backend, and Unisis step hooks.
"""

import math
import time
from copy import deepcopy
from typing import Any, Callable, Optional


class RecorderController:
    """Manage recording lifecycle for a Unisis instance."""

    def __init__(
        self,
        sim: Any,
        backend: Any,
        collector: Any,
        record_timing: str = "after",
        record_hz: Optional[float] = None,
        record_clock: str = "sim",
        action_provider: Optional[Callable[[Any, int], Any]] = None,
        align_action_with_previous_observation: bool = False,
    ):
        if record_timing not in {"before", "after"}:
            raise ValueError("record_timing must be 'before' or 'after'")
        if record_hz is not None and (
            not math.isfinite(float(record_hz)) or float(record_hz) <= 0.0
        ):
            raise ValueError("record_hz must be positive when provided")
        clock = str(record_clock or "sim").strip().lower()
        if clock not in {"sim", "wall"}:
            raise ValueError("record_clock must be 'sim' or 'wall'")

        self.sim = sim
        self.backend = backend
        self.collector = collector
        self.record_timing = record_timing
        self.record_hz = None if record_hz is None else float(record_hz)
        self.record_clock = clock
        self.action_provider = action_provider
        self.align_action_with_previous_observation = (
            align_action_with_previous_observation
        )

        self._is_recording = False
        self._current_episode: Optional[int] = None
        self._pending_action = None
        self._pending_language_instruction: Optional[str] = None
        self._episode_step_counter = 0
        self._sim_dt = None
        self._sim_next_sample = 0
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
        if self._is_recording:
            raise RuntimeError("Save or discard the current episode before starting another")
        self._current_episode = episode
        self._pending_language_instruction = task
        self._episode_step_counter = 0
        self._sim_dt = None
        self._sim_next_sample = 0
        if self.record_hz is not None and self.record_clock == "sim":
            self._sim_dt = float(self.sim.get_sim_dt_seconds())
            if not 0 < self.record_hz * self._sim_dt <= 1:
                raise ValueError(
                    "record_hz must not exceed the simulation step frequency"
                )
        self.backend.start_episode(episode)
        # Wall clock origin for repeating frames so N/fps matches real seconds.
        self._wall_origin = time.monotonic()
        self._wall_frames_committed = 0
        self._previous_observation = None
        self._previous_language_instruction = None
        self._is_recording = True

    def stop_episode(self) -> int:
        if not self._is_recording:
            return 0

        num_frames = self.backend.finish_episode()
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

        return self.backend.finalize()

    def set_pending_action(
        self, action: Any, language_instruction: Optional[str] = None
    ) -> None:
        self._pending_action = action
        if language_instruction is not None:
            self._pending_language_instruction = language_instruction

    def _frames_due(self) -> int:
        """How many dataset frames to write on this tick.

        Wall clock: the sim loop is often slower than ``record_hz``. Writing one
        frame per tick and letting LeRobot stamp them at 1/fps compresses a
        29s demo into 16s. Repeat the current pose until ``count/fps`` catches
        the real elapsed time.
        """
        if self.record_clock != "wall" or self.record_hz is None:
            if self.record_hz is None:
                return 1
            elapsed = (self._episode_step_counter - 1) * self._sim_dt
            if elapsed * self.record_hz + 1e-9 < self._sim_next_sample:
                return 0
            self._sim_next_sample += 1
            return 1
        elapsed = max(0.0, time.monotonic() - float(self._wall_origin))
        hz = float(self.record_hz)
        target = int(elapsed * hz) + 1
        behind = target - int(self._wall_frames_committed)
        if behind <= 0:
            return 0
        cap = max(1, int(round(hz)))
        if behind > cap:
            raise RuntimeError(
                "Wall-clock recording fell more than one second behind; "
                "stop this episode instead of compressing its timeline"
            )
        return int(behind)

    def _collect_step_sample(self, sim: Any, step_index: int) -> tuple[Any, Any, Optional[str]]:
        observation = deepcopy(self.collector.collect())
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
        return observation, action, self._pending_language_instruction

    def on_step(self, sim: Any, step_index: int) -> None:
        if not self._is_recording:
            return
        self._episode_step_counter += 1
        due = self._frames_due()
        if due <= 0:
            return
        observation, action, current_lang = self._collect_step_sample(sim, step_index)
        if self.align_action_with_previous_observation:
            previous_observation = self._previous_observation
            previous_language_instruction = self._previous_language_instruction
            self._previous_observation = observation
            self._previous_language_instruction = current_lang
            if previous_observation is None:
                return
            write_obs = previous_observation
            write_lang = previous_language_instruction
        else:
            write_obs = observation
            write_lang = current_lang

        for idx in range(due):
            obs_to_write = write_obs if idx == 0 else deepcopy(write_obs)
            self.backend.record_step(
                observation=obs_to_write,
                action=action,
                language_instruction=write_lang,
            )
            if self.record_clock == "wall" and self.record_hz is not None:
                self._wall_frames_committed += 1
