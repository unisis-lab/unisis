"""
Unisis standard recording API (LeRobotDataset v3 / SmolVLA-ready).

This is the **supported** entry for new data-collection work. Legacy JSONL
(``DataRecorder`` / ``LegacyRecordingBackend``) remains for old CLI paths and
must not be extended for VLA training.

Typical usage::

    from unisis.engine.data.recording import RecordingSpec, register_standard_recorder

    spec = RecordingSpec.so101_vla(
        repo_id="local/so101_purple_die",
        task="Pick up the purple die and place it in the tray.",
        camera_keys=("top", "wrist"),  # short names → observation.images.*
        output_dir="datasets",
    )
    controller = register_standard_recorder(
        sim,
        spec,
        camera_handles={"top": handle_front, "wrist": handle_wrist},
        observation_state_provider=lambda: arm_q_6,
        action_provider=lambda _sim, _i: arm_q_6,
    )
    sim.start_recording_episode(episode=0, task=spec.task)
    # ... step the sim; controller records on hooks ...
    sim.stop_recording_episode()
    root = sim.finalize_recorder()
    # Train locally: lerobot-train ... --dataset.root=<root>

Observation contract per recorded step
--------------------------------------
Collector payload (``DefaultObservationCollector``)::

    {
      "observation": {
        "state": [float, ...] * D,          # D = len(spec.state_names)
        "images": {
          "<short>": uint8[H, W, 3],        # keys = spec.camera_keys
          ...
        },
      },
      "language_instruction": optional str, # else spec.task
    }

Backend expands image short keys to ``observation.images.<short>`` and writes
parquet + mp4 under ``output_dir/repo_id`` (use as ``--dataset.root``).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

from .controller import RecorderController
from .schema import (
    DEFAULT_VLA_CAMERA_KEYS,
    SO101_ACTION_NAMES,
    SO101_STATE_NAMES,
    build_lerobot_features,
    normalize_camera_key,
    normalize_camera_keys,
)


@dataclass(frozen=True)
class RecordingSpec:
    """Immutable specification for a standard LeRobot recording session."""

    repo_id: str
    task: str
    robot_type: str = "so101"
    fps: int = 30
    output_dir: str = "output"
    camera_keys: Tuple[str, ...] = DEFAULT_VLA_CAMERA_KEYS
    image_height: int = 480
    image_width: int = 640
    state_names: Tuple[str, ...] = SO101_STATE_NAMES
    action_names: Tuple[str, ...] = SO101_ACTION_NAMES
    use_videos: bool = True
    record_hz: Optional[float] = 30.0
    # sim: subsample by physics dt (synthesis). wall: match human teleop timebase.
    record_clock: str = "sim"
    record_timing: str = "after"
    resume: bool = False
    backend_config: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.repo_id or "/" not in self.repo_id:
            # Allow "local/name" style; still require a slash for LeRobot roots.
            if not self.repo_id:
                raise ValueError("repo_id is required (e.g. 'local/so101_die')")
        if int(self.fps) <= 0:
            raise ValueError("fps must be positive")
        if self.record_hz is not None and float(self.record_hz) <= 0.0:
            raise ValueError("record_hz must be positive when set")
        clock = str(self.record_clock or "sim").strip().lower()
        if clock not in {"sim", "wall"}:
            raise ValueError("record_clock must be 'sim' or 'wall'")
        object.__setattr__(self, "record_clock", clock)
        if self.record_timing not in {"before", "after"}:
            raise ValueError("record_timing must be 'before' or 'after'")
        object.__setattr__(
            self, "camera_keys", normalize_camera_keys(self.camera_keys)
        )
        if len(self.state_names) == 0:
            raise ValueError("state_names must be non-empty")
        if len(self.action_names) == 0:
            raise ValueError("action_names must be non-empty")

    @classmethod
    def so101_vla(
        cls,
        *,
        repo_id: str,
        task: str,
        output_dir: str = "output",
        camera_keys: Sequence[str] = DEFAULT_VLA_CAMERA_KEYS,
        image_height: int = 480,
        image_width: int = 640,
        fps: int = 30,
        record_hz: Optional[float] = 30.0,
        record_clock: str = "sim",
        resume: bool = False,
        **backend_extras: Any,
    ) -> "RecordingSpec":
        """Factory for SO101 / SmolVLA pick-place style datasets."""
        return cls(
            repo_id=repo_id,
            task=task,
            robot_type="so101",
            fps=fps,
            output_dir=output_dir,
            camera_keys=tuple(camera_keys),
            image_height=image_height,
            image_width=image_width,
            state_names=SO101_STATE_NAMES,
            action_names=SO101_ACTION_NAMES,
            use_videos=True,
            record_hz=record_hz,
            record_clock=record_clock,
            resume=resume,
            backend_config=dict(backend_extras),
        )

    @property
    def state_dim(self) -> int:
        return len(self.state_names)

    @property
    def action_dim(self) -> int:
        return len(self.action_names)

    @property
    def dataset_root(self) -> str:
        """Absolute-style relative root written by the backend (``output_dir/repo_id``)."""
        import os

        return os.path.join(self.output_dir, self.repo_id)

    def with_cameras(self, *camera_keys: str) -> "RecordingSpec":
        return replace(self, camera_keys=normalize_camera_keys(camera_keys))

    def features(self) -> Dict[str, Dict[str, Any]]:
        return build_lerobot_features(
            state_names=self.state_names,
            action_names=self.action_names,
            camera_keys=self.camera_keys,
            image_height=self.image_height,
            image_width=self.image_width,
            use_videos=self.use_videos,
            fps=self.fps,
        )

    def backend_kwargs(self) -> Dict[str, Any]:
        """Kwargs for ``LeRobotDatasetBackend`` (plus ``features`` / ``use_videos``)."""
        cfg = dict(self.backend_config)
        cfg.setdefault("features", self.features())
        cfg.setdefault("use_videos", self.use_videos)
        cfg.setdefault("robot_type", self.robot_type)
        cfg.setdefault("resume", self.resume)
        cfg.setdefault("image_keys", list(self.camera_keys))
        return cfg


def register_standard_recorder(
    sim: Any,
    spec: RecordingSpec,
    *,
    camera_handles: Mapping[str, str],
    observation_state_provider: Optional[Callable[[], Any]] = None,
    action_provider: Optional[Callable[[Any, int], Any]] = None,
    align_action_with_previous_observation: bool = True,
    collector: Any = None,
) -> RecorderController:
    """Register the standard ``lerobot`` backend on a Unisis instance.

    Args:
        sim: ``Unisis`` instance (scene open; cameras already created).
        spec: Dataset / feature specification.
        camera_handles: Map short camera key → Unisis sensor ``handle_id``.
            Keys must match ``spec.camera_keys`` exactly.
        observation_state_provider: Returns length-``spec.state_dim`` floats.
        action_provider: Returns length-``spec.action_dim`` floats per sample.
        align_action_with_previous_observation: Pair action[t] with obs[t]
            (recommended for BC / SmolVLA).
        collector: Optional override of ``DefaultObservationCollector``.

    Returns:
        The registered ``RecorderController``.
    """
    handles = {
        normalize_camera_key(k): v for k, v in camera_handles.items()
    }
    expected = set(spec.camera_keys)
    got = set(handles)
    if got != expected:
        raise ValueError(
            f"camera_handles keys {sorted(got)} must equal spec.camera_keys "
            f"{sorted(expected)}"
        )
    for key, handle in handles.items():
        if not isinstance(handle, str) or not handle:
            raise ValueError(f"camera_handles[{key!r}] must be a non-empty handle_id")

    return sim.register_recorder(
        backend="lerobot",
        output_dir=spec.output_dir,
        repo_id=spec.repo_id,
        task=spec.task,
        fps=spec.fps,
        record_hz=spec.record_hz,
        record_clock=spec.record_clock,
        record_timing=spec.record_timing,
        camera_handles=handles,
        camera_metadata={
            key: {
                "width": int(spec.image_width),
                "height": int(spec.image_height),
                "channels": 3,
            }
            for key in spec.camera_keys
        },
        backend_config=spec.backend_kwargs(),
        collector=collector,
        action_provider=action_provider,
        observation_state_provider=observation_state_provider,
        align_action_with_previous_observation=align_action_with_previous_observation,
    )
