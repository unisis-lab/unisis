"""Dataset recording and trajectory buffer lifecycle helpers for ``Unisis``."""

from __future__ import annotations

import sys
from typing import Any, Callable, Dict, List, Optional

from unisis.engine.data.recording import (
    DefaultObservationCollector,
    LeRobotDatasetBackend,
    RecorderController,
)
from unisis.engine.trajectory import TrajectoryConfig, TrajectoryRecorder


def register_recorder_impl(
    sim: Any,
    *,
    backend: str = "lerobot",
    output_dir: str = "outputs",
    repo_id: Optional[str] = None,
    task: str = "",
    fps: int = 60,
    record_hz: Optional[float] = None,
    record_clock: str = "sim",
    record_timing: str = "after",
    camera_configs: Optional[List[Dict[str, Any]]] = None,
    camera_handles: Optional[Dict[str, str]] = None,
    backend_config: Optional[Dict[str, Any]] = None,
    collector: Optional[Any] = None,
    action_provider: Optional[Callable[[Any, int], Any]] = None,
    observation_state_provider: Optional[Callable[[], Any]] = None,
    align_action_with_previous_observation: bool = False,
) -> RecorderController:
    """Validate configuration and attach a ``RecorderController`` to ``sim``."""
    if backend != "lerobot":
        raise ValueError(f"Unsupported recorder backend: {backend}")
    if repo_id is None:
        raise ValueError("register_recorder requires repo_id")
    if sim._recorder_controller is not None:
        raise RuntimeError(
            "A recorder is already registered on this Unisis instance."
        )

    hz_val = float(fps if record_hz is None else record_hz)
    if not hz_val.is_integer() or not 0 < hz_val == fps:
        raise ValueError("record_hz must equal positive integer dataset fps")
    resolved_backend_config = dict(backend_config or {})
    camera_handle_map = dict(camera_handles or {})

    if camera_configs:
        if not sim.is_scene_open():
            raise RuntimeError(
                "camera_configs require an open scene; call create_scene() first."
            )
        if sim.is_scene_built():
            raise RuntimeError(
                "camera_configs must be registered before build_scene()."
            )
        for index, config in enumerate(camera_configs):
            image_key = config.get("key", f"camera_{index}")
            handle = sim.add_scene_camera(config)
            camera_handle_map[image_key] = handle

    if collector is None:
        collector = DefaultObservationCollector(
            sim=sim,
            camera_handles=camera_handle_map,
            observation_state_provider=observation_state_provider,
        )

    unisis_mod = sys.modules.get("unisis.engine.unisis")
    dataset_backend_cls = getattr(
        unisis_mod, "LeRobotDatasetBackend", LeRobotDatasetBackend
    )
    recorder_backend = dataset_backend_cls(
        output_dir=output_dir,
        repo_id=repo_id,
        fps=fps,
        task=task,
        **resolved_backend_config,
    )

    controller = RecorderController(
        sim=sim,
        backend=recorder_backend,
        collector=collector,
        record_timing=record_timing,
        record_hz=hz_val,
        record_clock=record_clock,
        action_provider=action_provider,
        align_action_with_previous_observation=(
            align_action_with_previous_observation
        ),
    )
    sim.register_step_callback(record_timing, controller.on_step)
    sim._recorder_controller = controller
    return controller


def enable_trajectory_recording_impl(
    sim: Any, config: Optional[TrajectoryConfig] = None
) -> None:
    cfg = config or TrajectoryConfig()
    cfg.enabled = True
    sim._trajectory_recorder = TrajectoryRecorder(cfg)


def save_trajectory_impl(sim: Any, path: Optional[str] = None) -> str:
    if sim._trajectory_recorder is None:
        raise RuntimeError("Trajectory recording is not enabled")
    steps = sim._trajectory_recorder.get_steps()
    if not steps:
        raise RuntimeError("No trajectory steps recorded")
    out = path or sim._trajectory_recorder.default_path()
    return sim._trajectory_recorder.save_npz(out)
