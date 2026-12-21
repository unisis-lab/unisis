"""Load a synthesis scene YAML for interactive robot control."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from unisis.engine.config import Device
from unisis.synthesis import BaseEnvConfig, UnisisBaseEnv

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def load_scene(
    scene_yaml: str | Path,
    *,
    robot_name: str | None = None,
    show_viewer: bool = True,
    capture: bool = False,
    enable_unity_sync: bool = False,
) -> tuple[UnisisBaseEnv, Any]:
    """Build a Genesis scene and return its selected robot adapter."""
    path = Path(scene_yaml).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Scene YAML does not exist: {path}")

    env = UnisisBaseEnv(
        BaseEnvConfig(
            backend="genesis",
            device=Device.CPU,
            genesis_precision="32",
            show_viewer=show_viewer,
            enable_unity_sync=enable_unity_sync,
            auto_add_ground=False,
        )
    )
    try:
        env.load_scene_from_yaml(path, auto_build=not capture, project_root=str(PROJECT_ROOT))
        if capture:
            from examples._capture import add_camera
            env.sensor_handles_by_name["overview"] = add_camera(env.sim, (1.4, -1.4, 1.0), (0.25, 0, 0.3))
            env.build_scene()
        adapters = env.robot_adapters_by_name
        if not adapters:
            raise ValueError(
                f"Scene {path} has no controllable robot. Mark a robot entity "
                "with 'robot: true' and provide a supported robot_adapter."
            )
        if robot_name is None:
            if len(adapters) != 1:
                names = ", ".join(sorted(adapters))
                raise ValueError(f"Scene has multiple robots ({names}); pass --robot.")
            robot_name = next(iter(adapters))
        adapter = adapters.get(robot_name)
        if adapter is None:
            names = ", ".join(sorted(adapters))
            raise ValueError(f"Robot {robot_name!r} not found; available: {names}")
        return env, adapter
    except Exception:
        env.close()
        raise
