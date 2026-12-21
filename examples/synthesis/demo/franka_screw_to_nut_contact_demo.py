from __future__ import annotations

import argparse
import ctypes
import gc
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Callable

from unisis.engine.config import Device, ServiceConfig, load_default
from unisis.synthesis import BaseEnvConfig, UnisisBaseEnv
from unisis.synthesis.env.robot_telemetry_ui import install_unity_robot_telemetry

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SCENE_YAML = (
    PROJECT_ROOT / "examples" / "synthesis" / "scene_yaml" / "franka_bolt_nut.yaml"
)
CONTACT_API_SCRIPT = (
    PROJECT_ROOT
    / "examples"
    / "synthesis"
    / "primitives"
    / "contact"
    / "screw_to_nut_contact.py"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the screw-to-nut contact demo.")
    parser.add_argument(
        "--scene-yaml",
        default=str(DEFAULT_SCENE_YAML),
        help=(
            "Scene YAML filename under examples/synthesis/scene_yaml, or an "
            "explicit path. Default: franka_bolt_nut.yaml"
        ),
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Unity sync TCP port (default: from config.yaml).",
    )
    parser.add_argument(
        "-v",
        "--vis",
        action="store_true",
        help="Show Genesis viewer (Unisis physics backend window).",
    )
    parser.add_argument(
        "--show-fps-console",
        action="store_true",
        help="Show Genesis FPS logs in the console.",
    )
    return parser.parse_args()


def resolve_scene_yaml_path(scene_yaml: str) -> Path:
    yaml_path = Path(scene_yaml).expanduser()
    if not yaml_path.is_absolute() and len(yaml_path.parts) == 1:
        yaml_path = PROJECT_ROOT / "examples" / "synthesis" / "scene_yaml" / yaml_path
    return yaml_path.resolve()


def _load_contact_api() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "screw_to_nut_contact_api",
        CONTACT_API_SCRIPT,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load contact API script: {CONTACT_API_SCRIPT}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_contact_api = _load_contact_api()
insert_screw_to_nut: Callable[[UnisisBaseEnv], dict[str, object]] = (
    _contact_api.insert_screw_to_nut
)
drive_screw_with_torque: Callable[[UnisisBaseEnv], None] = (
    _contact_api.drive_screw_with_torque
)
turn_screw_with_gripper: Callable[[UnisisBaseEnv], None] = (
    _contact_api.turn_screw_with_gripper
)


def apply_unity_port(env: UnisisBaseEnv, port: int | None) -> None:
    cfg = load_default()
    base = cfg.get("service") or ServiceConfig()
    sync_port = int(port) if port is not None else int(base.port)
    mesh_http_port = int(port) + 200 if port is not None else base.mesh_http_port
    env.sim._service = ServiceConfig(
        host=getattr(base, "host", "127.0.0.1"),
        port=sync_port,
        mesh_http_port=mesh_http_port,
        mesh_url_host=getattr(base, "mesh_url_host", None),
    )


def release_episode_memory() -> None:
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (AttributeError, OSError):
            pass


def run_screw_to_nut_episode(env: UnisisBaseEnv) -> None:
    env.step(200)
    insert_screw_to_nut(env)
    env.step(200)
    drive_screw_with_torque(env)
    turn_screw_with_gripper(env)
    env.step(1000)


if __name__ == "__main__":
    args = parse_args()
    env = UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU,
            backend="genesis",
            genesis_precision="32",
            show_fps_console=args.show_fps_console,
            show_viewer=args.vis,
            enable_unity_sync=True,
        )
    )
    apply_unity_port(env, args.port)

    try:
        scene_yaml_path = resolve_scene_yaml_path(args.scene_yaml)
        print(scene_yaml_path)
        if args.port is not None:
            print(f"Unity sync port: {args.port}")
        env.load_scene_from_yaml(
            scene_yaml_path,
            project_root=str(scene_yaml_path.parents[2]),
            auto_build=True,
        )
        install_unity_robot_telemetry(env, log_prefix="screw_to_nut")

        run_count = 0
        while True:
            run_count += 1
            print(f"[episode] start: {run_count}")
            run_screw_to_nut_episode(env)
            print(f"[episode] done: {run_count}; resetting scene.")
            env.sim.reset_scene()
            release_episode_memory()
    finally:
        env.close()
