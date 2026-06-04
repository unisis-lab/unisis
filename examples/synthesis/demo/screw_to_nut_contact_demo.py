from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Callable

from unisis.engine.config import Device
from unisis.synthesis.utils import BaseEnvConfig, UnisisBaseEnv

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SCENE_YAML = (
    PROJECT_ROOT / "examples" / "synthesis" / "scene_yaml" / "franka_bolt_nut.yaml"
)
CONTACT_API_SCRIPT = (
    PROJECT_ROOT
    / "examples"
    / "synthesis"
    / "API"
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


def run_screw_to_nut_episode(env: UnisisBaseEnv) -> None:
    env.step(200)
    insert_screw_to_nut(env)
    env.step(200)
    drive_screw_with_torque(env)
    turn_screw_with_gripper(env)
    env.step(1000)


if __name__ == "__main__":
    env = UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU,
            backend="genesis",
            genesis_precision="32",
            show_viewer=True,
            auto_add_ground=True,
        )
    )

    try:
        args = parse_args()
        scene_yaml_path = resolve_scene_yaml_path(args.scene_yaml)
        print(scene_yaml_path)
        env.load_scene_from_yaml(
            scene_yaml_path,
            project_root=str(scene_yaml_path.parents[2]),
            auto_build=True,
        )

        run_count = 0
        while True:
            run_count += 1
            print(f"[episode] start: {run_count}")
            run_screw_to_nut_episode(env)
            print(f"[episode] done: {run_count}; resetting scene.")
            env.sim.reset_scene()
    finally:
        env.close()
