"""Load a scene, perform one hard reset, and keep the viewer running."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from unisis.engine.config import Device
from unisis.synthesis.utils import BaseEnvConfig, UnisisBaseEnv

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SCENE_YAML = (
    REPO_ROOT / "output/new_generate_scene/office/001_office/scene_debug.yaml"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Load a synthesis scene, perform hard_reset_for_run() once, then "
            "continue stepping physics in the Genesis viewer."
        )
    )
    parser.add_argument(
        "--scene-yaml",
        type=Path,
        default=DEFAULT_SCENE_YAML,
        help=f"Scene YAML path. Defaults to {DEFAULT_SCENE_YAML}.",
    )
    parser.add_argument(
        "--target-object",
        default="target_mug",
        help="Entity id whose pose is printed before and after reset.",
    )
    parser.add_argument(
        "--reset-settle-steps",
        type=int,
        default=280,
        help="Physics settle steps performed inside hard_reset_for_run().",
    )
    parser.add_argument(
        "--reset-delay-seconds",
        type=float,
        default=2.0,
        help=(
            "Viewer-only delay after loading and before reset. Physics is not "
            "advanced during this delay."
        ),
    )
    parser.add_argument(
        "--add-ground",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Add a ground plane when the YAML has none (default: enabled).",
    )
    parser.add_argument("--seed", type=int, default=None, help="Genesis random seed.")
    return parser.parse_args()


def resolve_scene_yaml_path(path: Path) -> Path:
    expanded = path.expanduser()
    candidates = [expanded]
    if not expanded.is_absolute():
        candidates.append(REPO_ROOT / expanded)
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.is_file():
            return resolved
    raise FileNotFoundError(f"Scene YAML not found: {path}")


def read_entity_pose(
    env: UnisisBaseEnv,
    entity_id: str,
) -> tuple[np.ndarray, np.ndarray]:
    entity = env.require_entity(entity_id)
    entity.update_from_backend()
    return (
        np.asarray(entity.position, dtype=np.float64),
        np.asarray(entity.rotation, dtype=np.float64),
    )


def relative_rotation_degrees(reference: np.ndarray, current: np.ndarray) -> float:
    reference = reference / np.linalg.norm(reference)
    current = current / np.linalg.norm(current)
    dot = float(np.clip(abs(np.dot(reference, current)), -1.0, 1.0))
    return float(np.degrees(2.0 * np.arccos(dot)))


def print_pose(
    label: str,
    position: np.ndarray,
    rotation: np.ndarray,
    *,
    reference_rotation: np.ndarray | None = None,
) -> None:
    suffix = ""
    if reference_rotation is not None:
        relative_degrees = relative_rotation_degrees(reference_rotation, rotation)
        suffix = f" relative_rotation={relative_degrees:.3f} deg"
    print(
        f"[{label}] position={np.round(position, 6).tolist()} "
        f"quat_wxyz={np.round(rotation, 6).tolist()}{suffix}",
        flush=True,
    )


def wait_without_physics(env: UnisisBaseEnv, duration_seconds: float) -> None:
    deadline = time.monotonic() + max(0.0, duration_seconds)
    while time.monotonic() < deadline:
        env.pump_interactive_ui()
        time.sleep(0.016)


def main() -> None:
    args = parse_args()
    if args.reset_settle_steps < 0:
        raise ValueError("--reset-settle-steps must be non-negative.")
    if args.reset_delay_seconds < 0:
        raise ValueError("--reset-delay-seconds must be non-negative.")

    scene_path = resolve_scene_yaml_path(args.scene_yaml)
    env = UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU,
            genesis_precision="32",
            genesis_init_kwargs={"seed": args.seed} if args.seed is not None else {},
            show_viewer=True,
            enable_unity_sync=False,
            auto_add_ground=args.add_ground,
            reset_settle_steps=args.reset_settle_steps,
        )
    )

    try:
        print(f"Scene: {scene_path}")
        print(f"Target object: {args.target_object}")
        print(f"Add ground: {args.add_ground}")
        print(f"Reset settle steps: {args.reset_settle_steps}")

        env.load_scene_from_yaml(scene_path)
        loaded_position, loaded_rotation = read_entity_pose(env, args.target_object)
        print_pose("loaded", loaded_position, loaded_rotation)

        if args.reset_delay_seconds > 0:
            print(
                f"Hard reset in {args.reset_delay_seconds:g} seconds "
                "(viewer updates, physics paused)...",
                flush=True,
            )
            wait_without_physics(env, args.reset_delay_seconds)

        print("Calling env.hard_reset_for_run()...", flush=True)
        env.hard_reset_for_run()
        reset_position, reset_rotation = read_entity_pose(env, args.target_object)
        print_pose(
            "after hard reset",
            reset_position,
            reset_rotation,
            reference_rotation=loaded_rotation,
        )

        print("Viewer running after one hard reset. Press Ctrl+C to exit.", flush=True)
        while True:
            env.step()
    except KeyboardInterrupt:
        print("Stopped.", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
