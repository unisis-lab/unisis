from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from unisis.engine.config import Device
from unisis.synthesis.utils import BaseEnvConfig, UnisisBaseEnv


def print_current_camera_view(env: UnisisBaseEnv) -> None:
    """Print the interactive Genesis viewer pose in recorder CLI format."""
    scene = env.sim.get_scene()
    viewer = getattr(scene, "viewer", None) if scene is not None else None
    if viewer is None:
        raise RuntimeError("Genesis viewer is unavailable; camera pose cannot be read.")

    position = np.asarray(viewer.camera_pos, dtype=float)
    lookat = np.asarray(viewer.camera_lookat, dtype=float)
    fov = float(viewer.camera_fov)
    position_text = " ".join(f"{value:.4f}" for value in position)
    lookat_text = " ".join(f"{value:.4f}" for value in lookat)
    print(
        "[camera] "
        f"--camera-pos {position_text} "
        f"--camera-lookat {lookat_text} "
        f"--camera-fov {fov:.2f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview a synthesis scene YAML.")
    parser.add_argument(
        "--scene-yaml",
        required=True,
        type=str,
        help="Path to the scene YAML file to load.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Number of simulation steps to run before exiting. Omit for preview loop.",
    )
    parser.add_argument(
        "--print-camera",
        action="store_true",
        help="Continuously print the current Genesis viewer camera for copy-paste.",
    )
    parser.add_argument(
        "--camera-print-interval",
        type=float,
        default=0.5,
        help="Seconds between camera prints when --print-camera is enabled.",
    )
    parser.add_argument(
        "--camera-pos",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        default=(3.5, 0.0, 2.5),
        help="Initial Genesis viewer camera position.",
    )
    parser.add_argument(
        "--camera-lookat",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        default=(0.0, 0.0, 0.5),
        help="Initial Genesis viewer camera look-at point.",
    )
    parser.add_argument(
        "--camera-fov",
        type=float,
        default=40.0,
        help="Initial Genesis viewer vertical field of view in degrees.",
    )
    parser.add_argument(
        "--add-ground",
        action="store_true",
        help="Add a default ground plane when the scene YAML has none.",
    )
    args = parser.parse_args()

    scene_yaml_path = Path(args.scene_yaml).expanduser().resolve()
    if args.steps is not None and args.steps <= 0:
        raise ValueError("--steps must be positive.")
    if args.camera_print_interval <= 0:
        raise ValueError("--camera-print-interval must be positive.")
    if args.camera_fov <= 0:
        raise ValueError("--camera-fov must be positive.")

    env = UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU,
            genesis_precision="32",
            show_viewer=True,
            auto_add_ground=args.add_ground,
            camera_pos=tuple(args.camera_pos),
            camera_lookat=tuple(args.camera_lookat),
            camera_fov=args.camera_fov,
        )
    )

    try:
        env.load_scene_from_yaml(scene_yaml_path, auto_build=True)
        next_camera_print_time = 0.0
        if args.steps is None:
            while True:
                env.step()
                if args.print_camera and time.monotonic() >= next_camera_print_time:
                    print_current_camera_view(env)
                    next_camera_print_time = (
                        time.monotonic() + args.camera_print_interval
                    )
        else:
            for _ in range(args.steps):
                env.step()
                if args.print_camera and time.monotonic() >= next_camera_print_time:
                    print_current_camera_view(env)
                    next_camera_print_time = (
                        time.monotonic() + args.camera_print_interval
                    )
    finally:
        env.close()


if __name__ == "__main__":
    main()
