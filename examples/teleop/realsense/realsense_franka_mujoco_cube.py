"""RealSense hand teleop on a MuJoCo Franka cube-grasp scene.

Uses Mink IK through Unisis ``backend=\"mujoco\"`` (same proven approach as
ego2robot live Franka teleop). Loads one combined MJCF (Panda + freejoint cubes).

Usage (camera UDP must already be running):

    uv run python examples/teleop/realsense/realsense_franka_mujoco_cube.py

On macOS the demo auto-reexecs under mjpython so the MuJoCo window can open
(uv's plain ``mjpython`` shim is broken with shared CPython — do not use that alone).

CPU is the default Unisis device for this demo (no GPU flag).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

from unisis import Unisis
from unisis.engine.mujoco_engine import ensure_mjpython_macos

# macOS: open viewer; skip for headless --no-viewer.
if "--no-viewer" not in sys.argv:
    ensure_mjpython_macos()

_TELEOP_DIR = Path(__file__).resolve().parent
if str(_TELEOP_DIR) not in sys.path:
    sys.path.insert(0, str(_TELEOP_DIR))

from mujoco_cube_scene import build_mujoco_cube_scene
from realsense_franka_genesis import run

SIM_BACKEND = "mujoco"

PANDA_ARM_JOINTS = (
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
    "joint7",
)
PANDA_FINGER_JOINTS = ("finger_joint1", "finger_joint2")
PANDA_EE_CANDIDATES = ("hand", "link7")

# Menagerie Panda sits at the world origin facing +X.
SKELETON_ORIGIN = np.array([0.0, 0.0, 0.40])
PALM_LOCK_ORIGIN = np.array([0.50, 0.0, 0.42])
CAMERA_POS = (1.2, -0.9, 0.85)
CAMERA_LOOKAT = (0.45, 0.0, 0.25)


def add_mujoco_cube_scene(sim: Unisis) -> tuple[Any, list[Any], list]:
    """Load the generated Panda+cubes MJCF as a single entity."""
    scene_xml = build_mujoco_cube_scene()
    franka = sim.add_entity(
        {
            "id": "panda_cube_scene",
            "type": "mjcf",
            "file": str(scene_xml),
            "position": [0.0, 0.0, 0.0],
            "rotation": [1, 0, 0, 0],
        }
    )
    # Cubes live inside the same MJCF (freejoints). Separate Unisis entities are
    # not available on the single-MJCF load path; pinch/SPACE grasp still works.
    return franka, [], []


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RealSense Franka teleop on a MuJoCo cube-grasp scene",
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--hand", choices=("right",), default="right")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--synthetic-grasp", action="store_true")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--no-viewer", action="store_true")
    parser.add_argument("--debug-gesture", action="store_true")
    parser.add_argument("--gesture-grasp", action="store_true")
    args = parser.parse_args()
    run(
        args.port,
        args.hand,
        show_viewer=not args.no_viewer,
        synthetic=args.synthetic or args.synthetic_grasp,
        synthetic_grasp=args.synthetic_grasp,
        max_steps=args.max_steps,
        debug_gesture=args.debug_gesture,
        gesture_grasp=args.gesture_grasp or args.synthetic_grasp,
        add_scene_fn=add_mujoco_cube_scene,
        skeleton_origin=SKELETON_ORIGIN,
        palm_lock_origin=PALM_LOCK_ORIGIN,
        camera_pos=CAMERA_POS,
        camera_lookat=CAMERA_LOOKAT,
        franka_column_xy=np.array([0.0, 0.0]),
        franka_base_z=0.0,
        franka_base_yaw_rad=0.0,
        arm_joints=PANDA_ARM_JOINTS,
        finger_joints=PANDA_FINGER_JOINTS,
        ee_candidates=PANDA_EE_CANDIDATES,
        ee_fallback="hand",
        backend=SIM_BACKEND,
    )


if __name__ == "__main__":
    main()
