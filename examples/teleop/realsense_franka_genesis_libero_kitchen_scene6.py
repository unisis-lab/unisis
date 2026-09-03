"""LIBERO KITCHEN_SCENE6 teleop: yellow-white mug into microwave.

Same RealSense UDP / IK / gripper / orientation logic as
``realsense_franka_genesis.py``, but the scene follows the official LIBERO
``libero_10`` YAML layout (kitchen table, microwave, two mugs).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

from unisis import Unisis

_TELEOP_DIR = Path(__file__).resolve().parent
if str(_TELEOP_DIR) not in sys.path:
    sys.path.insert(0, str(_TELEOP_DIR))

from realsense_franka_genesis import (
    FRANKA_URDF,
    LIBERO_ASSETS,
    MICROWAVE_OPEN_DOOR_RAD,
    apply_libero_initial_joints,
    run,
)

# Official KITCHEN_SCENE6 layout (table origin at world zero, tabletop z ≈ 0.82).
LIBERO_TABLETOP_Z = 0.82
FRANKA_BASE_XY = np.array([-0.66, 0.0])
FRANKA_BASE_POS = np.array([-0.66, 0.0, LIBERO_TABLETOP_Z])
SKELETON_ORIGIN = FRANKA_BASE_POS + np.array([0.0, 0.0, 0.40])
PALM_LOCK_ORIGIN = FRANKA_BASE_POS + np.array([0.50, 0.0, 0.42])
SCENE6_CAMERA_POS = (2.0, 0.0, 2.5)
SCENE6_CAMERA_LOOKAT = (0.0, 0.0, 0.8)


def libero_kitchen_scene6_object_configs() -> list[dict[str, Any]]:
    """Entity specs mirroring the official Scene6 synthesis YAML."""
    turbo = LIBERO_ASSETS / "turbosquid_objects"
    articulated = LIBERO_ASSETS / "articulated_objects"
    z = LIBERO_TABLETOP_Z
    return [
        {
            "name": "kitchen_table",
            "graspable": False,
            "fixed": True,
            "type": "mjcf",
            "file": str(LIBERO_ASSETS / "scenes/libero_kitchen_tabletop_base_style.xml"),
            "position": [0.0, 0.0, 0.0],
        },
        {
            "name": "microwave_1",
            "graspable": False,
            "fixed": True,
            "type": "mjcf",
            "file": str(articulated / "microwave.xml"),
            "position": [0.0, 0.35, z],
            "initial_joints": {"microjoint": MICROWAVE_OPEN_DOOR_RAD},
        },
        {
            "name": "white_yellow_mug_1",
            "graspable": True,
            "type": "mjcf",
            "file": str(turbo / "white_yellow_mug/white_yellow_mug.xml"),
            "position": [0.0, 0.0, z],
            "euler": [0.0, 0.0, -90.0],
        },
        {
            "name": "porcelain_mug_1",
            "graspable": True,
            "type": "mjcf",
            "file": str(turbo / "porcelain_mug/porcelain_mug.xml"),
            "position": [-0.1, -0.25, z],
        },
    ]


def add_libero_kitchen_scene6(sim: Unisis) -> tuple[Any, list[Any], list[tuple[Any, dict[str, float]]]]:
    sim.add_entity({"type": "plane", "position": [0.0, 0.0, 0.0]})
    graspable: list[Any] = []
    joint_inits: list[tuple[Any, dict[str, float]]] = []
    for spec in libero_kitchen_scene6_object_configs():
        payload = {"type": spec["type"], "file": spec["file"], "position": spec["position"]}
        if spec.get("fixed"):
            payload["fixed"] = True
        if spec.get("euler") is not None:
            payload["euler"] = spec["euler"]
        entity = sim.add_entity(payload)
        if spec.get("initial_joints"):
            joint_inits.append((entity, dict(spec["initial_joints"])))
        if spec.get("graspable", True):
            graspable.append(entity)
    franka = sim.add_entity(
        {
            "type": "urdf",
            "file": str(FRANKA_URDF),
            "position": FRANKA_BASE_POS.tolist(),
            "rotation": [1.0, 0.0, 0.0, 0.0],
            "use_fixed_base": True,
        }
    )
    return franka, graspable, joint_inits


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RealSense Franka teleop on LIBERO KITCHEN_SCENE6 (official layout)",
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
        add_scene_fn=add_libero_kitchen_scene6,
        skeleton_origin=SKELETON_ORIGIN,
        palm_lock_origin=PALM_LOCK_ORIGIN,
        camera_pos=SCENE6_CAMERA_POS,
        camera_lookat=SCENE6_CAMERA_LOOKAT,
        franka_column_xy=FRANKA_BASE_XY,
        franka_base_z=float(FRANKA_BASE_POS[2]),
    )


if __name__ == "__main__":
    main()
