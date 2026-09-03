"""Shared LIBERO official-layout helpers for RealSense Franka teleop demos."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

from unisis import Unisis

_TELEOP_DIR = Path(__file__).resolve().parent
if str(_TELEOP_DIR) not in sys.path:
    sys.path.insert(0, str(_TELEOP_DIR))

from realsense_franka_genesis import FRANKA_URDF, run

LIBERO_TABLETOP_Z = 0.82
LIBERO_FLOOR_Z = 0.0
DEFAULT_FRANKA_KITCHEN_BASE = np.array([-0.66, 0.0, LIBERO_TABLETOP_Z])
DEFAULT_CAMERA_POS = (2.0, 0.0, 2.5)
DEFAULT_CAMERA_LOOKAT = (0.0, 0.0, 0.8)


def libero_teleop_anchors(franka_base: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return column XY, skeleton origin, and palm-lock origin from the Franka base pose."""
    base = np.asarray(franka_base, dtype=float)
    return (
        base[:2].copy(),
        base + np.array([0.0, 0.0, 0.40]),
        base + np.array([0.50, 0.0, 0.42]),
    )


def add_libero_official_scene(
    sim: Unisis,
    object_configs: list[dict[str, Any]],
    *,
    franka_base_pos: np.ndarray | list[float],
) -> tuple[Any, list[Any], list[tuple[Any, dict[str, float]]]]:
    sim.add_entity({"type": "plane", "position": [0.0, 0.0, 0.0]})
    graspable: list[Any] = []
    joint_inits: list[tuple[Any, dict[str, float]]] = []
    for spec in object_configs:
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
            "position": np.asarray(franka_base_pos, dtype=float).tolist(),
            "rotation": [1.0, 0.0, 0.0, 0.0],
            "use_fixed_base": True,
        }
    )
    return franka, graspable, joint_inits


def make_libero_scene_runner(
    *,
    description: str,
    object_configs_fn: Callable[[], list[dict[str, Any]]],
    franka_base_pos: np.ndarray | list[float],
    camera_pos: tuple[float, float, float] = DEFAULT_CAMERA_POS,
    camera_lookat: tuple[float, float, float] = DEFAULT_CAMERA_LOOKAT,
) -> Callable[[], None]:
    column_xy, skeleton_origin, palm_lock_origin = libero_teleop_anchors(np.asarray(franka_base_pos, dtype=float))

    def add_scene(sim: Unisis) -> tuple[Any, list[Any], list[tuple[Any, dict[str, float]]]]:
        return add_libero_official_scene(sim, object_configs_fn(), franka_base_pos=franka_base_pos)

    def main() -> None:
        import argparse

        parser = argparse.ArgumentParser(description=description)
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
            add_scene_fn=add_scene,
            skeleton_origin=skeleton_origin,
            palm_lock_origin=palm_lock_origin,
            camera_pos=camera_pos,
            camera_lookat=camera_lookat,
            franka_column_xy=column_xy,
            franka_base_z=float(np.asarray(franka_base_pos, dtype=float)[2]),
        )

    return main
