"""LIBERO-10 KITCHEN_SCENE8 dexterous-hand teleop: put both moka pots on the stove.

Same official layout as the Franka scene8 demo, but floating RH56DFX hands
(no Panda arm). UDP path matches ``realsense_shadow_hand_pcb_cylinder``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

_SCENE_DIR = Path(__file__).resolve().parent
_LIBERO_DIR = _SCENE_DIR.parent
_TELEOP_DIR = _LIBERO_DIR.parent
for _p in (_TELEOP_DIR, _LIBERO_DIR, _SCENE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from kitchen_scene8 import (  # noqa: E402
    libero_10_kitchen_scene8_object_configs,
)
from libero_common import (  # noqa: E402
    LIBERO_TABLETOP_Z,
    add_libero_objects_only,
)
from realsense_shadow_hand_pcb_cylinder import HAND_SIDES, run  # noqa: E402

from unisis import Unisis
from unisis.teleop.retarget.franka import franka_teleop_calibration_for_mount

# Hover above the two moka pots (tabletop z=0.82). Left/right along world X —
# same as PCB hands — so the pair is side-by-side when viewed from -Y.
LEFT_SPAWN_POS = np.array([-0.16, -0.18, 1.08], dtype=float)
RIGHT_SPAWN_POS = np.array([0.12, -0.18, 1.08], dtype=float)
# Stand at the table front (pots) facing the stove (+Y), like the PCB panda.
# Do not use the kitchen Franka mount at x=-0.66 / yaw 0: that is a side view.
KITCHEN_HAND_MOUNT = np.array([0.0, -0.50, LIBERO_TABLETOP_Z], dtype=float)
KITCHEN_HAND_CAMERA_POS = (0.0, -2.0, 1.9)
KITCHEN_HAND_CAMERA_LOOKAT = (0.0, 0.0, 0.85)
STOVE_HALF_M = np.array([0.15, 0.15, 0.08], dtype=float)
MOKA_HALF_M = np.array([0.08, 0.08, 0.10], dtype=float)


def _build_kitchen_scene8(sim: Unisis) -> dict[str, Any]:
    fixtures, graspable, _ = add_libero_objects_only(
        sim, libero_10_kitchen_scene8_object_configs()
    )
    blockers: list[tuple[Any, np.ndarray]] = []
    # Config order: kitchen_table, flat_stove_1, then two moka pots.
    if len(fixtures) >= 2:
        blockers.append((fixtures[1], STOVE_HALF_M))
    for pot in graspable:
        blockers.append((pot, MOKA_HALF_M))
    return {
        "harden": list(graspable),
        "blockers": blockers,
        "squeeze_target": None,
        "scene_label": "LIBERO-10 KITCHEN_SCENE8 (no Franka)",
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "RealSense RH56DFX teleop on LIBERO-10 KITCHEN_SCENE8 "
            "(put both moka pots on the stove; no Franka)"
        )
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--hand",
        choices=("left", "right", "both"),
        default="both",
        help="Which RH56DFX hand(s) to drive (default: both)",
    )
    args = parser.parse_args()
    hands = HAND_SIDES if args.hand == "both" else (args.hand,)
    run(
        args.port,
        hands,
        build_props=_build_kitchen_scene8,
        left_spawn=LEFT_SPAWN_POS,
        right_spawn=RIGHT_SPAWN_POS,
        camera_pos=KITCHEN_HAND_CAMERA_POS,
        camera_lookat=KITCHEN_HAND_CAMERA_LOOKAT,
        calibration=franka_teleop_calibration_for_mount(
            KITCHEN_HAND_MOUNT[:2].copy(),
            float(KITCHEN_HAND_MOUNT[2]),
            float(np.deg2rad(90.0)),
        ),
        skeleton_origin=KITCHEN_HAND_MOUNT + np.array([0.0, 0.0, 0.40], dtype=float),
    )


if __name__ == "__main__":
    main()
