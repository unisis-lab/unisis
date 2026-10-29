"""LIBERO-10 KITCHEN_SCENE3 teleop: turn on stove and put moka pot on it."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_SCENE_DIR = Path(__file__).resolve().parent
_LIBERO_DIR = _SCENE_DIR.parent
_TELEOP_DIR = _LIBERO_DIR.parent
for _p in (_TELEOP_DIR, _LIBERO_DIR, _SCENE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from libero_common import (
    DEFAULT_CAMERA_LOOKAT,
    DEFAULT_CAMERA_POS,
    DEFAULT_FRANKA_KITCHEN_BASE,
    LIBERO_TABLETOP_Z,
    make_libero_scene_runner,
)
from realsense_franka_genesis import LIBERO_ASSETS


def libero_10_kitchen_scene3_object_configs() -> list[dict[str, Any]]:
    scanned = LIBERO_ASSETS / "stable_scanned_objects"
    turbo = LIBERO_ASSETS / "turbosquid_objects"
    articulated = LIBERO_ASSETS / "articulated_objects"
    z = LIBERO_TABLETOP_Z
    return [
        {
            "name": "kitchen_table",
            "graspable": False,
            "fixed": True,
            "type": "mjcf",
            "file": str(
                LIBERO_ASSETS / "scenes/libero_kitchen_tabletop_base_style.xml"
            ),
            "position": [0.0, 0.0, 0.0],
        },
        {
            "name": "flat_stove_1",
            "graspable": False,
            "fixed": True,
            "type": "mjcf",
            "file": str(articulated / "flat_stove.xml"),
            "position": [-0.2, -0.2, z],
        },
        {
            "name": "chefmate_8_frypan_1",
            "graspable": True,
            "type": "mjcf",
            "file": str(scanned / "chefmate_8_frypan/chefmate_8_frypan.xml"),
            "position": [-0.05, 0.25, z],
        },
        {
            "name": "moka_pot_1",
            "graspable": True,
            "type": "mjcf",
            "file": str(turbo / "moka_pot/moka_pot.xml"),
            "position": [0.05, 0.0, 0.9],
        },
    ]


main = make_libero_scene_runner(
    description="RealSense Franka teleop on LIBERO-10 KITCHEN_SCENE3 (stove + moka pot)",
    object_configs_fn=libero_10_kitchen_scene3_object_configs,
    franka_base_pos=DEFAULT_FRANKA_KITCHEN_BASE,
    camera_pos=DEFAULT_CAMERA_POS,
    camera_lookat=DEFAULT_CAMERA_LOOKAT,
    scene_yaml="examples/synthesis/scene_yaml/libero/libero_10/KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it.yaml",
)

if __name__ == "__main__":
    main()
