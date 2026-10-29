"""LIBERO-10 KITCHEN_SCENE4 teleop: black bowl into bottom drawer and close."""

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


def libero_10_kitchen_scene4_object_configs() -> list[dict[str, Any]]:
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
            "name": "white_cabinet_1",
            "graspable": False,
            "fixed": True,
            "type": "mjcf",
            "file": str(articulated / "white_cabinet.xml"),
            "position": [0.0, -0.3, z],
            "euler": [0.0, 0.0, 180.0],
            "initial_joints": {"bottom_level": -0.15},
        },
        {
            "name": "wine_rack_1",
            "graspable": False,
            "fixed": True,
            "type": "mjcf",
            "file": str(turbo / "wine_rack/wine_rack.xml"),
            "position": [-0.1, 0.3, z],
            "euler": [0.0, 0.0, 180.0],
        },
        {
            "name": "akita_black_bowl_1",
            "graspable": True,
            "type": "mjcf",
            "file": str(scanned / "akita_black_bowl/akita_black_bowl.xml"),
            "position": [0.03, 0.18, z],
        },
        {
            "name": "wine_bottle_1",
            "graspable": True,
            "type": "mjcf",
            "file": str(turbo / "wine_bottle/wine_bottle.xml"),
            "position": [-0.15, -0.05, z],
        },
    ]


main = make_libero_scene_runner(
    description="RealSense Franka teleop on LIBERO-10 KITCHEN_SCENE4 (bowl into drawer)",
    object_configs_fn=libero_10_kitchen_scene4_object_configs,
    franka_base_pos=DEFAULT_FRANKA_KITCHEN_BASE,
    camera_pos=DEFAULT_CAMERA_POS,
    camera_lookat=DEFAULT_CAMERA_LOOKAT,
    scene_yaml="examples/synthesis/scene_yaml/libero/libero_10/KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it.yaml",
)

if __name__ == "__main__":
    main()
