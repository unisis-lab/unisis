"""LIBERO-90 KITCHEN_SCENE5: black bowl on plate (official layout)."""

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


def libero_90_kitchen_scene5_object_configs() -> list[dict[str, Any]]:
    scanned = LIBERO_ASSETS / "stable_scanned_objects"
    hope = LIBERO_ASSETS / "stable_hope_objects"
    articulated = LIBERO_ASSETS / "articulated_objects"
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
            "position": [0.0, -0.3, LIBERO_TABLETOP_Z],
            "euler": [0.0, 0.0, -180.0],
        },
        {
            "name": "akita_black_bowl_1",
            "graspable": True,
            "type": "mjcf",
            "file": str(scanned / "akita_black_bowl/akita_black_bowl.xml"),
            "position": [0.03, 0.15, 0.79941],
        },
        {
            "name": "plate_1",
            "graspable": False,
            "fixed": True,
            "type": "mjcf",
            "file": str(scanned / "plate/plate.xml"),
            "position": [-0.05, 0.25, 0.803513],
        },
        {
            "name": "ketchup_1",
            "graspable": True,
            "type": "mjcf",
            "file": str(hope / "ketchup/ketchup.xml"),
            "position": [-0.1, 0.1, LIBERO_TABLETOP_Z],
        },
    ]


main = make_libero_scene_runner(
    description="RealSense Franka teleop on LIBERO-90 KITCHEN_SCENE5 (bowl on plate)",
    object_configs_fn=libero_90_kitchen_scene5_object_configs,
    franka_base_pos=DEFAULT_FRANKA_KITCHEN_BASE,
    camera_pos=DEFAULT_CAMERA_POS,
    camera_lookat=DEFAULT_CAMERA_LOOKAT,
    scene_yaml="examples/synthesis/scene_yaml/libero/libero_90/KITCHEN_SCENE5_put_the_black_bowl_on_the_plate.yaml",
)

if __name__ == "__main__":
    main()
