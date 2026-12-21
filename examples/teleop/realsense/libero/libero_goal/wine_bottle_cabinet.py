"""LIBERO-GOAL task02: put the wine bottle on top of the cabinet (official layout)."""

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


def libero_goal02_wine_bottle_cabinet_object_configs() -> list[dict[str, Any]]:
    # Same tabletop layout as other libero_goal tasks (shared initial scene).
    scanned = LIBERO_ASSETS / "stable_scanned_objects"
    hope = LIBERO_ASSETS / "stable_hope_objects"
    turbo = LIBERO_ASSETS / "turbosquid_objects"
    articulated = LIBERO_ASSETS / "articulated_objects"
    return [
        {
            "name": "main_table",
            "graspable": False,
            "fixed": True,
            "type": "mjcf",
            "file": str(LIBERO_ASSETS / "scenes/libero_tabletop_base_style.xml"),
            "position": [0.0, 0.0, 0.0],
        },
        {
            "name": "wooden_cabinet_1",
            "graspable": False,
            "fixed": True,
            "type": "mjcf",
            "file": str(articulated / "wooden_cabinet.xml"),
            "position": [0.03, 0.24, LIBERO_TABLETOP_Z],
        },
        {
            "name": "flat_stove_1",
            "graspable": False,
            "fixed": True,
            "type": "mjcf",
            "file": str(articulated / "flat_stove.xml"),
            "position": [-0.41, -0.21, LIBERO_TABLETOP_Z],
        },
        {
            "name": "wine_rack_1",
            "graspable": False,
            "fixed": True,
            "type": "mjcf",
            "file": str(turbo / "wine_rack/wine_rack.xml"),
            "position": [-0.26, 0.26, LIBERO_TABLETOP_Z],
        },
        {
            "name": "akita_black_bowl_1",
            "graspable": True,
            "type": "mjcf",
            "file": str(scanned / "akita_black_bowl/akita_black_bowl.xml"),
            "position": [-0.09, 0.1, 0.79941],
        },
        {
            "name": "cream_cheese_1",
            "graspable": True,
            "type": "mjcf",
            "file": str(hope / "cream_cheese/cream_cheese.xml"),
            "position": [-0.05, -0.13, 0.809936],
        },
        {
            "name": "wine_bottle_1",
            "graspable": True,
            "type": "mjcf",
            "file": str(turbo / "wine_bottle/wine_bottle.xml"),
            "position": [-0.2, 0.05, 0.7999],
        },
        {
            "name": "plate_1",
            "graspable": False,
            "fixed": True,
            "type": "mjcf",
            "file": str(scanned / "plate/plate.xml"),
            "position": [0.05, 0.02, 0.803513],
        },
    ]


main = make_libero_scene_runner(
    description="RealSense Franka teleop on LIBERO-GOAL task02 (wine bottle on cabinet)",
    object_configs_fn=libero_goal02_wine_bottle_cabinet_object_configs,
    franka_base_pos=DEFAULT_FRANKA_KITCHEN_BASE,
    camera_pos=DEFAULT_CAMERA_POS,
    camera_lookat=DEFAULT_CAMERA_LOOKAT,
    scene_yaml="examples/synthesis/scene_yaml/libero/libero_goal/put_the_wine_bottle_on_top_of_the_cabinet.yaml",
)

if __name__ == "__main__":
    main()
