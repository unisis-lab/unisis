"""LIBERO-10 KITCHEN_SCENE6 teleop: yellow-white mug into microwave and close."""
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

from realsense_franka_genesis import LIBERO_ASSETS
from realsense_franka_genesis import MICROWAVE_OPEN_DOOR_RAD
from libero_common import (
    DEFAULT_CAMERA_LOOKAT,
    DEFAULT_CAMERA_POS,
    DEFAULT_FRANKA_KITCHEN_BASE,
    LIBERO_TABLETOP_Z,
    make_libero_scene_runner,
)


def libero_10_kitchen_scene6_object_configs() -> list[dict[str, Any]]:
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


main = make_libero_scene_runner(
    description="RealSense Franka teleop on LIBERO-10 KITCHEN_SCENE6 (mug into microwave)",
    object_configs_fn=libero_10_kitchen_scene6_object_configs,
    franka_base_pos=DEFAULT_FRANKA_KITCHEN_BASE,
    camera_pos=DEFAULT_CAMERA_POS,
    camera_lookat=DEFAULT_CAMERA_LOOKAT,
    scene_yaml="examples/synthesis/scene_yaml/libero/libero_10/KITCHEN_SCENE6_put_the_yellow_and_white_mug_in_the_microwave_and_close_it.yaml",
)

if __name__ == "__main__":
    main()
