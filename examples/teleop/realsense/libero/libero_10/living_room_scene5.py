"""LIBERO-10 LIVING_ROOM_SCENE5 teleop: white mug left plate, yellow-white mug right plate."""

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
    DEFAULT_CAMERA_POS,
    DEFAULT_FRANKA_LIVING_ROOM_BASE,
    LIVING_ROOM_CAMERA_LOOKAT,
    make_libero_scene_runner,
)
from realsense_franka_genesis import LIBERO_ASSETS


def _living_room_fixtures() -> list[dict[str, Any]]:
    return [
        {
            "name": "living_room_table",
            "graspable": False,
            "fixed": True,
            "type": "mjcf",
            "file": str(
                LIBERO_ASSETS / "scenes/living_room_table/living_room_table.xml"
            ),
            "position": [0.0, 0.0, 0.1],
            "euler": [0.0, 0.0, -90.0],
        },
        {
            "name": "living_room_background",
            "graspable": False,
            "fixed": True,
            "type": "mjcf",
            "file": str(LIBERO_ASSETS / "scenes/living_room/living_room.xml"),
            "position": [-1.7, 0.0, 0.1],
        },
        {
            "name": "wall_rear",
            "graspable": False,
            "fixed": True,
            "type": "box",
            "size": [0.02, 3.0, 3.0],
            "position": [-2.0, 0.0, 1.5],
            "surface_color": [0.72, 0.72, 0.70],
        },
    ]


def libero_10_living_room_scene5_object_configs() -> list[dict[str, Any]]:
    scanned = LIBERO_ASSETS / "stable_scanned_objects"
    turbo = LIBERO_ASSETS / "turbosquid_objects"
    z = 0.54
    return _living_room_fixtures() + [
        {
            "name": "plate_1",
            "graspable": False,
            "fixed": True,
            "type": "mjcf",
            "file": str(scanned / "plate/plate.xml"),
            "position": [0.1, 0.25, z],
        },
        {
            "name": "plate_2",
            "graspable": False,
            "fixed": True,
            "type": "mjcf",
            "file": str(scanned / "plate/plate.xml"),
            "position": [0.1, -0.25, z],
        },
        {
            "name": "porcelain_mug_1",
            "graspable": True,
            "type": "mjcf",
            "file": str(turbo / "porcelain_mug/porcelain_mug.xml"),
            "position": [0.1, -0.1, z],
            "euler": [0.0, 0.0, 90.0],
        },
        {
            "name": "red_coffee_mug_1",
            "graspable": True,
            "type": "mjcf",
            "file": str(turbo / "red_coffee_mug/red_coffee_mug.xml"),
            "position": [-0.1, 0.0, z],
        },
        {
            "name": "white_yellow_mug_1",
            "graspable": True,
            "type": "mjcf",
            "file": str(turbo / "white_yellow_mug/white_yellow_mug.xml"),
            "position": [0.05, 0.125, z],
            "euler": [0.0, 0.0, 90.0],
        },
    ]


main = make_libero_scene_runner(
    description="RealSense Franka teleop on LIBERO-10 LIVING_ROOM_SCENE5 (mugs on plates)",
    object_configs_fn=libero_10_living_room_scene5_object_configs,
    franka_base_pos=DEFAULT_FRANKA_LIVING_ROOM_BASE,
    camera_pos=DEFAULT_CAMERA_POS,
    camera_lookat=LIVING_ROOM_CAMERA_LOOKAT,
    scene_yaml="examples/synthesis/scene_yaml/libero/libero_10/LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate.yaml",
)

if __name__ == "__main__":
    main()
