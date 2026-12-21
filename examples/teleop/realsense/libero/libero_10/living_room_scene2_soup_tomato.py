"""LIBERO-10 LIVING_ROOM_SCENE2 teleop: alphabet soup + tomato sauce into basket."""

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


def libero_10_living_room_scene2_soup_tomato_object_configs() -> list[dict[str, Any]]:
    hope = LIBERO_ASSETS / "stable_hope_objects"
    scanned = LIBERO_ASSETS / "stable_scanned_objects"
    z = 0.57
    return _living_room_fixtures() + [
        {
            "name": "milk_1",
            "graspable": True,
            "type": "mjcf",
            "file": str(hope / "milk/milk.xml"),
            "position": [0.05, 0.1, z],
        },
        {
            "name": "cream_cheese_1",
            "graspable": True,
            "type": "mjcf",
            "file": str(hope / "cream_cheese/cream_cheese.xml"),
            "position": [0.1, 0.2, z],
        },
        {
            "name": "orange_juice_1",
            "graspable": True,
            "type": "mjcf",
            "file": str(hope / "orange_juice/orange_juice.xml"),
            "position": [0.0, 0.25, z],
        },
        {
            "name": "tomato_sauce_1",
            "graspable": True,
            "type": "mjcf",
            "file": str(hope / "tomato_sauce/tomato_sauce.xml"),
            "position": [-0.1, -0.05, z],
        },
        {
            "name": "alphabet_soup_1",
            "graspable": True,
            "type": "mjcf",
            "file": str(hope / "alphabet_soup/alphabet_soup.xml"),
            "position": [-0.1, 0.15, z],
        },
        {
            "name": "butter_1",
            "graspable": True,
            "type": "mjcf",
            "file": str(hope / "butter/butter.xml"),
            "position": [0.05, -0.05, z],
        },
        {
            "name": "ketchup_1",
            "graspable": True,
            "type": "mjcf",
            "file": str(hope / "ketchup/ketchup.xml"),
            "position": [-0.25, 0.15, z],
        },
        {
            "name": "basket_1",
            "graspable": False,
            "fixed": True,
            "type": "mjcf",
            "file": str(scanned / "basket/basket.xml"),
            "position": [0.0, -0.26, z],
        },
    ]


main = make_libero_scene_runner(
    description="RealSense Franka teleop on LIBERO-10 LIVING_ROOM_SCENE2 (soup+tomato in basket)",
    object_configs_fn=libero_10_living_room_scene2_soup_tomato_object_configs,
    franka_base_pos=DEFAULT_FRANKA_LIVING_ROOM_BASE,
    camera_pos=DEFAULT_CAMERA_POS,
    camera_lookat=LIVING_ROOM_CAMERA_LOOKAT,
    scene_yaml="examples/synthesis/scene_yaml/libero/libero_10/LIVING_ROOM_SCENE2_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket.yaml",
)

if __name__ == "__main__":
    main()
