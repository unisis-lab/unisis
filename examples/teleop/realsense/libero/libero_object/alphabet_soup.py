"""LIBERO-OBJECT: alphabet soup into basket (official floor layout)."""

from __future__ import annotations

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

from libero_common import (
    DEFAULT_CAMERA_POS,
    make_libero_scene_runner,
)
from realsense_franka_genesis import LIBERO_ASSETS

LIBERO_OBJECT_FRANKA_BASE = np.array([-0.6, 0.0, 0.0])
LIBERO_OBJECT_CAMERA_LOOKAT = (0.0, 0.0, 0.3)


def libero_object_alphabet_soup_object_configs() -> list[dict[str, Any]]:
    scanned = LIBERO_ASSETS / "stable_scanned_objects"
    hope = LIBERO_ASSETS / "stable_hope_objects"
    z = 0.02
    return [
        {
            "name": "floor",
            "graspable": False,
            "fixed": True,
            "type": "mjcf",
            "file": str(LIBERO_ASSETS / "scenes/libero_floor_base_style.xml"),
            "position": [0.0, 0.0, 0.0],
        },
        {
            "name": "alphabet_soup_1",
            "graspable": True,
            "type": "mjcf",
            "file": str(hope / "alphabet_soup/alphabet_soup.xml"),
            "position": [-0.12, 0.24, z],
        },
        {
            "name": "basket_1",
            "graspable": False,
            "fixed": True,
            "type": "mjcf",
            "file": str(scanned / "basket/basket.xml"),
            "position": [0.0, -0.26, z],
        },
        {
            "name": "salad_dressing_1",
            "graspable": True,
            "type": "mjcf",
            "file": str(hope / "salad_dressing/salad_dressing.xml"),
            "position": [0.05, 0.1, z],
        },
        {
            "name": "cream_cheese_1",
            "graspable": True,
            "type": "mjcf",
            "file": str(hope / "cream_cheese/cream_cheese.xml"),
            "position": [-0.15, -0.06, z],
        },
        {
            "name": "milk_1",
            "graspable": True,
            "type": "mjcf",
            "file": str(hope / "milk/milk.xml"),
            "position": [0.1, 0.2, z],
        },
        {
            "name": "tomato_sauce_1",
            "graspable": True,
            "type": "mjcf",
            "file": str(hope / "tomato_sauce/tomato_sauce.xml"),
            "position": [0.15, -0.03, z],
        },
        {
            "name": "butter_1",
            "graspable": True,
            "type": "mjcf",
            "file": str(hope / "butter/butter.xml"),
            "position": [-0.2, 0.08, z],
        },
    ]


main = make_libero_scene_runner(
    description="RealSense Franka teleop on LIBERO-OBJECT alphabet soup in basket",
    object_configs_fn=libero_object_alphabet_soup_object_configs,
    franka_base_pos=LIBERO_OBJECT_FRANKA_BASE,
    camera_pos=DEFAULT_CAMERA_POS,
    camera_lookat=LIBERO_OBJECT_CAMERA_LOOKAT,
    scene_yaml="examples/synthesis/scene_yaml/libero/libero_object/pick_up_the_alphabet_soup_and_place_it_in_the_basket.yaml",
)

if __name__ == "__main__":
    main()
