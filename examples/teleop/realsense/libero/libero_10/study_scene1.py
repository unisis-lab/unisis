"""LIBERO-10 STUDY_SCENE1 teleop: book into back compartment of the caddy."""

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
    DEFAULT_FRANKA_STUDY_BASE,
    STUDY_CAMERA_LOOKAT,
    make_libero_scene_runner,
)
from realsense_franka_genesis import LIBERO_ASSETS


def libero_10_study_scene1_object_configs() -> list[dict[str, Any]]:
    turbo = LIBERO_ASSETS / "turbosquid_objects"
    z = 0.9
    return [
        {
            "name": "study_table",
            "graspable": False,
            "fixed": True,
            "type": "mjcf",
            "file": str(LIBERO_ASSETS / "scenes/libero_study_base_style.xml"),
            "position": [0.0, 0.0, 0.0],
        },
        {
            "name": "desk_caddy_1",
            "graspable": False,
            "fixed": True,
            "type": "mjcf",
            "file": str(turbo / "desk_caddy/desk_caddy.xml"),
            "position": [-0.2, 0.14, z],
            "euler": [0.0, 0.0, 180.0],
        },
        {
            "name": "black_book_1",
            "graspable": True,
            "type": "mjcf",
            "file": str(turbo / "black_book/black_book.xml"),
            "position": [0.0, -0.15, z],
            "euler": [0.0, 0.0, -67.5],
        },
        {
            "name": "white_yellow_mug_1",
            "graspable": True,
            "type": "mjcf",
            "file": str(turbo / "white_yellow_mug/white_yellow_mug.xml"),
            "position": [0.1, 0.0, z],
        },
    ]


main = make_libero_scene_runner(
    description="RealSense Franka teleop on LIBERO-10 STUDY_SCENE1 (book into caddy)",
    object_configs_fn=libero_10_study_scene1_object_configs,
    franka_base_pos=DEFAULT_FRANKA_STUDY_BASE,
    camera_pos=DEFAULT_CAMERA_POS,
    camera_lookat=STUDY_CAMERA_LOOKAT,
    scene_yaml="examples/synthesis/scene_yaml/libero/libero_10/STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy.yaml",
)

if __name__ == "__main__":
    main()
