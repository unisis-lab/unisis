"""AnyTeleop baseline on LIBERO-10 LIVING_ROOM_SCENE2 (cheese+butter into basket)."""
from __future__ import annotations

import sys
from pathlib import Path

_SCENE_DIR = Path(__file__).resolve().parent
_AT_LIBERO = _SCENE_DIR.parent
_REALSENSE_LIBERO = Path(__file__).resolve().parents[3] / "realsense" / "LIBERO"
_REALSENSE_LIBERO10 = _REALSENSE_LIBERO / "libero_10"
_REALSENSE_SUITE = _REALSENSE_LIBERO / "libero_10"
for _p in (_AT_LIBERO, _REALSENSE_LIBERO, _REALSENSE_LIBERO10, _REALSENSE_SUITE, _SCENE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from anyteleop_libero_common import make_anyteleop_libero_main
from living_room_scene2_cheese_butter import (
    libero_10_living_room_scene2_cheese_butter_object_configs,
)
from libero_common import (
    DEFAULT_CAMERA_POS,
    DEFAULT_FRANKA_LIVING_ROOM_BASE,
    LIVING_ROOM_CAMERA_LOOKAT,
)

main = make_anyteleop_libero_main(
    description="AnyTeleop RealSense Franka on LIBERO-10 LIVING_ROOM_SCENE2 cheese+butter",
    scene_name="libero_10_living_room_scene2_cheese_butter",
    object_configs_fn=libero_10_living_room_scene2_cheese_butter_object_configs,
    franka_base_pos=DEFAULT_FRANKA_LIVING_ROOM_BASE,
    camera_pos=DEFAULT_CAMERA_POS,
    camera_lookat=LIVING_ROOM_CAMERA_LOOKAT,
    hover=[-0.10, 0.0, 0.95],
    base_yaw_rad=0.0,
    scene_yaml=(
        "examples/synthesis/scene_yaml/libero/libero_10/"
        "LIVING_ROOM_SCENE2_put_both_the_cream_cheese_box_and_the_butter_in_the_basket.yaml"
    ),
)

if __name__ == "__main__":
    main()
