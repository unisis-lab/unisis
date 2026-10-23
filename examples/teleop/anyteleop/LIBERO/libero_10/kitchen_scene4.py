"""AnyTeleop baseline on LIBERO-10 KITCHEN_SCENE4 (bowl into drawer)."""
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
from kitchen_scene4 import (
    libero_10_kitchen_scene4_object_configs,
)
from libero_common import (
    DEFAULT_CAMERA_LOOKAT,
    DEFAULT_CAMERA_POS,
    DEFAULT_FRANKA_KITCHEN_BASE,
)

main = make_anyteleop_libero_main(
    description="AnyTeleop RealSense Franka on LIBERO-10 KITCHEN_SCENE4",
    scene_name="libero_10_kitchen_scene4",
    object_configs_fn=libero_10_kitchen_scene4_object_configs,
    franka_base_pos=DEFAULT_FRANKA_KITCHEN_BASE,
    camera_pos=DEFAULT_CAMERA_POS,
    camera_lookat=DEFAULT_CAMERA_LOOKAT,
    hover=[-0.20, 0.0, 1.15],
    base_yaw_rad=0.0,
    scene_yaml=(
        "examples/synthesis/scene_yaml/libero/libero_10/"
        "KITCHEN_SCENE4_put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it.yaml"
    ),
)

if __name__ == "__main__":
    main()
