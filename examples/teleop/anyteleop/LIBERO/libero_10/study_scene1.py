"""AnyTeleop baseline on LIBERO-10 STUDY_SCENE1 (book into caddy)."""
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
from study_scene1 import (
    libero_10_study_scene1_object_configs,
)
from libero_common import (
    DEFAULT_CAMERA_POS,
    DEFAULT_FRANKA_STUDY_BASE,
    STUDY_CAMERA_LOOKAT,
)

main = make_anyteleop_libero_main(
    description="AnyTeleop RealSense Franka on LIBERO-10 STUDY_SCENE1",
    scene_name="libero_10_study_scene1",
    object_configs_fn=libero_10_study_scene1_object_configs,
    franka_base_pos=DEFAULT_FRANKA_STUDY_BASE,
    camera_pos=DEFAULT_CAMERA_POS,
    camera_lookat=STUDY_CAMERA_LOOKAT,
    hover=[-0.30, 0.0, 1.20],
    base_yaw_rad=0.0,
    scene_yaml=(
        "examples/synthesis/scene_yaml/libero/libero_10/"
        "STUDY_SCENE1_pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy.yaml"
    ),
)

if __name__ == "__main__":
    main()
