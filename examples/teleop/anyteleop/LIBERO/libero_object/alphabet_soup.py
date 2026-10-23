"""AnyTeleop baseline on LIBERO-OBJECT (alphabet soup into basket)."""
from __future__ import annotations

import sys
from pathlib import Path

_SCENE_DIR = Path(__file__).resolve().parent
_AT_LIBERO = _SCENE_DIR.parent
_REALSENSE_LIBERO = Path(__file__).resolve().parents[3] / "realsense" / "LIBERO"
_REALSENSE_LIBERO10 = _REALSENSE_LIBERO / "libero_10"
_REALSENSE_SUITE = _REALSENSE_LIBERO / "libero_object"
for _p in (_AT_LIBERO, _REALSENSE_LIBERO, _REALSENSE_LIBERO10, _REALSENSE_SUITE, _SCENE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from anyteleop_libero_common import make_anyteleop_libero_main
from libero_common import DEFAULT_CAMERA_POS
from alphabet_soup import (
    LIBERO_OBJECT_CAMERA_LOOKAT,
    LIBERO_OBJECT_FRANKA_BASE,
    libero_object_alphabet_soup_object_configs,
)

main = make_anyteleop_libero_main(
    description="AnyTeleop RealSense Franka on LIBERO-OBJECT alphabet soup",
    scene_name="libero_object_alphabet_soup",
    object_configs_fn=libero_object_alphabet_soup_object_configs,
    franka_base_pos=LIBERO_OBJECT_FRANKA_BASE,
    camera_pos=DEFAULT_CAMERA_POS,
    camera_lookat=LIBERO_OBJECT_CAMERA_LOOKAT,
    hover=[-0.15, 0.0, 0.35],
    base_yaw_rad=0.0,
    scene_yaml=(
        "examples/synthesis/scene_yaml/libero/libero_object/"
        "pick_up_the_alphabet_soup_and_place_it_in_the_basket.yaml"
    ),
)

if __name__ == "__main__":
    main()
