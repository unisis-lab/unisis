"""AnyTeleop baseline on LIBERO-OBJECT (alphabet soup into basket)."""

from __future__ import annotations

import sys
from pathlib import Path

# Keep file-path launchers working from any current directory.
_PROJECT_ROOT = Path(__file__).resolve().parents[5]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from examples.teleop.anyteleop.libero.anyteleop_libero_common import (
    make_anyteleop_libero_main,
)
from examples.teleop.realsense.libero.libero_common import DEFAULT_CAMERA_POS
from examples.teleop.realsense.libero.libero_object.alphabet_soup import (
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
