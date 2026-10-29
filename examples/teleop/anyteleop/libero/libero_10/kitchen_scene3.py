"""AnyTeleop baseline on LIBERO-10 KITCHEN_SCENE3 (stove + moka pot)."""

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
from examples.teleop.realsense.libero.libero_10.kitchen_scene3 import (
    libero_10_kitchen_scene3_object_configs,
)
from examples.teleop.realsense.libero.libero_common import (
    DEFAULT_CAMERA_LOOKAT,
    DEFAULT_CAMERA_POS,
    DEFAULT_FRANKA_KITCHEN_BASE,
)

main = make_anyteleop_libero_main(
    description="AnyTeleop RealSense Franka on LIBERO-10 KITCHEN_SCENE3",
    scene_name="libero_10_kitchen_scene3",
    object_configs_fn=libero_10_kitchen_scene3_object_configs,
    franka_base_pos=DEFAULT_FRANKA_KITCHEN_BASE,
    camera_pos=DEFAULT_CAMERA_POS,
    camera_lookat=DEFAULT_CAMERA_LOOKAT,
    hover=[-0.20, 0.0, 1.15],
    base_yaw_rad=0.0,
    scene_yaml=(
        "examples/synthesis/scene_yaml/libero/libero_10/"
        "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it.yaml"
    ),
)

if __name__ == "__main__":
    main()
