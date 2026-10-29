"""AnyTeleop baseline on LIBERO-90 KITCHEN_SCENE5 (bowl on plate)."""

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
from examples.teleop.realsense.libero.libero_90.kitchen_scene5 import (
    libero_90_kitchen_scene5_object_configs,
)
from examples.teleop.realsense.libero.libero_common import (
    DEFAULT_CAMERA_LOOKAT,
    DEFAULT_CAMERA_POS,
    DEFAULT_FRANKA_KITCHEN_BASE,
)

main = make_anyteleop_libero_main(
    description="AnyTeleop RealSense Franka on LIBERO-90 KITCHEN_SCENE5",
    scene_name="libero_90_kitchen_scene5",
    object_configs_fn=libero_90_kitchen_scene5_object_configs,
    franka_base_pos=DEFAULT_FRANKA_KITCHEN_BASE,
    camera_pos=DEFAULT_CAMERA_POS,
    camera_lookat=DEFAULT_CAMERA_LOOKAT,
    hover=[-0.20, 0.0, 1.15],
    base_yaw_rad=0.0,
    scene_yaml=(
        "examples/synthesis/scene_yaml/libero/libero_90/"
        "KITCHEN_SCENE5_put_the_black_bowl_on_the_plate.yaml"
    ),
)

if __name__ == "__main__":
    main()
