"""AnyTeleop baseline on LIBERO-10 LIVING_ROOM_SCENE5 (mugs on plates)."""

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
from examples.teleop.realsense.libero.libero_10.living_room_scene5 import (
    libero_10_living_room_scene5_object_configs,
)
from examples.teleop.realsense.libero.libero_common import (
    DEFAULT_CAMERA_POS,
    DEFAULT_FRANKA_LIVING_ROOM_BASE,
    LIVING_ROOM_CAMERA_LOOKAT,
)

main = make_anyteleop_libero_main(
    description="AnyTeleop RealSense Franka on LIBERO-10 LIVING_ROOM_SCENE5",
    scene_name="libero_10_living_room_scene5",
    object_configs_fn=libero_10_living_room_scene5_object_configs,
    franka_base_pos=DEFAULT_FRANKA_LIVING_ROOM_BASE,
    camera_pos=DEFAULT_CAMERA_POS,
    camera_lookat=LIVING_ROOM_CAMERA_LOOKAT,
    hover=[-0.10, 0.0, 0.95],
    base_yaw_rad=0.0,
    scene_yaml=(
        "examples/synthesis/scene_yaml/libero/libero_10/"
        "LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate.yaml"
    ),
)

if __name__ == "__main__":
    main()
