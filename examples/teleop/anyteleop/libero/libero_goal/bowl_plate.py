"""AnyTeleop baseline on LIBERO-GOAL (bowl on plate)."""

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
from examples.teleop.realsense.libero.libero_common import (
    DEFAULT_CAMERA_LOOKAT,
    DEFAULT_CAMERA_POS,
    DEFAULT_FRANKA_KITCHEN_BASE,
)
from examples.teleop.realsense.libero.libero_goal.bowl_plate import (
    libero_goal_bowl_plate_object_configs,
)

main = make_anyteleop_libero_main(
    description="AnyTeleop RealSense Franka on LIBERO-GOAL bowl→plate",
    scene_name="libero_goal_bowl_plate",
    object_configs_fn=libero_goal_bowl_plate_object_configs,
    franka_base_pos=DEFAULT_FRANKA_KITCHEN_BASE,
    camera_pos=DEFAULT_CAMERA_POS,
    camera_lookat=DEFAULT_CAMERA_LOOKAT,
    hover=[-0.20, 0.0, 1.15],
    base_yaw_rad=0.0,
    scene_yaml=(
        "examples/synthesis/scene_yaml/libero/libero_goal/put_the_bowl_on_the_plate.yaml"
    ),
)

if __name__ == "__main__":
    main()
