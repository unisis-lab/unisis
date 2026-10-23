"""AnyTeleop baseline on LIBERO-GOAL (wine bottle on cabinet)."""
from __future__ import annotations

import sys
from pathlib import Path

_SCENE_DIR = Path(__file__).resolve().parent
_AT_LIBERO = _SCENE_DIR.parent
_REALSENSE_LIBERO = Path(__file__).resolve().parents[3] / "realsense" / "LIBERO"
_REALSENSE_LIBERO10 = _REALSENSE_LIBERO / "libero_10"
_REALSENSE_SUITE = _REALSENSE_LIBERO / "libero_goal"
for _p in (_AT_LIBERO, _REALSENSE_LIBERO, _REALSENSE_LIBERO10, _REALSENSE_SUITE, _SCENE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from anyteleop_libero_common import make_anyteleop_libero_main
from libero_common import (
    DEFAULT_CAMERA_LOOKAT,
    DEFAULT_CAMERA_POS,
    DEFAULT_FRANKA_KITCHEN_BASE,
)
from wine_bottle_cabinet import (
    libero_goal02_wine_bottle_cabinet_object_configs,
)

main = make_anyteleop_libero_main(
    description="AnyTeleop RealSense Franka on LIBERO-GOAL wine bottle→cabinet",
    scene_name="libero_goal02_wine_bottle_cabinet",
    object_configs_fn=libero_goal02_wine_bottle_cabinet_object_configs,
    franka_base_pos=DEFAULT_FRANKA_KITCHEN_BASE,
    camera_pos=DEFAULT_CAMERA_POS,
    camera_lookat=DEFAULT_CAMERA_LOOKAT,
    hover=[-0.20, 0.0, 1.15],
    base_yaw_rad=0.0,
    scene_yaml=(
        "examples/synthesis/scene_yaml/libero/libero_goal/"
        "put_the_wine_bottle_on_top_of_the_cabinet.yaml"
    ),
)

if __name__ == "__main__":
    main()
