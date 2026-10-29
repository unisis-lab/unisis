from __future__ import annotations

import numpy as np

from examples.teleop.realsense.libero.libero_10.kitchen_scene6 import (
    libero_10_kitchen_scene6_object_configs,
)
from examples.teleop.realsense.libero.libero_common import (
    DEFAULT_FRANKA_KITCHEN_BASE,
    LIBERO_TABLETOP_Z,
)


def test_scene6_matches_official_yaml_layout() -> None:
    specs = {item["name"]: item for item in libero_10_kitchen_scene6_object_configs()}
    assert specs["kitchen_table"]["position"] == [0.0, 0.0, 0.0]
    assert specs["microwave_1"]["position"] == [0.0, 0.35, LIBERO_TABLETOP_Z]
    assert specs["white_yellow_mug_1"]["position"] == [0.0, 0.0, LIBERO_TABLETOP_Z]
    assert specs["white_yellow_mug_1"]["euler"] == [0.0, 0.0, -90.0]
    assert specs["porcelain_mug_1"]["position"] == [-0.1, -0.25, LIBERO_TABLETOP_Z]
    assert specs["microwave_1"]["initial_joints"]["microjoint"] == -1.697


def test_scene6_franka_base_and_task_spacing() -> None:
    specs = libero_10_kitchen_scene6_object_configs()
    mug = next(item for item in specs if item["name"] == "white_yellow_mug_1")
    micro = next(item for item in specs if item["name"] == "microwave_1")
    mug_xy = np.asarray(mug["position"][:2], dtype=float)
    micro_xy = np.asarray(micro["position"][:2], dtype=float)
    base_xy = DEFAULT_FRANKA_KITCHEN_BASE[:2]
    assert float(np.linalg.norm(mug_xy - micro_xy)) >= 0.30
    assert float(np.linalg.norm(mug_xy - base_xy)) >= 0.55
