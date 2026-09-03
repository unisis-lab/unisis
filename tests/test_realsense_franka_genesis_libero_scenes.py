from __future__ import annotations

import numpy as np

from examples.teleop.realsense_franka_genesis_libero_90_kitchen_scene5 import (
    libero_90_kitchen_scene5_object_configs,
)
from examples.teleop.realsense_franka_genesis_libero_common import DEFAULT_FRANKA_KITCHEN_BASE
from examples.teleop.realsense_franka_genesis_libero_goal_bowl_plate import (
    libero_goal_bowl_plate_object_configs,
)
from examples.teleop.realsense_franka_genesis_libero_object_alphabet_soup import (
    LIBERO_OBJECT_FRANKA_BASE,
    libero_object_alphabet_soup_object_configs,
)


def test_libero_90_scene5_official_positions() -> None:
    specs = {item["name"]: item for item in libero_90_kitchen_scene5_object_configs()}
    assert specs["akita_black_bowl_1"]["position"] == [0.03, 0.15, 0.79941]
    assert specs["plate_1"]["position"] == [-0.05, 0.25, 0.803513]
    assert specs["white_cabinet_1"]["euler"] == [0.0, 0.0, -180.0]


def test_libero_goal_bowl_plate_official_positions() -> None:
    specs = {item["name"]: item for item in libero_goal_bowl_plate_object_configs()}
    assert specs["main_table"]["file"].endswith("libero_tabletop_base_style.xml")
    assert specs["akita_black_bowl_1"]["position"] == [-0.09, 0.1, 0.79941]
    assert specs["plate_1"]["position"] == [0.05, 0.02, 0.803513]


def test_libero_object_alphabet_soup_floor_layout() -> None:
    specs = {item["name"]: item for item in libero_object_alphabet_soup_object_configs()}
    assert specs["floor"]["file"].endswith("libero_floor_base_style.xml")
    assert specs["alphabet_soup_1"]["position"] == [-0.12, 0.24, 0.02]
    assert specs["basket_1"]["position"] == [0.0, -0.26, 0.02]
    np.testing.assert_allclose(LIBERO_OBJECT_FRANKA_BASE, [-0.6, 0.0, 0.0])


def test_libero_kitchen_scenes_share_franka_base() -> None:
    np.testing.assert_allclose(DEFAULT_FRANKA_KITCHEN_BASE, [-0.66, 0.0, 0.82])
