from __future__ import annotations

from typing import Any

import numpy as np

from .genesis_adapter import GenesisAdapter


class GenesisUmiAdapter(GenesisAdapter):
    """Genesis adapter for the UMI floating parallel-jaw gripper MJCF."""

    DEFAULT_JOINT_NAMES = (
        "gripper_joint_x",
        "gripper_joint_y",
        "gripper_joint_z",
        "gripper_joint_rx",
        "gripper_joint_ry",
        "gripper_joint_rz",
        "left_finger_joint",
        "right_finger_joint",
    )
    DEFAULT_EE_LINK_NAME = "left_finger_holder"
    DEFAULT_FINGERS_DOF = (6, 7)
    DEFAULT_HAND_TO_GRASP_CENTER_LOCAL = (0.05, 0.0, 0.0)
    DEFAULT_GRIPPER_OPEN_WIDTH = 0.1
    DEFAULT_GRASP_FORCE = (-30.0, -30.0)
    DEFAULT_QPOS = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.025, 0.025)
    DEFAULT_JOINT_KP = (1000, 1000, 1000, 10, 10, 10, 100, 100)
    DEFAULT_JOINT_KV = (100, 100, 100, 10, 10, 10, 10, 10)
    DEFAULT_FORCE_LOWER = (-200, -200, -200, -50, -50, -50, -80, -80)
    DEFAULT_FORCE_UPPER = (200, 200, 200, 50, 50, 50, 80, 80)

    def get_max_opening_width(self) -> float:
        return self.gripper_open_width
