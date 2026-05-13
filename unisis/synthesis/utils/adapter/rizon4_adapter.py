from __future__ import annotations

from typing import Any

import numpy as np

from ..grasp.geometry import to_numpy
from .genesis_adapter import GenesisAdapter


class GenesisRizon4Adapter(GenesisAdapter):
    """Genesis Rizon4 adapter with a Flexiv GN01 gripper."""

    GN01_WIDTH_TO_KNUCKLE = 9.404
    GN01_KNUCKLE_OFFSET = -0.155

    DEFAULT_JOINT_NAMES = (
        "joint1",
        "joint2",
        "joint3",
        "joint4",
        "joint5",
        "joint6",
        "joint7",
        "left_outer_knuckle_joint",
        "left_inner_knuckle_joint",
        "left_inner_finger_joint",
        "right_outer_knuckle_joint",
        "right_inner_knuckle_joint",
        "right_inner_finger_joint",
    )
    DEFAULT_EE_LINK_NAME = "link7"
    DEFAULT_FINGERS_DOF = (7, 8, 9, 10, 11, 12)
    DEFAULT_HAND_TO_GRASP_CENTER_LOCAL = (0.0, 0.0, 0.239)
    DEFAULT_GRIPPER_OPEN_WIDTH = 0.1
    DEFAULT_QPOS = (
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.7854,
        0.7854,
        -0.7854,
        0.7854,
        0.7854,
        -0.7854,
    )
    DEFAULT_JOINT_KP = (
        4500,
        4500,
        3500,
        3500,
        2000,
        2000,
        2000,
        25,
        25,
        25,
        25,
        25,
        25,
    )
    DEFAULT_JOINT_KV = (
        450,
        450,
        350,
        350,
        200,
        200,
        200,
        3,
        3,
        3,
        3,
        3,
        3,
    )
    DEFAULT_FORCE_LOWER = (
        -60,
        -60,
        -32,
        -32,
        -20,
        -20,
        -20,
        -5,
        -5,
        -5,
        -5,
        -5,
        -5,
    )
    DEFAULT_FORCE_UPPER = (
        60,
        60,
        32,
        32,
        20,
        20,
        20,
        5,
        5,
        5,
        5,
        5,
        5,
    )
    DEFAULT_GRASP_FORCE = (-0.4, -0.4, 0.4, -0.4, -0.4, 0.4)

    def open_gripper(self, width: float | None = None) -> None:
        target_width = self.gripper_open_width if width is None else float(width)
        self.release_grasp_force()
        self.get_backend_robot().control_dofs_position(
            self._gn01_width_to_qpos(target_width),
            self._require_fingers_dof(),
        )

    def close_gripper(self) -> None:
        self.get_backend_robot().control_dofs_position(
            self._gn01_width_to_qpos(0.0),
            self._require_fingers_dof(),
        )

    def _with_gripper_width(self, qpos: Any, open_width: float) -> np.ndarray:
        qpos_arr = to_numpy(qpos).reshape(-1).copy()
        for finger_idx, finger_qpos in zip(
            self._require_fingers_dof(),
            self._gn01_width_to_qpos(open_width),
            strict=True,
        ):
            if finger_idx < qpos_arr.shape[0]:
                qpos_arr[finger_idx] = finger_qpos
        return qpos_arr

    def _gn01_width_to_qpos(self, width: float) -> np.ndarray:
        knuckle = (
            self.GN01_WIDTH_TO_KNUCKLE
            * float(np.clip(width, 0.0, self.gripper_open_width))
            + self.GN01_KNUCKLE_OFFSET
        )
        return np.array(
            [
                knuckle,
                knuckle,
                -knuckle,
                knuckle,
                knuckle,
                -knuckle,
            ],
            dtype=np.float32,
        )
