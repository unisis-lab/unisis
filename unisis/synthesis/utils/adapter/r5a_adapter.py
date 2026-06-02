from __future__ import annotations

from typing import Any

import numpy as np

from ..engines.grasp.geometry import quat_to_rotmat_wxyz, rotmat_to_quat_wxyz
from .genesis_adapter import GenesisAdapter


class GenesisR5aAdapter(GenesisAdapter):
    """Genesis R5a adapter with a two-finger prismatic gripper."""

    DEFAULT_JOINT_NAMES = (
        "joint1",
        "joint2",
        "joint3",
        "joint4",
        "joint5",
        "joint6",
        "joint7",
        "joint8",
    )
    DEFAULT_EE_LINK_NAME = "link6"
    DEFAULT_FINGERS_DOF = (6, 7)
    # DEFAULT_HAND_TO_GRASP_CENTER_LOCAL = (0.08757, 0.0, -0.0002536)
    DEFAULT_HAND_TO_GRASP_CENTER_LOCAL = (0.14, 0.0, 0.0)
    # DEFAULT_HAND_TO_GRASP_CENTER_LOCAL = (0, 0, 0)
    GRASP_FRAME_TO_LINK6_ROT = np.array(
        [
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    DEFAULT_GRIPPER_OPEN_WIDTH = 0.04
    DEFAULT_JOINT_KP = (4500, 4500, 3500, 3500, 2000, 2000, 100, 100)
    DEFAULT_JOINT_KV = (450, 450, 350, 350, 200, 200, 10, 10)
    DEFAULT_FORCE_LOWER = (-100, -100, -100, -100, -100, -100, -10, -10)
    DEFAULT_FORCE_UPPER = (100, 100, 100, 100, 100, 100, 10, 10)
    DEFAULT_GRASP_FORCE = (-10, -10)

    def apply_grasp_force(self, grasp_force: Any | None = None) -> None:
        """
        Keep R5a gripper stable after close command.

        GenesisAdapter.apply_grasp_force switches finger dofs to force mode.
        For R5a this often causes post-grasp drift/jitter in synthesis demos.
        We instead hold the current finger qpos in position mode.

        TODO: Add a configurable gripper-hold policy (e.g. position_hold vs
        force_hold) in synthesis adapter settings and select default per robot.
        """
        fingers_dof = self._require_fingers_dof()
        current_qpos = np.asarray(
            self.get_backend_robot().get_qpos(), dtype=np.float32
        ).reshape(-1)
        hold_qpos = current_qpos[fingers_dof]
        self.get_backend_robot().control_dofs_position([0, 0], fingers_dof)

    def grasp_center_to_hand_pose(
        self,
        grasp_center_pos: Any,
        grasp_quat: Any,
    ) -> tuple[np.ndarray, np.ndarray]:
        grasp_rotmat = quat_to_rotmat_wxyz(grasp_quat)
        link6_rotmat = grasp_rotmat @ self.GRASP_FRAME_TO_LINK6_ROT
        hand_pos = (
            np.asarray(grasp_center_pos, dtype=np.float64)
            - link6_rotmat @ self.get_hand_to_grasp_center_local()
        )
        return hand_pos, rotmat_to_quat_wxyz(link6_rotmat)
