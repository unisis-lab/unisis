from __future__ import annotations

import numpy as np

from ..engines.grasp.geometry import to_numpy
from .genesis_adapter import GenesisAdapter


class GenesisRealbot29Adapter(GenesisAdapter):
    """Genesis adapter for the right arm and gripper of Realbot29."""

    ARM_JOINT_NAMES = tuple(f"right_arm_{index}_joint" for index in range(1, 8))
    GRIPPER_DRIVER_JOINT_NAME = "right_gripper_l_joint1"

    DEFAULT_JOINT_NAMES = (*ARM_JOINT_NAMES, GRIPPER_DRIVER_JOINT_NAME)
    DEFAULT_EE_LINK_NAME = "right_gripper_base_Link"
    DEFAULT_FINGERS_DOF = None
    FINGER_TIP_LINK_NAMES = (
        "right_gripper_l_Link3",
        "right_gripper_r_Link3",
    )

    # The gripper fingers extend along local +Z from the gripper base.
    DEFAULT_HAND_TO_GRASP_CENTER_LOCAL = (0.0, 0.0, 0.15)
    DEFAULT_GRIPPER_OPEN_WIDTH = 0.09
    GRIPPER_OPEN_QPOS = 0.0
    GRIPPER_CLOSED_QPOS = -0.78

    # A downward-facing ready pose with the right hand behind the mobile base.
    DEFAULT_QPOS = (-0.397, 0.0, 0.0, 0.0, 0.0, 0.0, -0.382, 0.0)
    DEFAULT_JOINT_KP = (3000, 3000, 2500, 2500, 1500, 1000, 800, 300)
    DEFAULT_JOINT_KV = (300, 300, 250, 250, 150, 100, 80, 30)
    DEFAULT_FORCE_LOWER = (-100, -100, -80, -80, -50, -40, -30, -40)
    DEFAULT_FORCE_UPPER = (100, 100, 80, 80, 50, 40, 30, 40)
    DEFAULT_GRASP_FORCE = (-12.0,)

    def _require_fingers_dof(self) -> list[int]:
        if self.fingers_dof is None:
            self.fingers_dof = [
                self._resolve_single_joint_index(self.GRIPPER_DRIVER_JOINT_NAME)
            ]
        return list(self.fingers_dof)

    def _resolve_motion_joint_indices(self) -> list[int]:
        if self._motion_joint_indices_cache is None:
            self._motion_joint_indices_cache = [
                self._resolve_single_joint_index(joint_name)
                for joint_name in self.ARM_JOINT_NAMES
            ]
        return list(self._motion_joint_indices_cache)

    def get_default_open_width(self) -> float:
        return self.get_max_opening_width()

    def get_max_opening_width(self) -> float:
        return self.gripper_open_width

    def get_gripper_opening(self) -> float:
        position = self.get_backend_robot().get_dofs_position(self._require_fingers_dof())
        angle = float(to_numpy(position).reshape(-1)[0])
        fraction = (angle - self.GRIPPER_CLOSED_QPOS) / (
            self.GRIPPER_OPEN_QPOS - self.GRIPPER_CLOSED_QPOS
        )
        return fraction * self.get_max_opening_width()

    def opening_width_to_finger_qpos(self, opening_width: float) -> float:
        """Convert fingertip span in meters to the gripper driver angle."""
        width = float(np.clip(opening_width, 0.0, self.get_max_opening_width()))
        open_fraction = width / self.get_max_opening_width()
        return self.GRIPPER_CLOSED_QPOS + open_fraction * (
            self.GRIPPER_OPEN_QPOS - self.GRIPPER_CLOSED_QPOS
        )
