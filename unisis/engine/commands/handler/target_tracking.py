"""
Target Tracking Command Handler

Handles target tracking commands - when a specific target entity is dragged,
the robot arm will track it using inverse kinematics.
Uses Unisis entity API and state collector for engine-agnostic behavior.
"""
import logging
from typing import Any, Dict, List, Optional

import numpy as np

from unisis.engine.commands.handler.handler import Handler

logger = logging.getLogger(__name__)


class TargetTrackingHandler(Handler):
    """
    Target Tracking Command Handler

    Monitors drag_entity commands for a specific target entity.
    When the target is dragged, triggers inverse kinematics to make the robot arm track it.
    robot_entity is Unisis BaseEntity (engine-agnostic); target position from state collector.
    """

    def __init__(
        self,
        target_entity_idx: int,
        robot_entity: Any,
        ee_link_name: str,
        motors_dof_idx: list,
    ):
        """
        Args:
            target_entity_idx: Backend index of the target entity to track
            robot_entity: Unisis BaseEntity (robot), not backend entity
            ee_link_name: Name of the end-effector link (e.g., "hand")
            motors_dof_idx: List of DOF indices for motors (excluding gripper)
        """
        self.target_entity_idx = target_entity_idx
        self.robot_entity = robot_entity
        self.ee_link_name = ee_link_name
        self.motors_dof_idx = list(motors_dof_idx)

    def can_handle(self, cmd: dict) -> bool:
        """Check if this is a drag_entity command for the target entity"""
        command_type = cmd.get("command_type", "")
        entity_idx = cmd.get("entity_idx", -1)
        is_target = (
            command_type == "drag_entity" and entity_idx == self.target_entity_idx
        )
        if is_target:
            logger.info(f"[TargetTrackingHandler] Detected drag_entity command for target entity {entity_idx}")
        return is_target

    def handle(self, cmd: dict, context: Dict[str, Any]) -> bool:
        """
        Handle target tracking: get target position from state collector,
        solve IK and control joints via Unisis entity API (engine-agnostic).
        """
        scene = context.get("scene")
        server = context.get("server")
        if scene is None or server is None:
            return False

        # Get target position from state collector (engine-agnostic)
        state_collector = getattr(server, "state_data_collector", None)
        if state_collector is None or not hasattr(
            state_collector, "get_entity_position"
        ):
            return False
        target_pos_list: Optional[List[float]] = state_collector.get_entity_position(
            scene, self.target_entity_idx
        )
        if not target_pos_list or len(target_pos_list) < 3:
            return False

        target_pos = np.array(
            [
                float(target_pos_list[0]),
                float(target_pos_list[1]),
                float(target_pos_list[2]),
            ]
        )

        try:
            from scipy.spatial.transform import Rotation as R

            target_R = R.from_euler("y", np.pi)
            target_quat = target_R.as_quat(scalar_first=True)

            q, err = self.robot_entity.inverse_kinematics(
                target_pos=target_pos.tolist(),
                ee_link_name=self.ee_link_name,
                target_quat=target_quat.tolist(),
                return_error=True,
            )

            err_value = 0.0
            try:
                err_np = np.array(err)
                if len(err_np) >= 3:
                    err_value = float(np.linalg.norm(err_np[:3]))
            except (TypeError, ValueError) as exc:
                logger.debug("TargetTrackingHandler error norm fallback: %s", exc)

            q_arr = np.asarray(q).reshape(-1)
            if self.motors_dof_idx and max(self.motors_dof_idx) < len(q_arr):
                q_arm = q_arr[self.motors_dof_idx]
                self.robot_entity.control_joint_positions(
                    q_arm.tolist(), joint_indices=self.motors_dof_idx
                )
                if not hasattr(self, "_tracking_call_count"):
                    self._tracking_call_count = 0
                self._tracking_call_count += 1
                if self._tracking_call_count % 10 == 0:
                    logger.debug(f"[TargetTrackingHandler] ✓ Tracking target at [{target_pos[0]:.3f}, {target_pos[1]:.3f}, {target_pos[2]:.3f}], IK pos error: {err_value:.6f}")
                return True
            return False
        except Exception as e:
            logger.warning(f"[TargetTrackingHandler] Failed to track target: {e}")
            import traceback

            traceback.print_exc()
            return False

    @property
    def priority(self) -> int:
        """Target tracking has lower priority than entity handler (so entity position is updated first)"""
        return 4  # Lower than EntityHandler (priority 3)

    @property
    def command_type(self) -> str:
        return "target_tracking"
