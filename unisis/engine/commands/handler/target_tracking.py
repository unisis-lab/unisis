"""
Target Tracking Command Handler

Handles target tracking commands - when a specific target entity is dragged,
the robot arm will track it using inverse kinematics.
"""

from typing import Any, Dict, Optional

import numpy as np
import torch

from unisis.engine.commands.handler.handler import Handler


class TargetTrackingHandler(Handler):
    """
    Target Tracking Command Handler

    Monitors drag_entity commands for a specific target entity.
    When the target is dragged, triggers inverse kinematics to make the robot arm track it.

    Usage:
        handler = TargetTrackingHandler(
            target_entity_idx=target_cube.idx,
            robot_entity=robot,
            ee_link_name="hand",
            motors_dof_idx=[...]
        )
    """

    def __init__(
        self,
        target_entity_idx: int,
        robot_entity,
        ee_link_name: str,
        motors_dof_idx: list,
    ):
        """
        Initialize target tracking handler

        Args:
            target_entity_idx: Index of the target entity to track
            robot_entity: Robot entity object
            ee_link_name: Name of the end-effector link (e.g., "hand")
            motors_dof_idx: List of DOF indices for motors (excluding gripper)
        """
        self.target_entity_idx = target_entity_idx
        self.robot_entity = robot_entity
        self.ee_link_name = ee_link_name
        self.motors_dof_idx = motors_dof_idx
        self.ee_link = None  # Will be initialized when first used

    def _get_ee_link(self):
        """Get end-effector link (lazy initialization)"""
        if self.ee_link is None:
            self.ee_link = self.robot_entity.get_link(self.ee_link_name)
        return self.ee_link

    def can_handle(self, cmd: dict) -> bool:
        """Check if this is a drag_entity command for the target entity"""
        command_type = cmd.get("command_type", "")
        entity_idx = cmd.get("entity_idx", -1)
        is_target = (
            command_type == "drag_entity" and entity_idx == self.target_entity_idx
        )
        if is_target:
            print(
                f"[TargetTrackingHandler] Detected drag_entity command for target entity {entity_idx}"
            )
        return is_target

    def handle(self, cmd: dict, context: Dict[str, Any]) -> bool:
        """
        Handle target tracking - when target is dragged, make robot track it

        Args:
            cmd: Command dictionary, containing command_type, entity_idx, position_delta
            context: Context dictionary, containing scene, entity_map, callbacks
        """
        scene = context.get("scene")
        entity_map = context.get("entity_map", {})

        # Get target entity
        if self.target_entity_idx not in entity_map:
            return False

        target_entity = entity_map[self.target_entity_idx]

        try:
            # IMPORTANT: Get current position of target entity AFTER EntityHandler has updated it
            # EntityHandler (priority 3) runs before TargetTrackingHandler (priority 4),
            # so the position should already be updated by the time we read it here
            if len(target_entity.links) > 0:
                link_idx = [target_entity.links[0].idx]
                # Read position AFTER EntityHandler has updated it (they run in priority order)
                current_pos = scene.sim.rigid_solver.get_links_pos(link_idx)

                # Convert to numpy
                if isinstance(current_pos, torch.Tensor):
                    current_pos_np = current_pos.cpu().numpy()
                else:
                    current_pos_np = np.array(current_pos)

                # Extract current position
                if current_pos_np.ndim == 3:
                    target_pos = current_pos_np[0, 0]
                elif current_pos_np.ndim == 2:
                    target_pos = current_pos_np[0]
                else:
                    target_pos = current_pos_np

                # Convert to numpy array (ensure it's Python native type, not Tensor)
                if isinstance(target_pos, torch.Tensor):
                    target_pos = target_pos.cpu().numpy()
                target_pos = np.array(
                    [float(target_pos[0]), float(target_pos[1]), float(target_pos[2])]
                )

                # Get target orientation (default: keep current orientation or use a fixed orientation)
                # For simplicity, we'll use a fixed orientation (pointing down, like in keyboard_teleop.py)
                from scipy.spatial.transform import Rotation as R

                target_R = R.from_euler("y", np.pi)  # Same as keyboard_teleop.py
                target_quat = target_R.as_quat(scalar_first=True)

                # Calculate inverse kinematics
                ee_link = self._get_ee_link()
                q, err = self.robot_entity.inverse_kinematics(
                    link=ee_link, pos=target_pos, quat=target_quat, return_error=True
                )

                # Convert err to a scalar (err is a 6-element vector: [pos_x, pos_y, pos_z, rot_x, rot_y, rot_z])
                # Calculate error norm for logging
                err_value = 0.0
                try:
                    if isinstance(err, torch.Tensor):
                        err_np = err.cpu().numpy()
                    else:
                        err_np = np.array(err)
                    # Calculate position error norm (first 3 elements)
                    if len(err_np) >= 3:
                        err_value = float(np.linalg.norm(err_np[:3]))
                except Exception:
                    # If error conversion fails, just use 0.0 (don't block tracking)
                    err_value = 0.0

                # Control robot arm (exclude gripper, which is the last 2 DOFs)
                # q contains all DOFs including gripper, so we use q[:-2] to exclude gripper
                # motors_dof_idx should be np.arange(n_dofs - 2) to match q[:-2]
                if (
                    len(q) >= len(self.motors_dof_idx) + 2
                ):  # q should have gripper (2 DOFs)
                    q_arm = q[:-2]  # Exclude gripper (last 2 DOFs)
                    self.robot_entity.control_dofs_position(q_arm, self.motors_dof_idx)
                    # Only print occasionally to avoid log spam (every 10th call)
                    if not hasattr(self, "_tracking_call_count"):
                        self._tracking_call_count = 0
                    self._tracking_call_count += 1
                    if self._tracking_call_count % 10 == 0:
                        print(
                            f"[TargetTrackingHandler] ✓ Tracking target at position [{target_pos[0]:.3f}, {target_pos[1]:.3f}, {target_pos[2]:.3f}], IK pos error: {err_value:.6f}"
                        )
                    return True
                else:
                    print(
                        f"[TargetTrackingHandler] Warning: IK solution length {len(q)} < expected length {len(self.motors_dof_idx) + 2} (should include gripper)"
                    )
                    return False
            else:
                print(
                    f"[TargetTrackingHandler] Warning: Target entity {self.target_entity_idx} has no links"
                )
                return False

        except Exception as e:
            print(f"[TargetTrackingHandler] Failed to track target: {e}")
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
