"""
Interactive IK Command Handler

Handles interactive inverse kinematics commands - when end-effector links are dragged,
the robot will track them using inverse kinematics with multi-link support.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from unisis.engine.commands.handler.handler import Handler


class InteractiveIKHandler(Handler):
    """
    Interactive IK Command Handler

    Supports interactive dragging of multiple end-effector links with inverse kinematics.
    When enabled, dragging end-effector entities will cause the robot to track them.

    Configuration example:
        handler = InteractiveIKHandler(
            robot_entity=robot,
            end_effector_configs=[
                {
                    "entity_idx": ee1_entity.idx,
                    "link_name": "hand_left",
                    "motors_dof_idx": list(range(7)),  # First 7 DOFs for left arm
                },
                {
                    "entity_idx": ee2_entity.idx,
                    "link_name": "hand_right",
                    "motors_dof_idx": list(range(7, 14)),  # Next 7 DOFs for right arm
                }
            ]
        )
    """

    def __init__(
        self,
        robot_entity,
        end_effector_configs: List[Dict[str, Any]],
        enabled: bool = False,
        plugin=None,
    ):
        """
        Initialize interactive IK handler

        Args:
            robot_entity: Robot entity object
            end_effector_configs: List of end-effector configurations
                Each config should contain:
                - entity_idx: Entity index of the end-effector marker
                - link_name: Name of the robot link to control
                - motors_dof_idx: List of DOF indices for this end-effector
                - quat: Optional target quaternion (default: pointing down)
            enabled: Whether IK is initially enabled
            plugin: UnitySyncPlugin instance for sending commands
        """
        self.robot_entity = robot_entity
        self.end_effector_configs = end_effector_configs
        self.enabled = enabled
        self.plugin = plugin

        # Cache for end-effector links (lazy initialization)
        self._ee_links = {}
        self._ee_entities = {}

        # Tracking state
        self._tracking_call_count = 0

    def set_enabled(self, enabled: bool):
        """Enable or disable interactive IK"""
        self.enabled = enabled
        print(
            f"[InteractiveIKHandler] {'Enabled' if enabled else 'Disabled'} interactive IK"
        )

        # When enabled, send gizmos information
        if enabled:
            self._send_gizmos_info()

    def _send_gizmos_info(self):
        """Send information about IK gizmos to Unity"""
        ee_info_list = []
        for i, config in enumerate(self.end_effector_configs):
            ee_info = {
                "entity_idx": config["entity_idx"],
                "link_name": config["link_name"],
                "color": self._get_color_for_ee(i),
            }
            ee_info_list.append(ee_info)

        # Send command to Unity via plugin
        ik_gizmos_cmd = {
            "command_type": "ik_gizmos",
            "enable": True,
            "end_effectors": ee_info_list,
        }

        if self.plugin:
            self.plugin.send_command(ik_gizmos_cmd)
            print(
                f"[InteractiveIKHandler] Sent IK gizmos command for {len(ee_info_list)} end-effectors"
            )
        else:
            print(
                f"[InteractiveIKHandler] Cannot send IK gizmos command - no plugin available"
            )
            print(
                f"[InteractiveIKHandler] Gizmos info for {len(ee_info_list)} end-effectors: {ee_info_list}"
            )

    def _get_color_for_ee(self, index: int) -> str:
        """Get color name for end-effector based on index"""
        colors = ["red", "green", "blue", "orange", "purple", "yellow"]
        return colors[index % len(colors)]

    def _get_ee_link(self, link_name: str):
        """Get end-effector link (lazy initialization)"""
        if link_name not in self._ee_links:
            self._ee_links[link_name] = self.robot_entity.get_link(link_name)
        return self._ee_links[link_name]

    def _get_config_for_entity(self, entity_idx: int) -> Optional[Dict[str, Any]]:
        """Find configuration for a given entity index"""
        for config in self.end_effector_configs:
            if config["entity_idx"] == entity_idx:
                return config
        return None

    def can_handle(self, cmd: dict) -> bool:
        """Check if this is a drag_entity command for an end-effector when IK is enabled"""
        if not self.enabled:
            return False

        command_type = cmd.get("command_type", "")
        entity_idx = cmd.get("entity_idx", -1)

        if command_type == "drag_entity":
            config = self._get_config_for_entity(entity_idx)
            if config:
                if (
                    not hasattr(self, "_last_logged_entity")
                    or self._last_logged_entity != entity_idx
                ):
                    print(
                        f"[InteractiveIKHandler] Detected drag_entity command for end-effector entity {entity_idx} ({config['link_name']})"
                    )
                    self._last_logged_entity = entity_idx
                return True

        return False

    def handle(self, cmd: dict, context: Dict[str, Any]) -> bool:
        """
        Handle interactive IK - when end-effector is dragged, make robot track it

        Args:
            cmd: Command dictionary, containing command_type, entity_idx, position_delta
            context: Context dictionary, containing scene, entity_map, callbacks
        """
        scene = context.get("scene")
        entity_map = context.get("entity_map", {})

        entity_idx = cmd.get("entity_idx", -1)
        config = self._get_config_for_entity(entity_idx)

        if not config:
            return False

        try:
            # Get target entity
            if entity_idx not in entity_map:
                print(
                    f"[InteractiveIKHandler] Target entity {entity_idx} not found in entity_map"
                )
                return False

            target_entity = entity_map[entity_idx]

            # Get current position of target entity AFTER EntityHandler has updated it
            if len(target_entity.links) > 0:
                link_idx = [target_entity.links[0].idx]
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

                # Convert to numpy array
                if isinstance(target_pos, torch.Tensor):
                    target_pos = target_pos.cpu().numpy()
                target_pos = np.array(
                    [float(target_pos[0]), float(target_pos[1]), float(target_pos[2])]
                )

                # Get target orientation
                target_quat = config.get("quat")
                if target_quat is None:
                    # Default: pointing down (like in keyboard_teleop.py)
                    from scipy.spatial.transform import Rotation as R

                    target_R = R.from_euler("y", np.pi)
                    target_quat = target_R.as_quat(scalar_first=True)

                # Ensure target_quat is numpy array
                target_quat = np.array(target_quat)

                # Get end-effector link
                ee_link = self._get_ee_link(config["link_name"])

                # Calculate inverse kinematics for this specific end-effector
                # Copy from ik_franka.py: rot_mask=[False, False, True] for demo purpose: only care about direction of z-axis
                q, err = self.robot_entity.inverse_kinematics(
                    link=ee_link,
                    pos=target_pos,
                    quat=target_quat,
                    return_error=True,
                    rot_mask=[
                        False,
                        False,
                        True,
                    ],  # Only care about z-axis direction, copied from ik_franka.py
                )

                # Calculate error value for logging
                err_value = 0.0
                try:
                    if isinstance(err, torch.Tensor):
                        err_np = err.cpu().numpy()
                    else:
                        err_np = np.array(err)
                    if len(err_np) >= 3:
                        err_value = float(np.linalg.norm(err_np[:3]))
                except Exception:
                    err_value = 0.0

                # Control the corresponding DOFs - Use control_dofs_position for proper physics
                # Like control_franka_with_plugin.py, use PD control instead of direct set_qpos
                motors_dof_idx = config["motors_dof_idx"]
                if len(q) >= len(motors_dof_idx):
                    q_control = q[: len(motors_dof_idx)]
                    self.robot_entity.control_dofs_position(q_control, motors_dof_idx)

                # Log occasionally to avoid spam
                self._tracking_call_count += 1
                if self._tracking_call_count % 20 == 0:  # Less frequent logging
                    link_name = config["link_name"]
                    print(
                        f"[InteractiveIKHandler] ✓ Tracking {link_name} at [{target_pos[0]:.3f}, {target_pos[1]:.3f}, {target_pos[2]:.3f}], IK error: {err_value:.6f}"
                    )

                return True
            else:
                print(
                    f"[InteractiveIKHandler] Warning: Target entity {entity_idx} has no links"
                )
                return False

        except Exception as e:
            link_name = config.get("link_name", "unknown")
            print(f"[InteractiveIKHandler] Failed to track {link_name}: {e}")
            import traceback

            traceback.print_exc()
            return False

    @property
    def priority(self) -> int:
        """Interactive IK has lower priority than entity handler"""
        return 5  # Lower than EntityHandler (priority 3) and TargetTrackingHandler (priority 4)

    @property
    def command_type(self) -> str:
        return "interactive_ik"
