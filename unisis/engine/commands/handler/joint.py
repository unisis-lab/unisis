"""
Joint Control Command Handler

Handles joint control commands from Unity, applying position/velocity/force control to robot joints.
"""

from typing import Any, Dict

import numpy as np

from unisis.engine.commands.handler.handler import Handler


class JointHandler(Handler):
    """
    Joint Control Command Handler

    Handles joint control commands from Unity, applying control to robot joints.
    Command format: {
        'entity_idx': int,
        'link_idx_local': int,
        'is_parent_joint': bool,  # true=parent joint, false=child joint
        'control_type': str,  # 'position', 'velocity', 'force', 'delta'
        'target_value': float,  # Target value (angle or position)
        'delta_value': float  # Delta value (used only when control_type='delta')
    }
    """

    # Class variable: track recently controlled joints to avoid being overwritten by action_manager
    # {entity_idx: {dof_idx: (target_pos, remaining_steps)}}
    _recent_joint_controls = {}

    def can_handle(self, cmd: dict) -> bool:
        """Check if this is a joint control command or joint info request"""
        command_type = cmd.get("command_type", "")
        return command_type == "joint_control" or command_type == "get_joint_info"

    def handle(self, cmd: dict, context: Dict[str, Any]) -> bool:
        """
        Handle joint control command

        Args:
            cmd: Command dictionary, containing entity_idx, link_idx_local, control_type, etc.
            context: Context dictionary, containing scene, entity_map, callbacks
        """
        scene = context.get("scene")
        entity_map = context.get("entity_map", {})
        idx_to_unisis_entity = context.get("idx_to_unisis_entity", {})
        callbacks = context.get("callbacks")

        entity_idx = cmd.get("entity_idx", -1)
        if entity_idx not in entity_map:
            print(f"[JointHandler] Entity {entity_idx} not found in entity_map")
            return False

        entity = entity_map[entity_idx]
        unisis_entity = idx_to_unisis_entity.get(entity_idx)

        # Handle get_joint_info command (request joint information)
        command_type = cmd.get("command_type", "")
        if command_type == "get_joint_info":
            return self._handle_get_joint_info(cmd, entity, context)

        # If there's a custom callback, use it
        if callbacks and "on_joint_command" in callbacks:
            callbacks["on_joint_command"](entity, cmd)
            return True

        # Otherwise use default handling logic
        try:
            link_idx_local = cmd.get("link_idx_local", -1)
            is_parent_joint = cmd.get("is_parent_joint", True)
            control_type = cmd.get("control_type", "delta")
            target_value = cmd.get("target_value", 0.0)
            delta_value = cmd.get("delta_value", 0.0)

            # Find the corresponding joint
            # For parent joint: located at the start of current link, joint_name is usually the joint corresponding to the link
            # For child joint: located at the start of next link, joint_name is the joint corresponding to the next link
            joint_name = self._find_joint_name(entity, link_idx_local, is_parent_joint)

            if joint_name is None:
                print(
                    f"[JointHandler] Cannot find joint for link_idx_local={link_idx_local}, is_parent_joint={is_parent_joint}"
                )
                return False

            # Get the joint's DOF index
            joint = entity.get_joint(joint_name)
            if joint is None:
                print(
                    f"[JointHandler] Joint '{joint_name}' not found in entity {entity_idx}"
                )
                return False

            dof_idx = joint.dofs_idx_local[0]  # Usually each joint has 1 DOF

            # Apply different control based on control_type
            if control_type == "delta":
                # Delta control: current value + delta
                current_pos = entity.get_dofs_position([dof_idx])
                if len(current_pos.shape) > 0:
                    current_pos = current_pos[0]
                target_pos = current_pos + delta_value
                if unisis_entity is not None:
                    unisis_entity.control_joint_positions(
                        [float(target_pos)], joint_indices=[dof_idx]
                    )
                else:
                    entity.control_dofs_position(np.array([target_pos]), [dof_idx])

                # Record this control for a period of time (avoid being overwritten by action_manager)
                # Persist for 500 steps (about 5 seconds, assuming dt=0.01), ensure enough time to see the effect
                if entity_idx not in JointHandler._recent_joint_controls:
                    JointHandler._recent_joint_controls[entity_idx] = {}
                JointHandler._recent_joint_controls[entity_idx][dof_idx] = (
                    target_pos,
                    500,
                )

                print(
                    f"[JointHandler] ✓ Applied delta control to joint '{joint_name}': current={current_pos:.3f}, delta={delta_value:.3f}, target={target_pos:.3f}, will persist for 500 steps"
                )

            elif control_type == "position":
                # Position control: directly set target position
                if unisis_entity is not None:
                    unisis_entity.control_joint_positions(
                        [float(target_value)], joint_indices=[dof_idx]
                    )
                else:
                    entity.control_dofs_position(np.array([target_value]), [dof_idx])

                # Record this control for a period of time (avoid being overwritten by action_manager)
                # Persist for 500 steps (about 5 seconds, assuming dt=0.01), ensure enough time to see the effect
                if entity_idx not in JointHandler._recent_joint_controls:
                    JointHandler._recent_joint_controls[entity_idx] = {}
                JointHandler._recent_joint_controls[entity_idx][dof_idx] = (
                    target_value,
                    500,
                )

                print(
                    f"[JointHandler] ✓ Applied position control to joint '{joint_name}': target={target_value:.3f}, will persist for 500 steps"
                )

            elif control_type == "velocity":
                # Velocity control
                entity.control_dofs_velocity(np.array([target_value]), [dof_idx])
                print(
                    f"[JointHandler] ✓ Applied velocity control to joint '{joint_name}': target={target_value:.3f}"
                )

            elif control_type == "force":
                # Force control
                entity.control_dofs_force(np.array([target_value]), [dof_idx])
                print(
                    f"[JointHandler] ✓ Applied force control to joint '{joint_name}': target={target_value:.3f}"
                )

            else:
                print(f"[JointHandler] Unknown control_type: {control_type}")
                return False

            return True

        except Exception as e:
            print(f"[JointHandler] Failed to handle joint control command: {e}")
            import traceback

            traceback.print_exc()
            return False

    def _find_joint_name(
        self, entity, link_idx_local: int, is_parent_joint: bool
    ) -> str:
        """
        Find the corresponding joint name based on link_idx_local and is_parent_joint

        Args:
            entity: Robot entity
            link_idx_local: Local index of the link
            is_parent_joint: Whether it is a parent joint

        Returns:
            Joint name, returns None if not found
        """
        try:
            # For robotic arms, joints usually connect two links
            # Parent joint: located at the start of current link, connects parent link and current link
            # Child joint: located at the start of next link, connects current link and child link

            # Method 1: Infer joint index from link index
            # For Franka robotic arm, joint names are usually "joint1", "joint2", ..., "joint7", "finger_joint1", "finger_joint2"
            if is_parent_joint:
                # Parent joint: joint corresponding to current link (link1->joint1, link2->joint2, ...)
                joint_index = link_idx_local + 1
            else:
                # Child joint: joint corresponding to next link (link0->joint1, link1->joint2, ...)
                joint_index = link_idx_local + 2

            # Try common joint naming patterns
            candidate_names = [
                f"joint{joint_index}",  # Standard naming: joint1, joint2, ...
                (
                    f"finger_joint{joint_index - 7}" if joint_index >= 8 else None
                ),  # finger joints
            ]

            # Verify if joint exists
            for joint_name in candidate_names:
                if joint_name is None:
                    continue
                try:
                    joint = entity.get_joint(joint_name)
                    if joint is not None:
                        return joint_name
                except:
                    pass

            # Method 2: Find corresponding joint through links
            # In Genesis, joint connects parent link and child link
            # joint.link_idx points to the global index of child link (in solver)
            # We need to convert local index to global index through entity's link_start

            if (
                hasattr(entity, "links")
                and hasattr(entity, "joints")
                and hasattr(entity, "link_start")
            ):
                entity_link_start = entity.link_start

                for joint in entity.joints:
                    if not hasattr(joint, "name"):
                        continue

                    # Get the child link index connected by joint (global index)
                    # joint.link_idx points to the global index of child link
                    try:
                        joint_link_idx_global = joint.link_idx
                        # Convert to local index
                        joint_link_idx_local = joint_link_idx_global - entity_link_start

                        if is_parent_joint:
                            # Parent joint: the child link connected by joint should be the current link
                            if joint_link_idx_local == link_idx_local:
                                return joint.name
                        else:
                            # Child joint: the child link connected by joint should be the next link
                            if joint_link_idx_local == link_idx_local + 1:
                                return joint.name
                    except Exception as e:
                        # If unable to get link_idx, continue trying next joint
                        # Fail silently, continue trying next joint
                        continue

            # If none found, return None
            print(
                f"[JointHandler] Warning: Cannot find joint for link_idx_local={link_idx_local}, is_parent_joint={is_parent_joint}"
            )
            return None

        except Exception as e:
            print(f"[JointHandler] Error finding joint name: {e}")
            import traceback

            traceback.print_exc()
            return None

    def _handle_get_joint_info(
        self, cmd: dict, entity, context: Dict[str, Any]
    ) -> bool:
        """
        Handle get_joint_info command - return joint information (anchor position, axis, limits)

        Args:
            cmd: Command dictionary, containing entity_idx, link_idx_local, is_parent_joint
            entity: Robot entity
            context: Context dictionary, containing scene, entity_map, callbacks

        Returns:
            bool: Whether handling was successful
        """
        try:
            link_idx_local = cmd.get("link_idx_local", -1)
            is_parent_joint = cmd.get("is_parent_joint", True)

            # Find joint name
            joint_name = self._find_joint_name(entity, link_idx_local, is_parent_joint)
            if joint_name is None:
                print(
                    f"[JointHandler] Cannot find joint for get_joint_info: link_idx_local={link_idx_local}, is_parent_joint={is_parent_joint}"
                )
                return False

            # Get joint object
            joint = entity.get_joint(joint_name)
            if joint is None:
                print(
                    f"[JointHandler] Joint '{joint_name}' not found for get_joint_info"
                )
                return False

            # Get DOF index
            dof_idx = joint.dofs_idx_local[0]

            # Get joint anchor position (world coordinates)
            anchor_pos = joint.get_anchor_pos()
            if len(anchor_pos.shape) > 1:
                anchor_pos = anchor_pos[0]  # Take first environment if batch

            # Get joint rotation axis (world coordinates)
            anchor_axis = joint.get_anchor_axis()
            if len(anchor_axis.shape) > 1:
                anchor_axis = anchor_axis[0]  # Take first environment if batch

            # Get joint limits
            lower_limit, upper_limit = entity.get_dofs_limit([dof_idx])
            if len(lower_limit.shape) > 0:
                lower_limit = lower_limit[0]
            if len(upper_limit.shape) > 0:
                upper_limit = upper_limit[0]

            # Get current joint position
            current_pos = entity.get_dofs_position([dof_idx])
            if len(current_pos.shape) > 0:
                current_pos = current_pos[0]

            # Convert to numpy arrays for JSON serialization
            anchor_pos_np = (
                anchor_pos.detach().cpu().numpy()
                if hasattr(anchor_pos, "detach")
                else np.array(anchor_pos)
            )
            anchor_axis_np = (
                anchor_axis.detach().cpu().numpy()
                if hasattr(anchor_axis, "detach")
                else np.array(anchor_axis)
            )
            lower_limit_np = float(
                lower_limit.detach().cpu().numpy()
                if hasattr(lower_limit, "detach")
                else lower_limit
            )
            upper_limit_np = float(
                upper_limit.detach().cpu().numpy()
                if hasattr(upper_limit, "detach")
                else upper_limit
            )
            current_pos_np = float(
                current_pos.detach().cpu().numpy()
                if hasattr(current_pos, "detach")
                else current_pos
            )

            # Send response back to Unity
            response = {
                "command_type": "joint_info_response",
                "entity_idx": cmd.get("entity_idx", -1),
                "link_idx_local": link_idx_local,
                "is_parent_joint": is_parent_joint,
                "joint_name": joint_name,
                "anchor_position": anchor_pos_np.tolist(),  # [x, y, z] in Genesis coordinates
                "anchor_axis": anchor_axis_np.tolist(),  # [x, y, z] direction in Genesis coordinates
                "lower_limit": lower_limit_np,
                "upper_limit": upper_limit_np,
                "current_position": current_pos_np,
            }

            # Send response through transport layer
            import json

            json_str = json.dumps(response) + "\n"

            # Get server from context (added by UnitySyncPlugin)
            server = context.get("server")
            if server and hasattr(server, "transport"):
                transport = server.transport
                if transport and transport.is_connected():
                    transport.send(json_str)
                    print(
                        f"[JointHandler] ✓ Sent joint info for '{joint_name}': anchor={anchor_pos_np}, axis={anchor_axis_np}, limits=[{lower_limit_np:.3f}, {upper_limit_np:.3f}], current={current_pos_np:.3f}"
                    )
                else:
                    print(
                        f"[JointHandler] ⚠ Transport not connected, cannot send joint info"
                    )
            else:
                # Fallback: print to console
                print(
                    f"[JointHandler] ⚠ Cannot send joint info (server not in context). Joint info for '{joint_name}': anchor={anchor_pos_np}, axis={anchor_axis_np}, limits=[{lower_limit_np:.3f}, {upper_limit_np:.3f}], current={current_pos_np:.3f}"
                )

            return True

        except Exception as e:
            print(f"[JointHandler] Failed to get joint info: {e}")
            import traceback

            traceback.print_exc()
            return False

    @property
    def priority(self) -> int:
        """Joint control commands have high priority (need immediate response)"""
        return 1

    @property
    def command_type(self) -> str:
        return "joint_control"
