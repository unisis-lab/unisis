"""
Joint Control Command Handler

Handles joint control commands from Unity, applying position/velocity/force control to robot joints.
"""
import logging
import sys
from typing import Any, ClassVar, Dict

import numpy as np

from unisis.engine.commands.handler.handler import Handler

logger = logging.getLogger(__name__)


def _backend_query_errors() -> tuple[type[BaseException], ...]:
    errors: list[type[BaseException]] = [
        AttributeError,
        IndexError,
        KeyError,
        RuntimeError,
        TypeError,
        ValueError,
    ]
    genesis_mod = sys.modules.get("genesis")
    genesis_exc = getattr(genesis_mod, "GenesisException", None)
    if isinstance(genesis_exc, type) and issubclass(genesis_exc, BaseException):
        errors.append(genesis_exc)
    return tuple(errors)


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

    # Class variable: track recently controlled joints to avoid being overwritten by teleop/IK
    # {entity_idx: {dof_idx: (target_pos, remaining_steps)}}
    _recent_joint_controls: ClassVar[dict[int, dict[int, tuple[float, int]]]] = {}

    @classmethod
    def reapply_pending_controls(cls, entity_map) -> None:
        """Re-assert Unity joint targets each step so teleop IK cannot wipe them."""
        if not cls._recent_joint_controls or not entity_map:
            return
        dead_entities = []
        for entity_idx, dofs in cls._recent_joint_controls.items():
            entity = entity_map.get(entity_idx)
            if entity is None:
                dead_entities.append(entity_idx)
                continue
            dead_dofs = []
            for dof_idx, (target_pos, remaining) in list(dofs.items()):
                if remaining <= 0:
                    dead_dofs.append(dof_idx)
                    continue
                try:
                    tgt = np.array([float(target_pos)], dtype=np.float64)
                    di = [int(dof_idx)]
                    # Soft PD target every step (wins over teleop IK that ran before Unisis.step).
                    entity.control_dofs_position(tgt, di)
                    # Also kinematic-write when available so Unity pose sync shows motion immediately.
                    set_pos = getattr(entity, "set_dofs_position", None)
                    if callable(set_pos):
                        set_pos(tgt, di)
                except Exception as e:
                    logger.debug(f"[JointHandler] reapply failed entity={entity_idx} dof={dof_idx}: {e}")
                dofs[dof_idx] = (target_pos, int(remaining) - 1)
            for d in dead_dofs:
                dofs.pop(d, None)
            if not dofs:
                dead_entities.append(entity_idx)
        for eidx in dead_entities:
            cls._recent_joint_controls.pop(eidx, None)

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
        entity_map = context.get("entity_map", {})
        idx_to_unisis_entity = context.get("idx_to_unisis_entity", {})
        callbacks = context.get("callbacks")

        entity_idx = cmd.get("entity_idx", -1)
        if entity_idx not in entity_map:
            logger.warning(f"[JointHandler] Entity {entity_idx} not found in entity_map")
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

            # Prefer explicit joint_name from Unity (from get_joint_info) to avoid remapping drift.
            joint_name = cmd.get("joint_name") or None
            if isinstance(joint_name, str):
                joint_name = joint_name.strip() or None
            if joint_name is None:
                joint_name = self._find_joint_name(entity, link_idx_local, is_parent_joint)

            if joint_name is None:
                logger.warning(f"[JointHandler] Cannot find joint for link_idx_local={link_idx_local}, is_parent_joint={is_parent_joint}")
                return False

            # Get the joint's DOF index
            joint = entity.get_joint(joint_name)
            if joint is None:
                logger.warning(f"[JointHandler] Joint '{joint_name}' not found in entity {entity_idx}")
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

                logger.info(f"[JointHandler] ✓ Applied delta control to joint '{joint_name}': current={current_pos:.3f}, delta={delta_value:.3f}, target={target_pos:.3f}, will persist for 500 steps")

            elif control_type == "position":
                # Position control: directly set target position
                tgt = np.array([float(target_value)], dtype=np.float64)
                di = [int(dof_idx)]
                if unisis_entity is not None:
                    unisis_entity.control_joint_positions(
                        [float(target_value)], joint_indices=di
                    )
                else:
                    entity.control_dofs_position(tgt, di)
                set_pos = getattr(entity, "set_dofs_position", None)
                if callable(set_pos):
                    try:
                        set_pos(tgt, di)
                    except _backend_query_errors() as exc:
                        logger.debug("set_dofs_position fallback ignored: %s", exc)

                # Persist so teleop IK (runs before Unisis.step) cannot wipe this next frames.
                if entity_idx not in JointHandler._recent_joint_controls:
                    JointHandler._recent_joint_controls[entity_idx] = {}
                JointHandler._recent_joint_controls[entity_idx][dof_idx] = (
                    float(target_value),
                    500,
                )

                logger.info(f"[JointHandler] ✓ Applied position control to joint '{joint_name}': target={target_value:.3f}, will persist for 500 steps")

            elif control_type == "velocity":
                # Velocity control
                entity.control_dofs_velocity(np.array([target_value]), [dof_idx])
                logger.info(f"[JointHandler] ✓ Applied velocity control to joint '{joint_name}': target={target_value:.3f}")

            elif control_type == "force":
                # Force control
                entity.control_dofs_force(np.array([target_value]), [dof_idx])
                logger.info(f"[JointHandler] ✓ Applied force control to joint '{joint_name}': target={target_value:.3f}")

            else:
                logger.warning(f"[JointHandler] Unknown control_type: {control_type}")
                return False

            return True

        except Exception as e:
            logger.error(f"[JointHandler] Failed to handle joint control command: {e}")
            import traceback

            traceback.print_exc()
            return False

    def _find_joint_name(
        self, entity, link_idx_local: int, is_parent_joint: bool
    ) -> str:
        """
        Map Unity (link_idx_local, is_parent_joint) → Genesis joint name.

        Topology (Franka-style): joint K's child link is link K (1-based joint names).
        - Parent joint of link L: joint whose child is L  → usually ``joint{L}``
        - Child joint of link L: joint whose child is L+1 → usually ``joint{L+1}``

        Older code used link+1 / link+2 and always drove a more distal joint.
        """
        try:
            # Prefer Genesis topology (authoritative).
            if (
                hasattr(entity, "links")
                and hasattr(entity, "joints")
                and hasattr(entity, "link_start")
            ):
                entity_link_start = entity.link_start
                for joint in entity.joints:
                    if not hasattr(joint, "name"):
                        continue
                    try:
                        joint_link_idx_local = int(joint.link_idx) - int(
                            entity_link_start
                        )
                    except Exception:
                        continue
                    if is_parent_joint:
                        if joint_link_idx_local == link_idx_local:
                            return joint.name
                    else:
                        if joint_link_idx_local == link_idx_local + 1:
                            return joint.name

            # Name fallback (fixed off-by-one vs old link+1 / link+2).
            if is_parent_joint:
                joint_index = int(link_idx_local)  # link1 → joint1
            else:
                joint_index = int(link_idx_local) + 1  # child of link1 → joint2

            candidate_names = [
                f"joint{joint_index}",
                f"panda_joint{joint_index}",
                f"fr3_joint{joint_index}",
            ]
            if joint_index >= 8:
                candidate_names.append(f"finger_joint{joint_index - 7}")

            for joint_name in candidate_names:
                try:
                    joint = entity.get_joint(joint_name)
                    if joint is not None:
                        return joint_name
                except _backend_query_errors() as exc:
                    logger.debug("Joint probe skipped for %s: %s", joint_name, exc)

            logger.warning(f"[JointHandler] Warning: Cannot find joint for link_idx_local={link_idx_local}, is_parent_joint={is_parent_joint}")
            return None

        except Exception as e:
            logger.warning(f"[JointHandler] Error finding joint name: {e}")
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
                logger.warning(f"[JointHandler] Cannot find joint for get_joint_info: link_idx_local={link_idx_local}, is_parent_joint={is_parent_joint}")
                return False

            # Get joint object
            joint = entity.get_joint(joint_name)
            if joint is None:
                logger.warning(f"[JointHandler] Joint '{joint_name}' not found for get_joint_info")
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
                    logger.info(f"[JointHandler] ✓ Sent joint info for '{joint_name}': anchor={anchor_pos_np}, axis={anchor_axis_np}, limits=[{lower_limit_np:.3f}, {upper_limit_np:.3f}], current={current_pos_np:.3f}")
                else:
                    logger.warning("[JointHandler] ⚠ Transport not connected, cannot send joint info")
            else:
                # Fallback: print to console
                logger.warning(f"[JointHandler] ⚠ Cannot send joint info (server not in context). Joint info for '{joint_name}': anchor={anchor_pos_np}, axis={anchor_axis_np}, limits=[{lower_limit_np:.3f}, {upper_limit_np:.3f}], current={current_pos_np:.3f}")

            return True

        except Exception as e:
            logger.warning(f"[JointHandler] Failed to get joint info: {e}")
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
