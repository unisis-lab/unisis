"""
Entity Operation Command Handler

Handles entity operation commands from Unity, including dragging objects, removing objects, stopping object movement, creating entities, etc.
"""

from typing import Any, Dict

import numpy as np
import torch

from unisis.engine.commands.handler.handler import Handler


class EntityHandler(Handler):
    """
    Entity Operation Command Handler

    Handles entity operation commands from Unity, including:
    - drag_entity: Drag object
    - remove_entity: Remove object
    - stop_entity: Stop object movement
    - create_entity: Create entity
    """

    def can_handle(self, cmd: dict) -> bool:
        """Check if this is an entity operation command"""
        command_type = cmd.get("command_type", "")
        return command_type in [
            "drag_entity",
            "remove_entity",
            "stop_entity",
            "create_entity",
        ]

    def handle(self, cmd: dict, context: Dict[str, Any]) -> bool:
        """
        Handle entity operation command

        Args:
            cmd: Command dictionary, containing command_type, entity_idx, etc.
            context: Context dictionary, containing scene, entity_map, callbacks
        """
        scene = context.get("scene")
        entity_map = context.get("entity_map", {})
        callbacks = context.get("callbacks")

        command_type = cmd.get("command_type", "")
        entity_idx = cmd.get("entity_idx", -1)

        # Special handling for create_entity command
        if command_type == "create_entity":
            if callbacks and "on_create_entity" in callbacks:
                callbacks["on_create_entity"](cmd)
                return True
            else:
                print(
                    f"[EntityHandler] Received create entity command but no on_create_entity callback provided"
                )
                return False

        if entity_idx not in entity_map:
            return False

        entity = entity_map[entity_idx]

        # If there's a custom callback, call it first to handle special logic (e.g., entity pool management)
        # But callback should not intercept command, only handle additional logic
        if callbacks and "on_entity_command" in callbacks:
            callbacks["on_entity_command"](entity, cmd)
            # After callback processing, continue with default logic (callback only handles additional logic, doesn't intercept)

        # Use default handling logic
        try:
            if command_type == "stop_entity":
                entity.zero_all_dofs_velocity(envs_idx=None, skip_forward=True)
                print(f"[EntityHandler] Stopped movement of entity {entity_idx}")
                return True

            elif command_type == "drag_entity":
                if len(entity.links) > 0:
                    link_idx = [entity.links[0].idx]
                    position_delta = cmd.get("position_delta", [0, 0, 0])

                    # Get current position
                    current_pos = scene.sim.rigid_solver.get_links_pos(link_idx)

                    # Convert to numpy
                    if isinstance(current_pos, torch.Tensor):
                        current_pos_np = current_pos.cpu().numpy()
                    else:
                        current_pos_np = np.array(current_pos)

                    # Extract current position
                    if current_pos_np.ndim == 3:
                        current_pos_1d = current_pos_np[0, 0]
                    elif current_pos_np.ndim == 2:
                        current_pos_1d = current_pos_np[0]
                    else:
                        current_pos_1d = current_pos_np

                    # Calculate new position
                    new_pos_list = [
                        float(current_pos_1d[0]) + position_delta[0],
                        float(current_pos_1d[1]) + position_delta[1],
                        float(current_pos_1d[2]) + position_delta[2],
                    ]

                    # Ensure Z coordinate (height) is not below minimum height
                    # For Box entities, use half of the smallest dimension as "radius"
                    # For Sphere/Cylinder, use actual radius
                    min_height = 0.01  # Minimum ground clearance
                    if hasattr(entity, "_morph"):
                        morph = entity._morph
                        if hasattr(morph, "radius"):
                            # Sphere or Cylinder
                            entity_radius = float(morph.radius)
                            min_height = entity_radius + 0.01
                        elif hasattr(morph, "size"):
                            # Box - use half of the smallest dimension
                            size = morph.size
                            if (
                                isinstance(size, (list, tuple, np.ndarray))
                                and len(size) >= 3
                            ):
                                min_dim = min(
                                    float(size[0]), float(size[1]), float(size[2])
                                )
                                min_height = min_dim / 2.0 + 0.01
                            else:
                                min_height = 0.15 + 0.01  # Default fallback

                    # IMPORTANT: Always respect the height delta from Unity
                    # Only enforce minimum height if the new position would be below it
                    # Do NOT reset height to current value if delta is small - that breaks vertical dragging!
                    if new_pos_list[2] < min_height:
                        # Only enforce minimum if result is too low (but preserve the delta direction)
                        new_pos_list[2] = min_height
                    # Otherwise, use the calculated new position (which includes the delta)

                    entity.zero_all_dofs_velocity(envs_idx=None, skip_forward=True)
                    scene.sim.rigid_solver.set_base_links_pos(
                        pos=new_pos_list, links_idx=link_idx
                    )
                    # Only print occasionally to avoid log spam (every 10th command)
                    if not hasattr(self, "_drag_call_count"):
                        self._drag_call_count = 0
                    self._drag_call_count += 1
                    if self._drag_call_count % 10 == 0:
                        print(
                            f"[EntityHandler] Dragged entity {entity_idx}, position delta: {position_delta}, new pos: {new_pos_list}"
                        )
                    return True

            elif command_type == "remove_entity":
                if len(entity.links) > 0:
                    link_idx = [entity.links[0].idx]
                    far_position = [1000.0, 1000.0, 1000.0]
                    entity.zero_all_dofs_velocity(envs_idx=None, skip_forward=True)
                    scene.sim.rigid_solver.set_base_links_pos(
                        pos=far_position, links_idx=link_idx
                    )
                    print(
                        f"[EntityHandler] Removed entity {entity_idx} (moved far away)"
                    )
                    return True
        except Exception as e:
            print(f"[EntityHandler] Failed to handle entity operation command: {e}")
            import traceback

            traceback.print_exc()
            return False

        return False

    @property
    def priority(self) -> int:
        """Entity operation commands have lower priority"""
        return 3

    @property
    def command_type(self) -> str:
        return "entity_command"
