"""
Entity Creator

Provides complete functionality for remote entity creation, including entity pool management and creation logic.
"""

import json
import random
from typing import Any, Callable, Dict, Optional

from unisis.engine.entities.creator.pool import Pool, PoolConfig


class Creator:
    """
    Entity Creator

    Provides remote entity creation functionality, including:
    - Manage pre-created entity pool
    - Handle Unity's create_entity command
    - Send entity_created message to Unity
    - Entity state management
    """

    def __init__(self, config: Optional[PoolConfig] = None):
        """
        Initialize entity creator

        Args:
            config: Entity pool configuration, uses default if not provided
        """
        self.config = config or PoolConfig()
        self.pool = Pool(self.config)
        self._transport = None  # Transport layer reference (for sending messages)
        self._scene = None  # Scene object reference (for moving entities)
        self._server = None  # Server reference (for immediately sending state)
        self._spawn_range = (
            -0.8,
            0.8,
        )  # Spawn point X/Z coordinate range (reduced range to keep objects more centered)

    def initialize(self, scene):
        """
        Initialize entity pool (called after scene.build())

        Args:
            scene: Genesis Scene object
        """
        self._scene = scene  # Save scene reference
        self.pool.create_pool(scene)

    def set_transport(self, transport):
        """
        Set transport layer (for sending messages to Unity)

        Args:
            transport: UnitySyncTransport instance
        """
        self._transport = transport

    def set_server(self, server):
        """
        Set server reference (for immediately sending state)

        Args:
            server: UnitySyncServer instance
        """
        self._server = server

    def set_spawn_range(self, min_val: float, max_val: float):
        """
        Set spawn point coordinate range

        Args:
            min_val: Minimum value (default -2.0)
            max_val: Maximum value (default 2.0)
        """
        self._spawn_range = (min_val, max_val)

    def get_create_entity_callback(self) -> Callable[[Dict[str, Any]], None]:
        """
        Get on_create_entity callback function

        This callback function can be passed to UnitySyncPlugin.process_commands() callbacks parameter
        Note: Callback function needs access to scene object, so must be called after initialize()

        Returns:
            Callable: on_create_entity callback function
        """
        return self._handle_create_entity

    def _handle_create_entity(self, cmd: Dict[str, Any]):
        """
        Handle create_entity command (internal callback function)

        Args:
            cmd: Command dictionary (received from Unity)
        """
        if self._scene is None:
            print(
                f"[Creator] Error: Scene object not initialized, please call initialize(scene) first"
            )
            return

        # Use method with scene to handle
        self.create_entity_with_scene(self._scene, cmd)

    def _calculate_spawn_position(self, entity_size: float) -> list:
        """
        Calculate spawn position

        Args:
            entity_size: Entity size (radius or half-height)

        Returns:
            list: Spawn position [x, y, z] (Genesis coordinate: X-right, Y-forward, Z-up)
        """
        # Spawn position: X and Y random within range, Z (height) set to entity size + 0.2, ensure above plane
        # Genesis coordinate system: X-right, Y-forward, Z-up
        spawn_x = random.uniform(self._spawn_range[0], self._spawn_range[1])
        spawn_y = random.uniform(
            self._spawn_range[0], self._spawn_range[1]
        )  # Forward direction (random)
        spawn_z = (
            float(entity_size) + 0.2
        )  # Height: entity size + 0.2, ensure well above plane (was 0.1, increased to 0.2)
        return [spawn_x, spawn_y, spawn_z]

    def _send_entity_created_message(
        self, entity, entity_info: Dict[str, Any], position: list
    ):
        """
        Send entity_created message to Unity

        Args:
            entity: Entity object
            entity_info: Entity information dictionary
            position: Spawn position
        """
        if not self._transport or not self._transport.is_connected():
            print(
                f"[Creator] Warning: Unity not connected, cannot send entity_created message"
            )
            return

        # Ensure all values are Python native types, can be JSON serialized
        create_msg = {
            "type": "entity_created",
            "entity_idx": int(entity.idx),
            "entity_type": str(entity_info["type"]),
            "size": float(entity_info["size"]),
            "position": [float(p) for p in position],
        }
        create_json = json.dumps(create_msg) + "\n"

        # Send via transport layer
        success = self._transport.send(create_json)
        if success:
            print(
                f"[Creator] Sent entity_created message to Unity (Unity will automatically create basic shape via send_state)"
            )
        else:
            print(f"[Creator] Warning: Failed to send entity_created message")

    def _send_limit_reached_message(self):
        """
        Send create_entity_limit_reached message to Unity
        """
        if not self._transport or not self._transport.is_connected():
            return

        limit_msg = {
            "type": "create_entity_limit_reached",
            "message": f"Reached maximum creation limit ({self.pool.get_entity_count()} entities)",
        }
        limit_json = json.dumps(limit_msg) + "\n"
        self._transport.send(limit_json)

    def create_entity_with_scene(self, scene, cmd: Dict[str, Any]) -> bool:
        """
        Create entity (requires scene object, for moving entity)

        This method can be called in callback function, or as standalone handler

        Args:
            scene: Genesis Scene object
            cmd: Command dictionary (received from Unity)

        Returns:
            bool: Whether creation was successful
        """
        print(f"[Creator] Received create entity command")

        # Find an unused creatable entity
        available_entity = self.pool.find_available_entity()

        if available_entity is None:
            print(
                f"[Creator] Warning: Cannot create entity: all creatable entities are in use (max {self.pool.get_entity_count()} entities)"
            )
            self._send_limit_reached_message()
            return False

        try:
            print(
                f"[Creator] Found available entity: idx={available_entity['entity'].idx}, type={available_entity['type']}, size={available_entity['size']}"
            )

            # Calculate spawn position
            spawn_position = self._calculate_spawn_position(available_entity["size"])
            print(f"[Creator] Calculated spawn position: {spawn_position}")

            # Move entity to spawn position
            entity = available_entity["entity"]
            if len(entity.links) > 0:
                link_idx = [entity.links[0].idx]
                print(
                    f"[Creator] Moving entity {entity.idx} link {link_idx[0]} to position {spawn_position}"
                )

                # Stop movement
                entity.zero_all_dofs_velocity(envs_idx=None, skip_forward=True)
                scene.sim.rigid_solver.set_base_links_pos(
                    pos=spawn_position, links_idx=link_idx
                )

                # Mark as in use
                available_entity["in_use"] = True

                print(
                    f"[Creator] ✓✓✓ Entity created successfully: entity_idx={entity.idx}, type={available_entity['type']}, size={available_entity['size']:.3f}, position={spawn_position}"
                )

                # Send entity information to Unity
                self._send_entity_created_message(
                    entity, available_entity, spawn_position
                )

                # Immediately send state once to ensure Unity can see entity immediately (solve timing issues)
                if self._server:
                    print(
                        f"[Creator] Immediately sending state to ensure Unity can see entity {entity.idx}"
                    )
                    self._server.send_state(scene)
                else:
                    print(
                        f"[Creator] Warning: Server reference not set, cannot immediately send state, Unity may need to wait for next state sync"
                    )

                return True
            else:
                print(f"[Creator] Error: Entity {entity.idx} has no links!")
                return False
        except Exception as e:
            print(f"[Creator] Failed to create entity: {e}")
            import traceback

            traceback.print_exc()
            return False

    def release_entity(self, entity_idx: int):
        """
        Release entity (called when entity is removed)

        Args:
            entity_idx: Entity index
        """
        self.pool.release_entity(entity_idx)

    def get_remove_entity_callback(self) -> Optional[Callable]:
        """
        Get callback function for handling remove_entity (for releasing entity)

        This callback function can be passed to UnitySyncPlugin.process_commands() callbacks parameter
        When entity is removed, automatically release entity in pool

        Note: This callback only handles special logic for remove_entity (release entity pool),
        does not intercept other commands (e.g., drag_entity), other commands continue using default handling logic

        Returns:
            Callable: on_entity_command callback function (optional)
        """

        def _handle_remove_entity(entity, cmd: Dict[str, Any]):
            """Handle remove_entity command, release entity in pool"""
            command_type = cmd.get("command_type", "")
            if command_type == "remove_entity":
                entity_idx = cmd.get("entity_idx", -1)
                if entity_idx >= 0:
                    self.release_entity(entity_idx)
            # For other commands (e.g., drag_entity), do nothing, let default logic continue

        return _handle_remove_entity

    def get_entity_map_update(self) -> Dict[int, Any]:
        """
        Get entity mapping to add to entity_map

        This method returns all pre-created entities for updating entity_map

        Returns:
            Dict: entity_idx -> entity mapping
        """
        return {info["entity"].idx: info["entity"] for info in self.pool.entities}
