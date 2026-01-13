"""
Unity Sync Server - Business Logic Layer

Handles bidirectional communication with Unity (sending state + receiving commands), 
using transport abstraction layer for network communication.
"""

import json
import os
import threading
import time

from unisis.engine.commands.handler import (ActionHandler, EntityHandler,
                                            ForceHandler, JointHandler)
from unisis.engine.commands.router import Router
from unisis.engine.data import MeshDataCollector, StateDataCollector
from unisis.engine.entities.type import TypeRecognizer
from unisis.engine.exceptions import (ConnectionError, FileOperationError,
                                      MeshExportError, SendDataError,
                                      StateCollectionError)
from unisis.engine.transports import Transport


class UnitySyncServer:
    """
    Business logic layer for bidirectional communication with Unity (sending state + receiving commands)

    Uses transport abstraction layer (Transport) for network communication,
    independent of specific transport implementation (TCP, gRPC, etc.)
    """

    def __init__(self, transport: Transport):
        """
        Initialize server

        Args:
            transport: Transport layer instance (TCP, GRPCTransport, etc.)
        """
        self.transport = transport

        # Business logic related state
        self.mesh_sent_map = (
            {}
        )  # Track whether mesh data has been sent for each entity {entity.idx: bool}
        self.entities_for_mesh = []  # Store entity references that need mesh data sent
        self.mesh_send_lock = threading.Lock()  # Lock for mesh sending

        # Create command router and register default handlers
        self.command_router = Router()
        self.command_router.register_handler(ForceHandler())
        self.command_router.register_handler(
            JointHandler()
        )  # Joint control has high priority
        self.command_router.register_handler(ActionHandler())
        self.command_router.register_handler(EntityHandler())

        # Create entity type recognizer
        self.entity_type_recognizer = TypeRecognizer()

        # Create data collectors
        self.mesh_data_collector = MeshDataCollector(self.entity_type_recognizer)
        self.state_data_collector = StateDataCollector(self.entity_type_recognizer)

        # Set transport layer callbacks
        self.transport.set_receive_callback(self._on_receive)
        self.transport.set_connected_callback(self._on_connected)
        self.transport.set_disconnected_callback(self._on_disconnected)

    def start(self):
        """Start server (via transport layer)"""
        return self.transport.start()

    def _on_connected(self):
        """
        Transport layer connection success callback

        Note: This method runs in the transport layer thread, exceptions won't propagate, only logged
        """
        print(f"[UnitySync] Unity connected")
        self.mesh_sent_map.clear()  # Reset flags, prepare to send mesh

        # After Unity connects, immediately send mesh data for all registered entities
        if len(self.entities_for_mesh) > 0:
            print(
                f"[UnitySync] Unity connected, preparing to send mesh data for {len(self.entities_for_mesh)} entities..."
            )
            # Send in separate thread to avoid blocking
            threading.Thread(target=self._send_pending_meshes, daemon=True).start()

    def _send_pending_meshes(self):
        """
        Send pending mesh data in background thread

        Note: This method runs in background thread, exceptions won't propagate, only logged
        """
        time.sleep(0.3)  # Wait for connection to stabilize
        print(f"[UnitySync] Starting to send mesh data...")

        for entity in self.entities_for_mesh:
            if (
                entity.idx not in self.mesh_sent_map
                or not self.mesh_sent_map[entity.idx]
            ):
                print(f"[UnitySync] Sending mesh data for entity {entity.idx}...")
                try:
                    success = self.send_mesh_data(entity)
                    if success:
                        print(
                            f"[UnitySync] ✓ Mesh data for entity {entity.idx} sent successfully!"
                        )
                    else:
                        print(
                            f"[UnitySync] ✗ Failed to send mesh data for entity {entity.idx}!"
                        )
                except ConnectionError as e:
                    print(
                        f"[UnitySync] ✗ Failed to send mesh data for entity {entity.idx}: {e}"
                    )
                except MeshExportError as e:
                    print(
                        f"[UnitySync] ✗ Failed to export mesh data for entity {entity.idx}: {e}"
                    )
                except SendDataError as e:
                    print(
                        f"[UnitySync] ✗ Failed to send mesh data for entity {entity.idx}: {e}"
                    )
                except Exception as e:
                    print(
                        f"[UnitySync] ✗ Unknown error while sending mesh data for entity {entity.idx}: {e}"
                    )
                    import traceback

                    traceback.print_exc()
                time.sleep(0.2)  # Small delay between entities

        print(f"[UnitySync] All entity mesh data sending completed")

    def _on_disconnected(self):
        """Transport layer disconnection callback"""
        print(f"[UnitySync] Unity connection disconnected")

    def _on_receive(self, cmd: dict):
        """
        Transport layer receive data callback

        Args:
            cmd: Parsed JSON dictionary
        """
        # Route command using command router
        self.command_router.route(cmd)

    def register_command_handler(self, handler):
        """
        Register custom command handler (extension point)

        Args:
            handler: CommandHandler instance
        """
        self.command_router.register_handler(handler)

    def send_state(self, scene):
        """
        Add scene state to send queue (async, non-blocking main thread)

        Args:
            scene: Genesis Scene object

        Returns:
            bool: Whether successfully added to send queue (returns False when not connected, no exception thrown)
        """
        if not self.transport.is_connected():
            return False

        try:
            # Quickly collect entity references (avoid GPU->CPU sync, use lazy fetching)
            # Use StateDataCollector's filter method for unified entity type checking logic
            entities_refs = self.state_data_collector.filter_rigid_entities(
                scene.entities
            )

            # Process data collection and sending in background thread
            state_data = {"scene": scene, "entities_refs": entities_refs}
            threading.Thread(
                target=self._collect_and_send, args=(state_data,), daemon=True
            ).start()
            return True

        except Exception as e:
            # Non-critical error, log but don't interrupt flow
            print(f"[UnitySync] Failed to add to send queue: {e}")
            return False

    def _collect_and_send(self, state_data):
        """
        Collect data and send in background thread (avoid blocking main thread)

        Note: This method runs in background thread, exceptions won't propagate, only logged
        """
        try:
            # Use state data collector to collect data
            state = self.state_data_collector.collect_state(
                state_data.get("scene"), entities_refs=state_data["entities_refs"]
            )

            # Serialize and send
            json_str = self.state_data_collector.serialize(state)
            if not self.transport.send(json_str):
                raise SendDataError(
                    "Failed to send state data", data_size=len(json_str)
                )

        except StateCollectionError as e:
            # State collection failed, log
            print(f"[UnitySync] Failed to collect state data: {e}")
        except SendDataError as e:
            # Send failed, log
            print(f"[UnitySync] Failed to send state data: {e}")
        except Exception as e:
            # Other unknown errors
            print(f"[UnitySync] Unknown error while processing state data: {e}")
            import traceback

            traceback.print_exc()

    def _is_mesh_entity(self, entity):
        """Check if entity is mesh type (MJCF/URDF/Drone, etc.), not primitive geometry"""
        return self.mesh_data_collector.is_mesh_entity(entity)

    def send_mesh_data(self, entity):
        """
        Send entity mesh data to Unity

        For mesh types (MJCF/URDF/Drone): save to JSON file, send file path
        For primitive geometries (Box/Sphere/Cylinder/Plane): usually no mesh data needed

        Args:
            entity: Genesis entity object

        Returns:
            bool: Whether send was successful

        Raises:
            ConnectionError: Raised when transport layer not connected
            MeshExportError: Raised when mesh data collection or export fails
            SendDataError: Raised when data sending fails
        """
        print(f"[UnitySync] ===== Starting send_mesh_data call =====")
        print(
            f"[UnitySync] entity: {entity}, entity.idx: {entity.idx if entity else 'None'}"
        )

        with self.mesh_send_lock:
            # Check if this entity has already been sent
            if entity.idx in self.mesh_sent_map and self.mesh_sent_map[entity.idx]:
                print(
                    f"[UnitySync] ✗ Mesh data for entity {entity.idx} already sent, skipping"
                )
                return False

            if not self.transport.is_connected():
                raise ConnectionError(
                    "Transport layer not connected, cannot send mesh data"
                )

            print(
                f"[UnitySync] ✓ Checks passed, starting to collect mesh data for entity {entity.idx}..."
            )

        # Determine entity type
        is_mesh_entity = self._is_mesh_entity(entity)
        print(f"[UnitySync] Entity type check: is_mesh_entity={is_mesh_entity}")

        if is_mesh_entity:
            # Mesh type: save to file, send file path
            return self._send_mesh_data_via_file(entity)
        else:
            # Primitive geometries usually don't need mesh data
            print(f"[UnitySync] Primitive geometry doesn't need mesh data, skipping")
            return False

    def _send_mesh_data_via_file(self, entity):
        """
        Mesh type: save to JSON file, send file path

        Args:
            entity: Genesis entity object

        Returns:
            bool: Whether send was successful

        Raises:
            MeshExportError: Raised when mesh data collection fails
            FileOperationError: Raised when file operation fails
            SendDataError: Raised when data sending fails
        """
        print(f"[UnitySync] ===== Sending mesh data via file =====")

        # Use mesh data collector to collect data (may raise MeshExportError)
        mesh_data = self.mesh_data_collector.collect_mesh_data(entity)

        # Save to file (may raise FileOperationError)
        file_path, relative_path = self.mesh_data_collector.save_to_file(mesh_data)

        file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
        print(
            f"[UnitySync] ✓ Mesh data saved to file: {file_path} ({file_size_mb:.2f} MB)"
        )

        # Create file message and send
        file_msg = self.mesh_data_collector.create_file_message(
            mesh_data, file_path, relative_path
        )
        file_json = json.dumps(file_msg) + "\n"

        if not self.transport.send(file_json):
            raise SendDataError(
                "Failed to send mesh file path message", data_size=len(file_json)
            )

        self.mesh_sent_map[entity.idx] = True
        total_geoms = sum(len(link_data["geoms"]) for link_data in mesh_data["links"])
        print(
            f"[UnitySync] ✓✓✓ Mesh file path sent for entity {entity.idx}: {file_path}"
        )
        print(
            f"[UnitySync] ✓✓✓ Contains {len(mesh_data['links'])} links, {total_geoms} geoms"
        )

        return True

    def stop(self):
        """Stop server (via transport layer)"""
        self.transport.stop()
        print("[UnitySync] Server stopped")
