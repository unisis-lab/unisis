"""
State data collector for extracting entity states from simulation.
"""

import json
from typing import Any, Dict, List, Optional


class StateDataCollector:
    """Collects state data from simulation entities."""

    def __init__(self):
        """Initialize state collector."""
        pass

    def filter_rigid_entities(self, entities: List[Any]) -> List[Any]:
        """
        Filter rigid body entities from all entities.

        Args:
            entities: List of Genesis entity objects

        Returns:
            Filtered list of rigid body entities
        """
        rigid_entities = []
        for entity in entities:
            if self._is_rigid_entity(entity):
                rigid_entities.append(entity)
        return rigid_entities

    def _is_rigid_entity(self, entity: Any) -> bool:
        """
        Check if entity is a rigid body entity.

        Args:
            entity: Genesis entity object

        Returns:
            True if entity is a rigid body, False otherwise
        """
        # Check if entity has rigid body characteristics
        entity_type = getattr(entity, "type", None)

        # MJCF/URDF entities are typically rigid bodies
        if entity_type in ["mjcf", "urdf"]:
            return True

        # Check for rigid body indicators
        has_pos = hasattr(entity, "get_pos")
        has_quat = hasattr(entity, "get_quat")

        return has_pos and has_quat

    def collect_state(
        self,
        scene: Any,
        entities_refs: Optional[List[Any]] = None,
    ) -> Dict[str, Any]:
        """
        Collect state data from scene entities.

        Args:
            scene: Genesis Scene object
            entities_refs: Optional list of entity references to collect from

        Returns:
            Dictionary containing state data
        """
        state_data = {
            "frame_index": 0,
            "timestamp": 0.0,
            "entities": [],
        }

        # Get entities to process
        entities = entities_refs if entities_refs is not None else []

        for entity in entities:
            try:
                entity_state = self._collect_entity_state(entity)
                if entity_state:
                    state_data["entities"].append(entity_state)
            except Exception as e:
                print(f"[StateCollector] Failed to collect state for entity: {e}")

        return state_data

    def _collect_entity_state(self, entity: Any) -> Optional[Dict[str, Any]]:
        """
        Collect state for a single entity.

        Args:
            entity: Genesis entity object

        Returns:
            Dictionary containing entity state or None if collection fails
        """
        try:
            # Get position
            pos = [0.0, 0.0, 0.0]
            if hasattr(entity, "get_pos"):
                pos_raw = entity.get_pos()
                if hasattr(pos_raw, "cpu"):
                    pos_raw = pos_raw.cpu()
                if hasattr(pos_raw, "numpy"):
                    pos_raw = pos_raw.numpy()
                if hasattr(pos_raw, "flatten"):
                    pos_raw = pos_raw.flatten()
                if len(pos_raw) >= 3:
                    pos = pos_raw[:3].tolist()

            # Get rotation (quaternion w, x, y, z)
            quat = [1.0, 0.0, 0.0, 0.0]
            if hasattr(entity, "get_quat"):
                quat_raw = entity.get_quat()
                if hasattr(quat_raw, "cpu"):
                    quat_raw = quat_raw.cpu()
                if hasattr(quat_raw, "numpy"):
                    quat_raw = quat_raw.numpy()
                if hasattr(quat_raw, "flatten"):
                    quat_raw = quat_raw.flatten()
                if len(quat_raw) >= 4:
                    quat = quat_raw[:4].tolist()

            # Get velocity
            vel = [0.0, 0.0, 0.0]
            if hasattr(entity, "get_vel"):
                vel_raw = entity.get_vel()
                if hasattr(vel_raw, "cpu"):
                    vel_raw = vel_raw.cpu()
                if hasattr(vel_raw, "numpy"):
                    vel_raw = vel_raw.numpy()
                if hasattr(vel_raw, "flatten"):
                    vel_raw = vel_raw.flatten()
                if len(vel_raw) >= 3:
                    vel = vel_raw[:3].tolist()

            return {
                "entity_id": getattr(entity, "idx", None),
                "entity_type": getattr(entity, "type", "unknown"),
                "position": pos,
                "rotation": quat,
                "velocity": vel,
            }

        except Exception as e:
            print(f"[StateCollector] Failed to collect entity state: {e}")
            return None

    def serialize(self, state_data: Dict[str, Any]) -> str:
        """
        Serialize state data to JSON string.

        Args:
            state_data: State data dictionary

        Returns:
            JSON formatted string
        """
        return json.dumps(state_data) + "\n"

    def deserialize(self, json_str: str) -> Dict[str, Any]:
        """
        Deserialize JSON string to state data.

        Args:
            json_str: JSON formatted string

        Returns:
            State data dictionary
        """
        return json.loads(json_str)
