"""
State collector: Genesis implementation of IStateCollector.
"""

import json
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from unisis.engine.data.collectors.base_collectors import IStateCollector
from unisis.engine.entities.type import TypeRecognizer
from unisis.engine.exceptions import EntityStateError, StateCollectionError


class GenesisStateCollector(IStateCollector):
    """
    Genesis implementation of IStateCollector.
    Collects scene state from Genesis scene/entities into a unified dict.
    """

    def __init__(self, type_recognizer: TypeRecognizer):
        """
        Initialize State Data Collector

        Args:
            type_recognizer: Entity type recognizer
        """
        self.type_recognizer = type_recognizer

    def filter_rigid_entities(self, entities) -> List:
        """
        Filter entities that need synchronization (RigidEntity and its subclasses)

        Args:
            entities: Entity list (usually scene.entities)

        Returns:
            list: Filtered entity list
        """
        filtered = []
        for entity in entities:
            entity_type_name = type(entity).__name__
            # Support RigidEntity and its subclasses (e.g., DroneEntity, AvatarEntity, etc.)
            if entity_type_name == "RigidEntity" or hasattr(entity, "links"):
                filtered.append(entity)
        return filtered

    def collect_state(
        self,
        scene,
        entities_refs: Optional[List] = None,
        entity_tags_map: Optional[Dict[int, List[str]]] = None,
        entity_names_map: Optional[Dict[int, str]] = None,
    ) -> Dict[str, Any]:
        """
        Collect scene state data

        Args:
            scene: Genesis Scene object
            entities_refs: Entity reference list (optional, auto-filtered from scene.entities if not provided)
            entity_tags_map: Optional mapping entity_idx -> list of tag strings (from register_entity_tags)
            entity_names_map: Optional mapping entity_idx -> display name (from register_entity_name)

        Returns:
            dict: State data dictionary

        Raises:
            StateCollectionError: Raised when collection fails
        """
        try:
            state = {
                "timestamp": float(scene.t),
                "frame_id": scene.sim.cur_step_global,
                "entities": [],
            }

            # If no entity references provided, auto-filter from scene
            if entities_refs is None:
                entities_refs = self.filter_rigid_entities(scene.entities)

            # Collect state for each entity
            for entity in entities_refs:
                try:
                    entity_state = self._collect_entity_state(
                        entity,
                        entity_tags_map=entity_tags_map,
                        entity_names_map=entity_names_map,
                    )
                    if entity_state:
                        state["entities"].append(entity_state)
                except Exception as e:
                    print(
                        f"[StateDataCollector] Failed to get state for entity {entity.idx}: {e}"
                    )
                    continue

            return state

        except Exception as e:
            raise StateCollectionError(
                f"Failed to collect state data: {e}", frame_id=scene.sim.cur_step_global
            ) from e

    def _collect_entity_state(
        self,
        entity,
        entity_tags_map: Optional[Dict[int, List[str]]] = None,
        entity_names_map: Optional[Dict[int, str]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Collect state for a single entity"""
        try:
            # Get position and rotation
            pos = entity.get_pos()
            quat = entity.get_quat()

            # Convert to numpy arrays
            if isinstance(pos, torch.Tensor):
                pos = pos.cpu().numpy()
            if isinstance(quat, torch.Tensor):
                quat = quat.cpu().numpy()

            # Handle batch dimension
            if hasattr(pos, "ndim") and pos.ndim > 1:
                pos = pos[0]
            if hasattr(quat, "ndim") and quat.ndim > 1:
                quat = quat[0]

            # Ensure list format
            pos_list = pos.tolist() if hasattr(pos, "tolist") else list(pos)
            quat_list = quat.tolist() if hasattr(quat, "tolist") else list(quat)

            # Ensure correct length
            if len(pos_list) < 3:
                pos_list = [
                    float(pos_list[i]) if i < len(pos_list) else 0.0 for i in range(3)
                ]
            if len(quat_list) < 4:
                quat_list = [
                    (
                        float(quat_list[i])
                        if i < len(quat_list)
                        else (1.0 if i == 0 else 0.0)
                    )
                    for i in range(4)
                ]

            # Use entity type recognizer to get shape information
            type_info = self.type_recognizer.recognize(entity)
            shape_type = type_info["shape_type_str"]
            shape_params = type_info["shape_params"]

            display_name = (
                entity_names_map.get(entity.idx) if entity_names_map else None
            ) or f"Entity_{entity.idx}"
            tags_list = (
                list(entity_tags_map.get(entity.idx, [])) if entity_tags_map else []
            )
            # If custom name set, send it as first tag so Unity can map name->material for same-name entities (e.g. cube1..cube5)
            if (
                entity_names_map
                and entity.idx in entity_names_map
                and entity_names_map[entity.idx]
            ):
                tags_list = [entity_names_map[entity.idx]] + tags_list
            entity_state = {
                "idx": entity.idx,
                "uid": str(entity.uid),
                "name": display_name,
                "position": pos_list[:3],
                "rotation": quat_list[:4],
                "shape_type": shape_type,
                "shape_params": shape_params,
                "tags": tags_list,
            }

            # If robot, add link information
            if type_info["shape_type"].value == "robot" and hasattr(entity, "links"):
                entity_state["links"] = self._collect_link_states(entity, entity.links)

            return entity_state

        except Exception as e:
            raise EntityStateError(
                f"Failed to get entity state: {e}", entity_idx=entity.idx
            ) from e

    def _collect_link_states(self, entity, links) -> List[Dict[str, Any]]:
        """Collect entity link states"""
        link_states = []

        for link in links:
            try:
                link_pos_world = link.get_pos()
                link_quat_world = link.get_quat()

                if isinstance(link_pos_world, torch.Tensor):
                    link_pos_world = link_pos_world.cpu().numpy()
                if isinstance(link_quat_world, torch.Tensor):
                    link_quat_world = link_quat_world.cpu().numpy()

                if hasattr(link_pos_world, "ndim") and link_pos_world.ndim > 1:
                    link_pos_world = link_pos_world[0]
                if hasattr(link_quat_world, "ndim") and link_quat_world.ndim > 1:
                    link_quat_world = link_quat_world[0]

                link_pos_list = (
                    link_pos_world.tolist()
                    if hasattr(link_pos_world, "tolist")
                    else list(link_pos_world)
                )
                link_quat_list = (
                    link_quat_world.tolist()
                    if hasattr(link_quat_world, "tolist")
                    else list(link_quat_world)
                )

                if len(link_pos_list) < 3:
                    link_pos_list = [
                        float(link_pos_list[i]) if i < len(link_pos_list) else 0.0
                        for i in range(3)
                    ]
                if len(link_quat_list) < 4:
                    link_quat_list = [
                        (
                            float(link_quat_list[i])
                            if i < len(link_quat_list)
                            else (1.0 if i == 0 else 0.0)
                        )
                        for i in range(4)
                    ]

                link_states.append(
                    {
                        "idx": link.idx,
                        "idx_local": link.idx_local,
                        "name": (
                            link.name if hasattr(link, "name") else f"Link_{link.idx}"
                        ),
                        "position": link_pos_list[:3],
                        "rotation": link_quat_list[:4],
                    }
                )
            except Exception as e:
                print(
                    f"[StateDataCollector] Failed to get state for link {link.idx}: {e}"
                )
                continue

        return link_states

    def serialize(self, state: Dict[str, Any]) -> str:
        """
        Serialize state data to JSON string

        Args:
            state: State data dictionary

        Returns:
            str: JSON string (with newline)
        """
        return json.dumps(state) + "\n"

    def get_entity_position(self, scene: Any, entity_idx: int) -> Optional[List[float]]:
        """Get world position [x,y,z] for entity by backend index (Genesis: first link or base)."""
        if not hasattr(scene, "entities"):
            return None
        for entity in scene.entities:
            if getattr(entity, "idx", None) == entity_idx:
                try:
                    pos = entity.get_pos()
                    if isinstance(pos, torch.Tensor):
                        pos = pos.cpu().numpy()
                    if hasattr(pos, "ndim") and pos.ndim > 1:
                        pos = pos[0]
                    pos_list = pos.tolist() if hasattr(pos, "tolist") else list(pos)
                    return pos_list[:3] if len(pos_list) >= 3 else None
                except Exception:
                    return None
        return None


# Backward compatibility
StateDataCollector = GenesisStateCollector
