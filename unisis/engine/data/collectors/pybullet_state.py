"""
PyBullet state collector: implements IStateCollector for Unity sync.
Output format follows Genesis/MuJoCo so Unity can consume a unified protocol.
"""

import json
from typing import Any, Dict, List, Optional

from unisis.engine.data.collectors.base_collectors import IStateCollector


def _shape_from_entity(entity: Any) -> tuple[str, Dict[str, Any]]:
    etype = (
        getattr(entity, "type", None) or getattr(entity, "entity_type", None) or ""
    ).lower()
    config = getattr(entity, "config", None) or {}
    if etype in ("urdf", "mjcf", "robot"):
        return ("robot", {})
    if etype == "box":
        return ("box", {"size": list(config.get("size", [0.04, 0.04, 0.04]))[:3]})
    if etype == "plane":
        return ("plane", {})
    if etype == "sphere":
        return ("sphere", {"radius": float(config.get("radius", 0.5))})
    if etype == "cylinder":
        return (
            "cylinder",
            {
                "radius": float(config.get("radius", 0.5)),
                "height": float(config.get("height", 1.0)),
            },
        )
    return ("unknown", {})


class PyBulletStateCollector(IStateCollector):
    """Collect state from PyBullet entity wrappers/backend entities."""

    def get_entities_refs(self, scene: Any) -> List[Any]:
        return getattr(scene, "entity_refs", [])

    def filter_rigid_entities(self, entities: Any) -> List[Any]:
        out = []
        for e in entities:
            be = getattr(e, "_backend_entity", None) or e
            if getattr(be, "_body_id", None) is not None:
                out.append(e)
        return out

    def collect_state(
        self,
        scene: Any,
        entities_refs: Optional[List[Any]] = None,
        entity_tags_map: Optional[Dict[int, List[str]]] = None,
        entity_names_map: Optional[Dict[int, str]] = None,
        entity_color_map: Optional[Dict[int, List[float]]] = None,
    ) -> Dict[str, Any]:
        if entities_refs is None:
            entities_refs = self.filter_rigid_entities(self.get_entities_refs(scene))
        frame_id = int(getattr(scene, "_step_count", 0))
        dt = float(getattr(scene, "_dt", 0.0))
        state = {
            "timestamp": frame_id * dt,
            "frame_id": frame_id,
            "entities": [],
        }
        for entity in entities_refs:
            try:
                entity_state = self._collect_entity_state(
                    entity,
                    entity_tags_map=entity_tags_map,
                    entity_names_map=entity_names_map,
                    entity_color_map=entity_color_map,
                )
                if entity_state:
                    state["entities"].append(entity_state)
            except Exception as e:
                idx = getattr(entity, "idx", -1)
                print(f"[PyBulletStateCollector] Failed entity {idx}: {e}")
        return state

    def _collect_entity_state(
        self,
        entity: Any,
        entity_tags_map: Optional[Dict[int, List[str]]] = None,
        entity_names_map: Optional[Dict[int, str]] = None,
        entity_color_map: Optional[Dict[int, List[float]]] = None,
    ) -> Optional[Dict[str, Any]]:
        updater = getattr(entity, "update_from_backend", None)
        if callable(updater):
            updater()
        pos = list(getattr(entity, "position", [0.0, 0.0, 0.0]))[:3]
        quat = list(getattr(entity, "rotation", [1.0, 0.0, 0.0, 0.0]))[:4]
        idx = getattr(entity, "idx", getattr(entity, "_idx", -1))
        uid = getattr(entity, "id", getattr(entity, "entity_id", f"entity_{idx}"))
        shape_type, shape_params = _shape_from_entity(entity)
        display_name = (entity_names_map or {}).get(idx) or getattr(
            entity, "id", getattr(entity, "entity_id", f"Entity_{idx}")
        )
        tags_list = list((entity_tags_map or {}).get(idx, []))
        if entity_names_map and idx in entity_names_map and entity_names_map[idx]:
            tags_list = [entity_names_map[idx]] + tags_list
        out = {
            "idx": idx,
            "uid": str(uid),
            "name": display_name,
            "position": pos,
            "rotation": quat,
            "shape_type": shape_type,
            "shape_params": shape_params,
            "tags": tags_list,
        }
        if entity_color_map and idx in entity_color_map:
            c = list(entity_color_map[idx])
            if len(c) >= 3:
                if len(c) < 4:
                    c = c[:3] + [1.0]
                out["color"] = [float(c[0]), float(c[1]), float(c[2]), float(c[3])]
        if shape_type == "robot":
            out["links"] = self._collect_link_states(entity)
        return out

    def _collect_link_states(self, entity: Any) -> List[Dict[str, Any]]:
        links = []
        for link in entity.get_links():
            idx_local = link.get("index_local")
            unity_idx_local = 0 if idx_local == -1 else int(idx_local) + 1
            links.append(
                {
                    "idx": link.get("index_local", -1),
                    "idx_local": unity_idx_local,
                    "name": link.get("name", f"Link_{unity_idx_local}"),
                    "position": list(link.get("position", [0.0, 0.0, 0.0]))[:3],
                    "rotation": list(link.get("rotation", [1.0, 0.0, 0.0, 0.0]))[:4],
                }
            )
        return links

    def serialize(self, state: Dict[str, Any]) -> str:
        from unisis.engine.sync.wire_serialize import serialize_scene_state

        return serialize_scene_state(state)

    def get_entity_position(self, scene: Any, entity_idx: int) -> Optional[List[float]]:
        for entity in getattr(scene, "entity_refs", []):
            idx = getattr(entity, "idx", getattr(entity, "_idx", None))
            if idx == entity_idx:
                updater = getattr(entity, "update_from_backend", None)
                if callable(updater):
                    updater()
                return list(getattr(entity, "position", [0.0, 0.0, 0.0]))[:3]
        return None
