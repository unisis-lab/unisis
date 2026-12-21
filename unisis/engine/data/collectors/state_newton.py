"""
State collector for Newton backend: matches Genesis JSON shape for Unity sync.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np

from unisis.engine.data.collectors.base_collectors import IStateCollector
from unisis.engine.entities.type.shape_type import ShapeType

logger = logging.getLogger(__name__)


class NewtonStateCollector(IStateCollector):
    """Collect NewtonScene + NewtonBackendBody state into the same dict layout as Genesis."""

    def get_entities_refs(self, scene: Any) -> List[Any]:
        refs = getattr(scene, "entity_refs", None)
        if refs is not None:
            return list(refs)
        return []

    def filter_rigid_entities(self, entities: Any) -> List[Any]:
        return list(entities) if entities else []

    def _shape_info(self, entity: Any) -> Dict[str, Any]:
        cfg = getattr(entity, "config", None) or {}
        et = (
            getattr(entity, "type", None) or getattr(entity, "entity_type", "") or ""
        ).lower()
        if et in ("urdf", "mjcf", "usd"):
            return {
                "shape_type": ShapeType.ROBOT,
                "shape_type_str": ShapeType.ROBOT.value,
                "shape_params": {"file": cfg.get("file", "")},
            }
        if et == "box":
            size = cfg.get("size", [1.0, 1.0, 1.0])
            return {
                "shape_type": ShapeType.BOX,
                "shape_type_str": ShapeType.BOX.value,
                "shape_params": {"size": list(size)},
            }
        if et == "sphere":
            return {
                "shape_type": ShapeType.SPHERE,
                "shape_type_str": ShapeType.SPHERE.value,
                "shape_params": {"radius": float(cfg.get("radius", 0.5))},
            }
        if et == "cylinder":
            return {
                "shape_type": ShapeType.CYLINDER,
                "shape_type_str": ShapeType.CYLINDER.value,
                "shape_params": {
                    "radius": float(cfg.get("radius", 0.5)),
                    "height": float(cfg.get("height", 1.0)),
                },
            }
        if et == "plane":
            shape_params: Dict[str, Any] = {}
            size = cfg.get("plane_size")
            if size is None:
                size = cfg.get("size")
            if isinstance(size, (list, tuple)) and len(size) >= 2:
                shape_params["size"] = [float(size[0]), float(size[1])]
            elif isinstance(size, (list, tuple)) and len(size) >= 1:
                s = float(size[0])
                shape_params["size"] = [s, s]
            elif size is not None:
                s = float(size)
                shape_params["size"] = [s, s]
            return {
                "shape_type": ShapeType.PLANE,
                "shape_type_str": ShapeType.PLANE.value,
                "shape_params": shape_params,
            }
        if et == "mesh":
            return {
                "shape_type": ShapeType.MESH,
                "shape_type_str": ShapeType.MESH.value,
                "shape_params": {"file": cfg.get("file", "")},
            }
        return {
            "shape_type": ShapeType.UNKNOWN,
            "shape_type_str": ShapeType.UNKNOWN.value,
            "shape_params": {},
        }

    def collect_state(
        self,
        scene: Any,
        entities_refs: Optional[List[Any]] = None,
        entity_tags_map: Optional[Dict[int, List[str]]] = None,
        entity_names_map: Optional[Dict[int, str]] = None,
        entity_color_map: Optional[Dict[int, List[float]]] = None,
    ) -> Dict[str, Any]:
        if entities_refs is None:
            entities_refs = self.get_entities_refs(scene)
        frame_id = int(getattr(scene, "cur_step_global", 0))
        t = float(getattr(scene, "sim_time", 0.0))
        state: Dict[str, Any] = {
            "timestamp": t,
            "frame_id": frame_id,
            "entities": [],
        }
        for entity in entities_refs:
            try:
                ent_state = self._one_entity(
                    entity,
                    entity_tags_map=entity_tags_map,
                    entity_names_map=entity_names_map,
                    entity_color_map=entity_color_map,
                )
                if ent_state:
                    state["entities"].append(ent_state)
            except Exception as e:
                idx = getattr(entity, "idx", -1)
                logger.info(f"[NewtonStateCollector] entity {idx}: {e}")
        return state

    def _one_entity(
        self,
        entity: Any,
        entity_tags_map: Optional[Dict[int, List[str]]] = None,
        entity_names_map: Optional[Dict[int, str]] = None,
        entity_color_map: Optional[Dict[int, List[float]]] = None,
    ) -> Optional[Dict[str, Any]]:
        idx = int(getattr(entity, "idx", -1))
        st = self._shape_info(entity)
        pos = entity.get_pos()
        quat = entity.get_quat()
        if isinstance(pos, np.ndarray):
            pos = pos.tolist()
        if isinstance(quat, np.ndarray):
            quat = quat.tolist()
        pos_list = [float(pos[0]), float(pos[1]), float(pos[2])]
        quat_list = [float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])]

        display_name = (
            entity_names_map.get(idx) if entity_names_map else None
        ) or f"Entity_{idx}"
        tags_list = list(entity_tags_map.get(idx, [])) if entity_tags_map else []
        if entity_names_map and idx in entity_names_map and entity_names_map[idx]:
            tags_list = [entity_names_map[idx]] + tags_list

        out: Dict[str, Any] = {
            "idx": idx,
            "uid": str(getattr(entity, "uid", "")),
            "name": display_name,
            "position": pos_list,
            "rotation": quat_list,
            "shape_type": st["shape_type_str"],
            "shape_params": st["shape_params"],
            "tags": tags_list,
        }
        if entity_color_map and idx in entity_color_map:
            c = list(entity_color_map[idx])
            if len(c) >= 3:
                if len(c) < 4:
                    c = c[:3] + [1.0]
                out["color"] = [float(c[0]), float(c[1]), float(c[2]), float(c[3])]

        if st["shape_type"] == ShapeType.ROBOT:
            out["links"] = self._link_states(entity)
        return out

    def _link_states(self, entity: Any) -> List[Dict[str, Any]]:
        names = getattr(entity, "_link_names", None) or []
        if not names:
            return []
        links_out: List[Dict[str, Any]] = []
        for local_i, name in enumerate(names):
            idx_local = -1 if local_i == 0 else local_i - 1
            pos, quat = entity.get_link_world_pose(idx_local)
            links_out.append(
                {
                    "idx": local_i,
                    "idx_local": idx_local,
                    "name": name,
                    "position": pos,
                    "rotation": quat,
                }
            )
        return links_out

    def serialize(self, state: Dict[str, Any]) -> str:
        from unisis.engine.sync.wire_serialize import serialize_scene_state

        return serialize_scene_state(state)

    def get_entity_position(self, scene: Any, entity_idx: int) -> Optional[List[float]]:
        for e in self.get_entities_refs(scene):
            if int(getattr(e, "idx", -1)) == int(entity_idx):
                p = e.get_pos()
                if isinstance(p, np.ndarray):
                    return p.tolist()[:3]
                return list(p)[:3]
        return None
