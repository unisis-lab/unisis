"""
MuJoCo state collector: implements IStateCollector for Unity sync.
Output format is identical to Genesis so Unity sees a single consistent protocol.
"""

import json
from typing import Any, Dict, List, Optional

from unisis.engine.data.collectors.base_collectors import IStateCollector
from unisis.engine.entities.type import ShapeType


class MuJoCoStateCollector(IStateCollector):
    """
    MuJoCo implementation of IStateCollector.
    Reads from scene.model / scene.data and scene.entity_refs; produces the same
    state dict shape as Genesis (timestamp, frame_id, entities with position,
    rotation, shape_type, etc.) so Unity sync is backend-agnostic.
    """

    def get_entities_refs(self, scene: Any) -> List[Any]:
        """Return list of backend entities to sync (MuJoCo: entity_refs)."""
        return getattr(scene, "entity_refs", [])

    def filter_rigid_entities(self, entities: Any) -> List[Any]:
        """Keep entities that have MuJoCo binding (model/body_id/qpos_slice)."""
        out = []
        for e in entities:
            if getattr(e, "_model", None) is not None:
                out.append(e)
            elif getattr(e, "_body_id", -1) >= 0:
                out.append(e)
            elif getattr(e, "_qpos_slice", None) is not None:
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
        """Build state dict from MuJoCo scene.data; same structure as Genesis."""
        model = getattr(scene, "model", None)
        data = getattr(scene, "data", None)
        if data is None:
            return {
                "timestamp": 0.0,
                "frame_id": 0,
                "entities": [],
            }
        timestamp = float(getattr(data, "time", 0.0))
        frame_id = int(getattr(scene, "_step_count", 0))
        if entities_refs is None:
            entities_refs = self.filter_rigid_entities(self.get_entities_refs(scene))
        state = {
            "timestamp": timestamp,
            "frame_id": frame_id,
            "entities": [],
        }
        for entity in entities_refs:
            try:
                entity_state = self._collect_entity_state(
                    scene,
                    entity,
                    entity_tags_map=entity_tags_map,
                    entity_names_map=entity_names_map,
                    entity_color_map=entity_color_map,
                )
                if entity_state:
                    state["entities"].append(entity_state)
                else:
                    idx = getattr(entity, "idx", -1)
                    body_id = getattr(entity, "_body_id", -1)
                    qpos_slice = getattr(entity, "_qpos_slice", None)
                    print(
                        f"[MuJoCoStateCollector] Entity {idx} state is None: body_id={body_id}, qpos_slice={qpos_slice}"
                    )
            except Exception as e:
                idx = getattr(entity, "idx", -1)
                print(f"[MuJoCoStateCollector] Failed entity {idx}: {e}")
                import traceback

                traceback.print_exc()
                continue
        return state

    def _collect_entity_state(
        self,
        scene: Any,
        entity: Any,
        entity_tags_map: Optional[Dict[int, List[str]]] = None,
        entity_names_map: Optional[Dict[int, str]] = None,
        entity_color_map: Optional[Dict[int, List[float]]] = None,
    ) -> Optional[Dict[str, Any]]:
        """One entity state from mjData; same keys as Genesis for Unity."""
        data = scene.data
        model = getattr(scene, "model", None)
        body_id = getattr(entity, "_body_id", -1)
        qpos_slice = getattr(entity, "_qpos_slice", None)
        idx = getattr(entity, "idx", -1)
        uid = getattr(entity, "id", getattr(entity, "entity_id", f"entity_{idx}"))
        if body_id >= 0:
            pos = data.xpos[body_id].tolist()
            quat = data.xquat[body_id].tolist()
        elif qpos_slice is not None and model is not None:
            s, e = qpos_slice
            nq = getattr(model, "nq", 0)
            # Fixed base (nq<=9): qpos are all joint angles, base uses [0,0,0] and [1,0,0,0]
            if nq <= 9:
                pos = [0.0, 0.0, 0.0]
                quat = [1.0, 0.0, 0.0, 0.0]
            elif e > s + 7 and s + 7 <= data.qpos.size:
                pos = data.qpos[s : s + 3].tolist()
                quat = data.qpos[s + 3 : s + 7].tolist()
            else:
                pos = [0.0, 0.0, 0.0]
                quat = [1.0, 0.0, 0.0, 0.0]
        else:
            return None
        if len(pos) < 3:
            pos = (pos + [0.0, 0.0, 0.0])[:3]
        if len(quat) < 4:
            quat = (quat + [1.0, 0.0, 0.0, 0.0])[:4]
        shape_type, shape_params = self._shape_from_entity(entity)
        display_name = (entity_names_map or {}).get(idx) or getattr(
            entity, "id", getattr(entity, "entity_id", f"Entity_{idx}")
        )
        tags_list = list((entity_tags_map or {}).get(idx, []))
        if entity_names_map and idx in entity_names_map and entity_names_map[idx]:
            tags_list = [entity_names_map[idx]] + tags_list
        entity_state = {
            "idx": idx,
            "uid": str(uid),
            "name": display_name,
            "position": pos[:3],
            "rotation": quat[:4],
            "shape_type": shape_type,
            "shape_params": shape_params,
            "tags": tags_list,
        }
        if entity_color_map and idx in entity_color_map:
            c = list(entity_color_map[idx])
            if len(c) >= 3:
                if len(c) < 4:
                    c = c[:3] + [1.0]
                entity_state["color"] = [
                    float(c[0]),
                    float(c[1]),
                    float(c[2]),
                    float(c[3]),
                ]
        if self._is_robot(entity):
            entity_state["links"] = self._collect_link_states(scene, entity)
        return entity_state

    def _shape_from_entity(self, entity: Any) -> tuple:
        """Return (shape_type_str, shape_params) for Unity; no Genesis _morph. BaseEntity 用 type。"""
        etype = (
            getattr(entity, "type", None) or getattr(entity, "entity_type", None) or ""
        ).lower()
        config = getattr(entity, "config", None) or {}
        if etype in ("mjcf", "urdf", "robot"):
            return (ShapeType.ROBOT.value, {})
        if etype == "box":
            size = config.get("size", [0.04, 0.04, 0.04])
            return (ShapeType.BOX.value, {"size": list(size)[:3]})
        if etype == "plane":
            size = config.get("plane_size")
            if size is None:
                size = config.get("size")
            if isinstance(size, (list, tuple)) and len(size) >= 2:
                return (
                    ShapeType.PLANE.value,
                    {"size": [float(size[0]), float(size[1])]},
                )
            if isinstance(size, (list, tuple)) and len(size) >= 1:
                s = float(size[0])
                return (ShapeType.PLANE.value, {"size": [s, s]})
            if size is not None:
                s = float(size)
                return (ShapeType.PLANE.value, {"size": [s, s]})
            return (ShapeType.PLANE.value, {})
        if etype in ("sphere", "cylinder"):
            return (etype, {})
        return (ShapeType.UNKNOWN.value, {})

    def _is_robot(self, entity: Any) -> bool:
        return (
            getattr(entity, "type", None) or getattr(entity, "entity_type", None) or ""
        ).lower() in (
            "mjcf",
            "urdf",
            "robot",
        )

    def _collect_link_states(self, scene: Any, entity: Any) -> List[Dict[str, Any]]:
        """All body poses from mjData.xpos/xquat so Unity 与 Genesis 一致收到 link 位姿."""
        data = getattr(scene, "data", None)
        model = getattr(scene, "model", None)
        if data is None or model is None:
            return []
        body_id = getattr(entity, "_body_id", -1)
        links = []
        nbody = getattr(model, "nbody", 0)
        mujoco = None
        try:
            import mujoco
        except ImportError:
            pass
        if body_id >= 0:
            pos = data.xpos[body_id].tolist()
            quat = data.xquat[body_id].tolist()
            links.append(
                {
                    "idx": body_id,
                    "idx_local": 0,
                    "name": "base",
                    "position": (pos + [0.0, 0.0, 0.0])[:3],
                    "rotation": (quat + [1.0, 0.0, 0.0, 0.0])[:4],
                }
            )
        elif nbody > 1:
            for b in range(1, nbody):
                pos = data.xpos[b].tolist()
                quat = data.xquat[b].tolist()
                name = f"body_{b}"
                try:
                    if mujoco is not None:
                        name = (
                            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b)
                            or name
                        )
                except Exception:
                    pass
                links.append(
                    {
                        "idx": b,
                        "idx_local": b - 1,
                        "name": name,
                        "position": (pos + [0.0, 0.0, 0.0])[:3],
                        "rotation": (quat + [1.0, 0.0, 0.0, 0.0])[:4],
                    }
                )
        return links

    def serialize(self, state: Dict[str, Any]) -> str:
        from unisis.engine.sync.wire_serialize import serialize_scene_state

        return serialize_scene_state(state)

    def get_entity_position(self, scene: Any, entity_idx: int) -> Optional[List[float]]:
        data = getattr(scene, "data", None)
        if data is None:
            return None
        for entity in getattr(scene, "entity_refs", []):
            if getattr(entity, "idx", None) == entity_idx:
                body_id = getattr(entity, "_body_id", -1)
                qpos_slice = getattr(entity, "_qpos_slice", None)
                if body_id >= 0:
                    return data.xpos[body_id].tolist()
                if qpos_slice is not None:
                    s, _ = qpos_slice
                    return data.qpos[s : s + 3].tolist()
                return None
        return None
