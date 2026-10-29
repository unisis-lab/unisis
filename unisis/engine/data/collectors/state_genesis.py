"""
State collector: Genesis implementation of IStateCollector.
"""

import json
import os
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
        entity_color_map: Optional[Dict[int, List[float]]] = None,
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
                "timestamp": float(scene.get_time().max().item()),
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
                        entity_color_map=entity_color_map,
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
        entity_color_map: Optional[Dict[int, List[float]]] = None,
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

            # Free Mesh: Unity gets geom-local verts + identity init_*. Send visual pose
            # (COM ∘ geom init) so dice match Genesis (principal-axis cancel).
            if shape_type == "mesh":
                pos_list, quat_list = self._mesh_visual_pose(entity, pos_list, quat_list)

            display_name = (
                (entity_names_map.get(entity.idx) if entity_names_map else None)
                or getattr(entity, "id", None)
                or f"Entity_{entity.idx}"
            )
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
            color = None
            if entity_color_map and entity.idx in entity_color_map:
                c = list(entity_color_map[entity.idx])
                if len(c) >= 3:
                    if len(c) < 4:
                        c = c[:3] + [1.0]
                    color = [float(c[0]), float(c[1]), float(c[2]), float(c[3])]
            if color is None:
                color = self._extract_entity_color(entity)
            if color is not None:
                entity_state["color"] = color

            # If robot, add link information
            if type_info["shape_type"].value == "robot" and hasattr(entity, "links"):
                entity_state["links"] = self._collect_link_states(entity, entity.links)

            return entity_state

        except Exception as e:
            raise EntityStateError(
                f"Failed to get entity state: {e}", entity_idx=entity.idx
            ) from e

    @staticmethod
    def _mesh_visual_pose(
        entity, pos_list: List[float], quat_list: List[float]
    ) -> tuple:
        """COM pose ∘ first-vgeom init → visual world pose for free Mesh entities."""
        try:
            links = getattr(entity, "links", None) or []
            if not links:
                return pos_list, quat_list
            vgeoms = getattr(links[0], "vgeoms", None) or []
            if not vgeoms:
                return pos_list, quat_list
            vg = vgeoms[0]
            ip = getattr(vg, "init_pos", None)
            iq = getattr(vg, "init_quat", None)
            if ip is None or iq is None:
                return pos_list, quat_list
            if isinstance(ip, torch.Tensor):
                ip = ip.cpu().numpy()
            if isinstance(iq, torch.Tensor):
                iq = iq.cpu().numpy()
            ip = np.asarray(ip, dtype=np.float64).reshape(-1)[:3]
            iq = np.asarray(iq, dtype=np.float64).reshape(-1)[:4]
            # Near-identity init — nothing to compose.
            if np.allclose(ip, 0.0, atol=1e-8) and np.allclose(
                iq, np.array([1.0, 0.0, 0.0, 0.0]), atol=1e-6
            ):
                return pos_list, quat_list

            eq = np.asarray(quat_list[:4], dtype=np.float64)
            ep = np.asarray(pos_list[:3], dtype=np.float64)
            # q_vis = q_com * q_init (Genesis wxyz)
            w1, x1, y1, z1 = eq
            w2, x2, y2, z2 = iq
            q_vis = np.array(
                [
                    w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                    w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                    w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                    w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
                ],
                dtype=np.float64,
            )
            n = np.linalg.norm(q_vis)
            if n > 1e-12:
                q_vis = q_vis / n
            # p_vis = p_com + R(q_com) * p_init
            w, x, y, z = eq
            rot = np.array(
                [
                    [
                        1 - 2 * (y * y + z * z),
                        2 * (x * y - z * w),
                        2 * (x * z + y * w),
                    ],
                    [
                        2 * (x * y + z * w),
                        1 - 2 * (x * x + z * z),
                        2 * (y * z - x * w),
                    ],
                    [
                        2 * (x * z - y * w),
                        2 * (y * z + x * w),
                        1 - 2 * (x * x + y * y),
                    ],
                ],
                dtype=np.float64,
            )
            p_vis = ep + rot @ ip
            return [float(v) for v in p_vis], [float(v) for v in q_vis]
        except Exception:
            return pos_list, quat_list

    def _extract_entity_color(self, entity) -> Optional[List[float]]:
        """
        Best-effort entity color extraction for primitive entities (box/sphere/cylinder/plane).
        Uses the first visual geom color when available.
        """
        try:
            links = getattr(entity, "links", None) or []
            for link in links:
                vgeoms = getattr(link, "vgeoms", None) or []
                for vis_geom in vgeoms:
                    c = getattr(vis_geom, "_color", None)
                    if c is None:
                        continue
                    if isinstance(c, torch.Tensor):
                        c = c.cpu().numpy()
                    if hasattr(c, "ndim") and c.ndim > 1:
                        c = c[0]
                    c_list = c.tolist() if hasattr(c, "tolist") else list(c)
                    if len(c_list) >= 3:
                        if len(c_list) < 4:
                            c_list = list(c_list[:3]) + [1.0]
                        out = [float(x) for x in c_list[:4]]
                        return out
            return None
        except Exception:
            return None

    def _genesis_usd_path(self, entity) -> Optional[str]:
        morph = getattr(entity, "_morph", None)
        if morph is None:
            return None
        try:
            import genesis as gs
        except ImportError:
            return None
        if not isinstance(morph, gs.morphs.USD):
            return None
        raw = getattr(morph, "file", None)
        if not raw:
            return None
        fp = os.fspath(raw)
        return fp if os.path.isfile(fp) else None

    def _collect_link_states(self, entity, links) -> List[Dict[str, Any]]:
        """
        For ``gs.morphs.USD`` robots, emit the same ``idx`` / ``idx_local`` convention as
        :class:`~unisis.engine.data.collectors.state_newton.NewtonStateCollector` (Newton body order,
        ``idx_local = -1`` for the first body) so Unity mesh + state stay aligned without changing Unity.
        """
        usd_path = self._genesis_usd_path(entity)
        if usd_path:
            from unisis.engine.data.collectors.mesh_newton import (
                newton_usd_link_names_for_unity,
            )

            ordered = newton_usd_link_names_for_unity(usd_path)
            if ordered:
                return self._collect_link_states_newton_protocol(links, ordered)
        return self._collect_link_states_genesis_native(links)

    def _collect_link_states_newton_protocol(
        self, links, ordered_names: List[str]
    ) -> List[Dict[str, Any]]:
        from unisis.engine.data.collectors.mesh_newton import (
            _normalize_link_name,
            _normalize_link_name_loose,
        )

        by_norm: Dict[str, Any] = {}
        by_loose: Dict[str, Any] = {}
        for link in links:
            nm = (
                link.name
                if hasattr(link, "name")
                else f"Link_{getattr(link, 'idx', 0)}"
            )
            kn = _normalize_link_name(nm)
            if kn:
                by_norm[kn] = link
            kl = _normalize_link_name_loose(nm)
            if kl:
                by_loose[kl] = link

        link_states: List[Dict[str, Any]] = []
        for local_i, name in enumerate(ordered_names):
            link = None
            k = _normalize_link_name(name)
            if k and k in by_norm:
                link = by_norm[k]
            if link is None:
                lk = _normalize_link_name_loose(name)
                if lk and lk in by_loose:
                    link = by_loose[lk]
            if link is None:
                print(
                    f"[GenesisStateCollector] USD Newton-order link missing in Genesis: {name!r}"
                )
                continue
            idx_local = -1 if local_i == 0 else local_i - 1
            try:
                pose = self._link_world_pose_tensors(link)
                link_states.append(
                    {
                        "idx": local_i,
                        "idx_local": idx_local,
                        "name": str(name),
                        "position": pose[0],
                        "rotation": pose[1],
                    }
                )
            except Exception as e:
                print(f"[GenesisStateCollector] Failed link state for {name!r}: {e}")
                continue
        return link_states

    def _link_world_pose_tensors(self, link) -> tuple:
        """Return (position [3], rotation [4] wxyz) from a Genesis link."""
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
        return link_pos_list[:3], link_quat_list[:4]

    def _collect_link_states_genesis_native(self, links) -> List[Dict[str, Any]]:
        """Collect link states using Genesis ``link.idx`` / ``link.idx_local`` (non-USD robots)."""
        link_states: List[Dict[str, Any]] = []

        for link in links:
            try:
                pose = self._link_world_pose_tensors(link)
                link_states.append(
                    {
                        "idx": link.idx,
                        "idx_local": link.idx_local,
                        "name": (
                            link.name if hasattr(link, "name") else f"Link_{link.idx}"
                        ),
                        "position": pose[0],
                        "rotation": pose[1],
                    }
                )
            except Exception as e:
                print(
                    f"[StateDataCollector] Failed to get state for link {link.idx}: {e}"
                )
                continue

        return link_states

    def serialize(self, state: Dict[str, Any]) -> str:
        from unisis.engine.sync.wire_serialize import serialize_scene_state

        return serialize_scene_state(state)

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
