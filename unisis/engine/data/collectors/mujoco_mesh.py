"""
MuJoCo mesh collector: export mesh from MjModel for Unity sync.
Output format matches Genesis (links/geoms with vertices, faces, init_pos, init_quat, color).
Exports both mesh assets and MJCF sphere/capsule/box primitives.
"""

import json
import logging
import os
import shutil
import tempfile
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional

from unisis.engine.data.collectors.base_collectors import IMeshCollector
from unisis.engine.data.collectors.mesh_cache import mesh_cache_dir
from unisis.engine.geometry import (
    auto_uv_cylindrical as _auto_uv_cylindrical,
)
from unisis.engine.geometry import (
    auto_uv_planar as _auto_uv_planar,
)
from unisis.engine.geometry import (
    box_vertices_faces_uvs as _box_vertices_faces_uvs,
)
from unisis.engine.geometry import (
    capsule_vertices_faces as _capsule_vertices_faces,
)
from unisis.engine.geometry import (
    cylinder_vertices_faces as _cylinder_vertices_faces,
)
from unisis.engine.geometry import (
    sphere_vertices_faces as _sphere_vertices_faces,
)
from unisis.utils.paths import resolve_project_root

logger = logging.getLogger(__name__)

# MuJoCo geom types (mjGeom enum)
_GEOM_SPHERE = 2
_GEOM_CAPSULE = 3
_GEOM_CYLINDER = 5
_GEOM_BOX = 6
_GEOM_MESH = 7


def _pick_material_texture_id(mat_texid_row: Any) -> int:
    """Prefer RGBA/RGB texture slots (MuJoCo mjtTextureRole), else first non-negative id."""
    try:
        import mujoco

        roles = mat_texid_row
        seq = roles.tolist() if hasattr(roles, "tolist") else list(roles)
        rgba_i = int(mujoco.mjtTextureRole.mjTEXROLE_RGBA)
        rgb_i = int(mujoco.mjtTextureRole.mjTEXROLE_RGB)
        if 0 <= rgba_i < len(seq) and int(seq[rgba_i]) >= 0:
            return int(seq[rgba_i])
        if 0 <= rgb_i < len(seq) and int(seq[rgb_i]) >= 0:
            return int(seq[rgb_i])
        for v in seq:
            if int(v) >= 0:
                return int(v)
    except (ImportError, AttributeError, TypeError, ValueError, IndexError):
        return -1


class MuJoCoMeshCollector(IMeshCollector):
    """Export MuJoCo model geometry for Unity."""

    def __init__(self, project_root: Optional[str] = None):
        self._project_root = (
            project_root if project_root is not None else resolve_project_root()
        )
        # Cache: model fingerprint tuple -> {texture_name: abs_file_path}
        self._tex_file_map_cache: Dict[tuple, Dict[str, str]] = {}
        # Cache: (model_fingerprint, tex_id) -> abs_png_path
        self._tex_png_cache: Dict[tuple, str] = {}

    @staticmethod
    def _model_cache_key(model: Any) -> tuple:
        return (
            id(model),
            int(getattr(model, "ngeom", 0) or 0),
            int(getattr(model, "ntex", 0) or 0),
            int(getattr(model, "nmat", 0) or 0),
            int(getattr(model, "nflex", 0) or 0),
        )

    @property
    def project_root(self) -> str:
        return self._project_root

    def is_mesh_entity(self, entity: Any) -> bool:
        """Robot/MJCF/flex entity has mesh to export."""
        be = getattr(entity, "_backend_entity", entity)
        et = (
            getattr(be, "type", None) or getattr(be, "entity_type", None) or ""
        ).lower()
        return et in ("mjcf", "urdf", "robot", "flex")

    def is_deformable_entity(self, entity: Any) -> bool:
        """True when the entity represents a soft/flex deformable mesh."""
        be = getattr(entity, "_backend_entity", entity)
        et = (
            getattr(be, "type", None) or getattr(be, "entity_type", None) or ""
        ).lower()
        if et == "flex":
            return True
        cfg = getattr(be, "config", None) or getattr(entity, "config", None) or {}
        return isinstance(cfg, dict) and bool(cfg.get("soft") or cfg.get("deformable"))

    def collect_flex_vertex_state(
        self, scene: Any, entity: Any
    ) -> Optional[Dict[str, Any]]:
        """Export live vertex positions for one flex entity from ``mjData.flexvert_xpos``."""
        import mujoco

        model = getattr(scene, "model", None)
        data = getattr(scene, "data", None)
        if model is None or data is None or int(getattr(model, "nflex", 0) or 0) <= 0:
            return None
        be = getattr(entity, "_backend_entity", entity)
        eid = str(
            getattr(entity, "id", None)
            or getattr(be, "id", None)
            or getattr(be, "entity_id", None)
            or ""
        )
        flex_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, eid) if eid else -1
        if flex_id < 0 and eid:
            flex_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_FLEX, eid.split("__")[-1]
            )
        if flex_id < 0:
            verts = data.flexvert_xpos.copy()
            return {
                "type": "deformable_state",
                "entity_id": eid,
                "backend": "mujoco_flex",
                "flex_id": -1,
                "vertices": verts.reshape(-1, 3).tolist(),
            }
        vert_adr = int(model.flex_vertadr[flex_id])
        vert_num = int(model.flex_vertnum[flex_id])
        verts = data.flexvert_xpos[vert_adr : vert_adr + vert_num]
        return {
            "type": "deformable_state",
            "entity_id": eid,
            "backend": "mujoco_flex",
            "flex_id": int(flex_id),
            "vertices": verts.reshape(-1, 3).tolist(),
        }

    def collect_mesh_data(
        self,
        entity: Any,
        link_color_overrides: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Build links/geoms from MjModel; same structure as Genesis for Unity."""
        # entity could be Unisis BaseEntity or backend entity (MuJoCoEntity)
        # If BaseEntity, get its _backend_entity; otherwise use entity directly
        be = entity
        if hasattr(entity, "_backend_entity") and entity._backend_entity is not None:
            be = entity._backend_entity
        scene = (
            getattr(be, "_scene", None)
            or getattr(be, "_scene_ref", None)
            or getattr(entity, "_scene", None)
            or getattr(entity, "_scene_ref", None)
        )
        model = getattr(be, "_model", None)
        # If _model is None, try to get from scene (MuJoCo entity_refs entities may not have _model)
        if model is None and scene is not None:
            model = getattr(scene, "model", None)
        if model is None:
            return {}
        try:
            import mujoco
        except ImportError:
            return {}
        # robosuite wraps mujoco model in binding_utils.MjModel; unwrap for mujoco C-API helpers
        mj_model = getattr(model, "_model", model)

        # link_color_overrides: optional dict[(entity_idx, link_name) | link_name] -> [r,g,b,a], used by Unity sync.
        link_color_overrides = link_color_overrides or {}
        tex_name_to_file = self._get_texture_file_map(mj_model)

        entity_idx = int(getattr(be, "idx", 0) or 0)
        mesh_data = {
            "type": "mesh_data",
            "entity_idx": entity_idx,
            "entity_uid": str(getattr(be, "id", getattr(be, "entity_id", "0"))),
            "entity_name": f"Entity_{entity_idx}",
            "links": [],
        }

        ngeom = getattr(model, "ngeom", 0)
        body_visual_geoms: Dict[int, List[Dict[str, Any]]] = {}
        body_fallback_geoms: Dict[int, List[Dict[str, Any]]] = {}
        owned_bodies = set(getattr(be, "_body_ids", range(1, model.nbody)))
        geom_pos = model.geom_pos
        geom_quat = model.geom_quat
        geom_rgba = getattr(model, "geom_rgba", None)
        geom_contype = getattr(model, "geom_contype", None)
        geom_conaffinity = getattr(model, "geom_conaffinity", None)
        for g in range(ngeom):
            body_id = int(model.geom_bodyid[g])
            if body_id < 1 or body_id not in owned_bodies:
                continue
            try:
                gname = (
                    mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or ""
                )
            except (AttributeError, TypeError, ValueError, mujoco.FatalError):
                gname = ""
            if "_collision" in gname.lower():
                continue
            is_colliding = (
                (geom_contype is not None and int(geom_contype[g]) > 0)
                or (geom_conaffinity is not None and int(geom_conaffinity[g]) > 0)
            )
            geom_data = self._extract_geom_mesh_entry(
                g,
                model=model,
                geom_pos=geom_pos,
                geom_quat=geom_quat,
                geom_rgba=geom_rgba,
            )
            if geom_data is None:
                continue
            self._attach_geom_texture_and_uvs(
                geom_data,
                g,
                model=model,
                mj_model=mj_model,
                tex_name_to_file=tex_name_to_file,
            )
            if is_colliding:
                body_fallback_geoms.setdefault(body_id, []).append(geom_data)
            else:
                body_visual_geoms.setdefault(body_id, []).append(geom_data)

        body_geoms: Dict[int, List[Dict[str, Any]]] = {}
        for body_id in sorted(set(body_visual_geoms) | set(body_fallback_geoms)):
            body_geoms[body_id] = (
                body_visual_geoms[body_id]
                if body_id in body_visual_geoms
                else body_fallback_geoms[body_id]
            )

        for body_id in sorted(body_geoms.keys()):
            geoms = body_geoms[body_id]
            try:
                link_name = (
                    mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, body_id)
                    or f"body_{body_id}"
                )
            except (AttributeError, TypeError, ValueError, mujoco.FatalError):
                link_name = f"body_{body_id}"
            override = None
            for override_key in ((entity_idx, link_name), link_name):
                if override_key in link_color_overrides:
                    override = link_color_overrides[override_key]
                    break
            if override is not None:
                try:
                    rgba = list(override)[:4]
                    for geom_item in geoms:
                        geom_item["color"] = rgba
                except (TypeError, ValueError):
                    pass
            mesh_data["links"].append(
                {
                    "link_idx": body_id,
                    "link_idx_local": body_id - 1,
                    "link_name": link_name,
                    "geoms": geoms,
                }
            )

        if self.is_deformable_entity(entity):
            data = getattr(be, "_data", None)
            if data is None and scene is not None:
                data = getattr(scene, "data", None)
            self._append_worldbody_visual_geoms(
                mesh_data, model, mj_model, link_color_overrides
            )
            target_eid = str(
                getattr(entity, "id", None)
                or getattr(be, "id", None)
                or getattr(be, "entity_id", None)
                or ""
            )
            self._append_flex_deformable_links(
                mesh_data, model, mj_model, data, entity_id=target_eid
            )

        return mesh_data

    def _extract_geom_mesh_entry(
        self,
        g: int,
        *,
        model: Any,
        geom_pos: Any,
        geom_quat: Any,
        geom_rgba: Any,
    ) -> Optional[Dict[str, Any]]:
        """Build vertices/faces/transform/color dict for one non-collision MuJoCo geom."""
        init_pos = (
            geom_pos[g].tolist() if hasattr(geom_pos[g], "tolist") else list(geom_pos[g])
        )
        init_quat = (
            geom_quat[g].tolist()
            if hasattr(geom_quat[g], "tolist")
            else list(geom_quat[g])
        )
        color = (
            (
                geom_rgba[g].tolist()
                if hasattr(geom_rgba[g], "tolist")
                else list(geom_rgba[g])
            )
            if geom_rgba is not None
            else [1.0, 1.0, 1.0, 1.0]
        )

        nmesh = getattr(model, "nmesh", 0)
        geom_size = getattr(model, "geom_size", None)
        gt = int(model.geom_type[g])
        vertices: List[float] = []
        faces: List[int] = []
        uvs: Optional[List[float]] = None

        if gt == _GEOM_MESH and nmesh > 0:
            mesh_id = int(model.geom_dataid[g])
            if mesh_id < 0 or mesh_id >= nmesh:
                return None
            v_start = int(model.mesh_vertadr[mesh_id])
            v_end = v_start + int(model.mesh_vertnum[mesh_id])
            f_start = int(model.mesh_faceadr[mesh_id])
            f_end = f_start + int(model.mesh_facenum[mesh_id])
            if v_end <= v_start or f_end <= f_start:
                return None
            mesh_vert = model.mesh_vert
            mesh_face = model.mesh_face
            vertices = (
                mesh_vert[v_start:v_end].flatten().tolist()
                if getattr(mesh_vert, "ndim", 1) == 2
                else mesh_vert[v_start * 3 : v_end * 3].copy().tolist()
            )
            if getattr(mesh_face, "ndim", 1) == 2:
                faces = mesh_face[f_start:f_end].flatten().tolist()
            else:
                face_slice = mesh_face[f_start * 3 : f_end * 3]
                faces = (
                    face_slice.tolist()
                    if hasattr(face_slice, "tolist")
                    else list(face_slice)
                )
            uvs = self._extract_mesh_uvs(model, mesh_id)
        elif gt in (_GEOM_SPHERE, _GEOM_BOX, _GEOM_CAPSULE, _GEOM_CYLINDER) and geom_size is not None:
            s = geom_size[g] if geom_size.ndim >= 2 else geom_size[g * 3 : (g + 1) * 3]
            r0 = float(s[0]) if hasattr(s, "__len__") else float(s)
            if gt == _GEOM_SPHERE:
                vertices, faces = _sphere_vertices_faces(r0)
            elif gt == _GEOM_BOX:
                hy = float(s[1]) if hasattr(s, "__len__") and len(s) > 1 else r0
                hz = float(s[2]) if hasattr(s, "__len__") and len(s) > 2 else r0
                vertices, faces, uvs = _box_vertices_faces_uvs(r0, hy, hz)
            elif gt == _GEOM_CAPSULE:
                halfh = float(s[1]) if hasattr(s, "__len__") and len(s) > 1 else 0.0
                vertices, faces = _capsule_vertices_faces(r0, halfh)
            else:
                halfh = float(s[1]) if hasattr(s, "__len__") and len(s) > 1 else 0.0
                vertices, faces = _cylinder_vertices_faces(r0, halfh)
        else:
            return None

        if not vertices or not faces:
            return None
        if len(faces) % 3 != 0:
            faces = faces[: (len(faces) // 3) * 3]
        geom_data: Dict[str, Any] = {
            "geom_idx": int(g),
            "vertices": vertices,
            "faces": faces,
            "init_pos": init_pos[:3],
            "init_quat": init_quat[:4],
            "color": color[:4],
        }
        if uvs is not None:
            geom_data["uvs"] = uvs
        return geom_data

    @staticmethod
    def _extract_mesh_uvs(model: Any, mesh_id: int) -> Optional[List[float]]:
        mesh_texcoord = getattr(model, "mesh_texcoord", None)
        mesh_texcoordadr = getattr(model, "mesh_texcoordadr", None)
        mesh_texcoordnum = getattr(model, "mesh_texcoordnum", None)
        if (
            mesh_texcoord is None
            or mesh_texcoordadr is None
            or mesh_texcoordnum is None
        ):
            return None
        try:
            tc_start = int(mesh_texcoordadr[mesh_id])
            tc_n = int(mesh_texcoordnum[mesh_id])
            if tc_n <= 0:
                return None
            if getattr(mesh_texcoord, "ndim", 1) == 2:
                tc = mesh_texcoord[tc_start : tc_start + tc_n]
                if getattr(tc, "shape", (0, 0))[1] < 2:
                    return None
                uvs = tc[:, :2].reshape(-1).tolist()
            else:
                uvs = mesh_texcoord[tc_start * 2 : (tc_start + tc_n) * 2].tolist()
            for ui in range(1, len(uvs), 2):
                uvs[ui] = 1.0 - float(uvs[ui])
            return uvs
        except (IndexError, TypeError, ValueError, AttributeError):
            return None

    def _attach_geom_texture_and_uvs(
        self,
        geom_data: Dict[str, Any],
        g: int,
        *,
        model: Any,
        mj_model: Any,
        tex_name_to_file: Dict[str, str],
    ) -> None:
        import mujoco

        geom_matid = getattr(model, "geom_matid", None)
        mat_texid = getattr(model, "mat_texid", None)
        try:
            if geom_matid is not None and mat_texid is not None:
                mat_id = int(geom_matid[g])
                nmat = (
                    int(mat_texid.shape[0])
                    if hasattr(mat_texid, "shape")
                    else len(mat_texid)
                )
                if 0 <= mat_id < nmat:
                    tex_id = _pick_material_texture_id(mat_texid[mat_id])
                    if tex_id >= 0:
                        tex_name = (
                            mujoco.mj_id2name(
                                mj_model, mujoco.mjtObj.mjOBJ_TEXTURE, tex_id
                            )
                            or None
                        )
                        if tex_name:
                            if tex_name in tex_name_to_file:
                                rel = self._stage_texture_for_unity(
                                    tex_name, tex_name_to_file[tex_name]
                                )
                                if rel:
                                    geom_data["texture_path"] = rel
                            if "texture_path" not in geom_data:
                                rel = self._export_texture_png_from_model(
                                    model, tex_id, tex_name
                                )
                                if rel:
                                    geom_data["texture_path"] = rel
        except (AttributeError, IndexError, TypeError, ValueError, OSError) as exc:
            logger.debug("Skipping MuJoCo geom %d texture resolution: %s", g, exc)

        if "texture_path" in geom_data and "uvs" not in geom_data:
            gt = int(model.geom_type[g])
            vertices = geom_data["vertices"]
            if gt in (_GEOM_CYLINDER, _GEOM_CAPSULE, _GEOM_SPHERE):
                uv2 = _auto_uv_cylindrical(vertices)
            else:
                uv2 = _auto_uv_planar(vertices, 0, 1)
            if uv2 is not None and len(uv2) == (len(vertices) // 3) * 2:
                geom_data["uvs"] = uv2

    def _append_worldbody_visual_geoms(
        self,
        mesh_data: Dict[str, Any],
        model: Any,
        mj_model: Any,
        link_color_overrides: Dict[str, Any],
    ) -> None:
        """Export worldbody visual geoms (body_id==0) for deformable scenes."""
        import mujoco
        import numpy as np

        ngeom = int(getattr(model, "ngeom", 0) or 0)
        if ngeom <= 0:
            return
        geoms: List[Dict[str, Any]] = []
        geom_type = model.geom_type
        geom_bodyid = model.geom_bodyid
        geom_dataid = model.geom_dataid
        geom_pos = model.geom_pos
        geom_quat = model.geom_quat
        geom_size = getattr(model, "geom_size", None)
        geom_rgba = getattr(model, "geom_rgba", None)
        geom_group = getattr(model, "geom_group", None)
        geom_contype = getattr(model, "geom_contype", None)
        nmesh = int(getattr(model, "nmesh", 0) or 0)
        for g in range(ngeom):
            if int(geom_bodyid[g]) != 0:
                continue
            if geom_group is not None and int(geom_group[g]) >= 3:
                continue
            if geom_contype is not None and int(geom_contype[g]) > 0:
                if int(geom_type[g]) != 0:
                    continue
            gt = int(geom_type[g])
            vertices: List[float] = []
            faces: List[int] = []
            if gt == _GEOM_MESH and nmesh > 0:
                mesh_id = int(geom_dataid[g])
                if mesh_id < 0:
                    continue
                mesh_vertadr = model.mesh_vertadr
                mesh_faceadr = model.mesh_faceadr
                mesh_vert = model.mesh_vert
                mesh_face = model.mesh_face
                v_start = int(mesh_vertadr[mesh_id])
                v_end = (
                    int(mesh_vertadr[mesh_id + 1])
                    if (mesh_id + 1) < len(mesh_vertadr)
                    else len(mesh_vert) // 3
                )
                f_start = int(mesh_faceadr[mesh_id])
                f_end = (
                    int(mesh_faceadr[mesh_id + 1])
                    if (mesh_id + 1) < len(mesh_faceadr)
                    else len(mesh_face) // 3
                )
                if getattr(mesh_vert, "ndim", 1) == 2:
                    vertices = mesh_vert[v_start:v_end].reshape(-1).tolist()
                else:
                    vertices = mesh_vert[v_start * 3 : v_end * 3].tolist()
                if getattr(mesh_face, "ndim", 1) == 2:
                    faces = mesh_face[f_start:f_end].reshape(-1).tolist()
                else:
                    faces = mesh_face[f_start * 3 : f_end * 3].tolist()
            elif gt == _GEOM_BOX and geom_size is not None:
                sx, sy, sz = [float(x) for x in geom_size[g][:3]]
                corners = [
                    [-sx, -sy, -sz],
                    [sx, -sy, -sz],
                    [sx, sy, -sz],
                    [-sx, sy, -sz],
                    [-sx, -sy, sz],
                    [sx, -sy, sz],
                    [sx, sy, sz],
                    [-sx, sy, sz],
                ]
                for c in corners:
                    vertices.extend(c)
                faces = [
                    0, 1, 2, 0, 2, 3,
                    4, 6, 5, 4, 7, 6,
                    0, 4, 5, 0, 5, 1,
                    1, 5, 6, 1, 6, 2,
                    2, 6, 7, 2, 7, 3,
                    3, 7, 4, 3, 4, 0,
                ]
            elif gt == 0 and geom_size is not None:
                s = float(geom_size[g][0]) if float(geom_size[g][0]) > 0 else 3.0
                vertices = [-s, -s, 0, s, -s, 0, s, s, 0, -s, s, 0]
                faces = [0, 1, 2, 0, 2, 3]
            else:
                continue
            if not vertices or not faces:
                continue
            color = [1.0, 1.0, 1.0, 1.0]
            if geom_rgba is not None:
                color = list(np.asarray(geom_rgba[g], dtype=float).reshape(-1)[:4])
            gname = (
                mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, int(g))
                or f"world_geom_{g}"
            )
            geoms.append(
                {
                    "geom_idx": int(g),
                    "vertices": vertices,
                    "faces": [int(x) for x in faces],
                    "init_pos": list(np.asarray(geom_pos[g], dtype=float).reshape(3)),
                    "init_quat": list(np.asarray(geom_quat[g], dtype=float).reshape(4)),
                    "color": color,
                    "deformable": False,
                    "name": gname,
                }
            )
        if not geoms:
            return
        mesh_data["links"].append(
            {
                "link_idx": 0,
                "link_idx_local": -1,
                "link_name": "world",
                "geoms": geoms,
            }
        )

    def _append_flex_deformable_links(
        self,
        mesh_data: Dict[str, Any],
        model: Any,
        mj_model: Any,
        data: Any,
        *,
        entity_id: str = "",
    ) -> None:
        """Add one Unity link per MuJoCo flex (rest vertices + triangle faces)."""
        import mujoco
        import numpy as np

        nflex = int(getattr(model, "nflex", 0) or 0)
        if nflex <= 0 or data is None:
            return
        matched_ids: List[int] = []
        if entity_id:
            fid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_FLEX, entity_id)
            if fid < 0:
                fid = mujoco.mj_name2id(
                    mj_model, mujoco.mjtObj.mjOBJ_FLEX, entity_id.split("__")[-1]
                )
            if fid >= 0:
                matched_ids = [int(fid)]
        flex_ids = matched_ids if matched_ids else list(range(nflex))
        base_link_idx = 10_000
        for flex_id in flex_ids:
            name = (
                mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_FLEX, flex_id)
                or f"flex_{flex_id}"
            )
            dim = int(model.flex_dim[flex_id])
            if dim < 1:
                continue
            vert_adr = int(model.flex_vertadr[flex_id])
            vert_num = int(model.flex_vertnum[flex_id])
            elem_num = int(model.flex_elemnum[flex_id])
            elem_data_adr = int(model.flex_elemdataadr[flex_id])
            xpos = np.asarray(data.flexvert_xpos[vert_adr : vert_adr + vert_num])
            vertices = xpos.reshape(-1).astype(float).tolist()
            faces: List[int] = []
            stride = dim + 1
            elems = np.asarray(model.flex_elem).reshape(-1)
            for e in range(elem_num):
                base = elem_data_adr + e * stride
                ids = [int(elems[base + k]) for k in range(stride)]
                if dim == 2 and len(ids) >= 3:
                    faces.extend(ids[:3])
                elif dim == 3 and len(ids) >= 4:
                    a, b, c, d = ids[:4]
                    faces.extend([a, b, c, a, b, d, a, c, d, b, c, d])
                elif dim == 1 and len(ids) >= 2:
                    faces.extend([ids[0], ids[1], ids[0]])
            rgba = [0.9, 0.85, 0.7, 1.0]
            try:
                flex_matid = getattr(model, "flex_matid", None)
                nflexelem = int(getattr(model, "nflexelem", 0) or 0)
                matid = -1
                if flex_matid is not None and len(flex_matid) > 0:
                    elem_adr_arr = getattr(model, "flex_elemadr", None)
                    if elem_adr_arr is not None and nflexelem > 0 and len(flex_matid) == nflexelem:
                        elem_adr = int(elem_adr_arr[flex_id])
                        if elem_num > 0 and 0 <= elem_adr < len(flex_matid):
                            matid = int(flex_matid[elem_adr])
                    elif flex_id < len(flex_matid):
                        matid = int(flex_matid[flex_id])
                if matid >= 0 and hasattr(model, "mat_rgba"):
                    rgba = list(np.asarray(model.mat_rgba[matid], dtype=float)[:4])
            except (AttributeError, IndexError, TypeError, ValueError) as exc:
                logger.debug("MuJoCo flex material lookup fallback: %s", exc)
            geom = {
                "geom_idx": int(flex_id),
                "vertices": vertices,
                "faces": faces,
                "init_pos": [0.0, 0.0, 0.0],
                "init_quat": [1.0, 0.0, 0.0, 0.0],
                "color": rgba,
                "deformable": True,
                "flex_id": int(flex_id),
                "name": name,
            }
            flex_link_local = base_link_idx + int(flex_id)
            mesh_data["links"].append(
                {
                    "link_idx": flex_link_local,
                    "link_idx_local": flex_link_local,
                    "link_name": name,
                    "deformable": True,
                    "flex_id": int(flex_id),
                    "geoms": [geom],
                }
            )

    def collect_all_flex_vertex_state(self, scene: Any) -> Optional[Dict[str, Any]]:
        """Collect all flex vertex positions for one Unity ``deformable_state`` packet."""
        import mujoco
        import numpy as np

        model = getattr(scene, "model", None)
        data = getattr(scene, "data", None)
        if model is None or data is None:
            return None
        nflex = int(getattr(model, "nflex", 0) or 0)
        if nflex <= 0:
            return None
        mj_model = getattr(model, "_model", model)
        flexes = []
        for flex_id in range(nflex):
            name = (
                mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_FLEX, flex_id)
                or f"flex_{flex_id}"
            )
            vert_adr = int(model.flex_vertadr[flex_id])
            vert_num = int(model.flex_vertnum[flex_id])
            verts = np.asarray(
                data.flexvert_xpos[vert_adr : vert_adr + vert_num], dtype=float
            )
            flexes.append(
                {
                    "flex_id": int(flex_id),
                    "name": name,
                    "vertices": verts.reshape(-1).tolist(),
                }
            )
        return {
            "type": "deformable_state",
            "entity_idx": 0,
            "backend": "mujoco_flex",
            "flexes": flexes,
        }

    def save_to_file(self, mesh_data: Dict[str, Any]) -> tuple:
        if not mesh_data or not mesh_data.get("links"):
            return ("", "")
        try:
            output_dir = mesh_cache_dir(self._project_root)
            os.makedirs(output_dir, exist_ok=True)
            entity_idx = mesh_data["entity_idx"]
            entity_uid = mesh_data["entity_uid"]
            mesh_filename = f"entity_{entity_idx}_{entity_uid}.json"
            mesh_filepath = os.path.join(output_dir, mesh_filename)
            if os.path.isfile(mesh_filepath):
                try:
                    os.remove(mesh_filepath)
                except OSError:
                    pass
            with open(mesh_filepath, "w", encoding="utf-8") as f:
                json.dump(mesh_data, f, ensure_ascii=False, indent=2)
            relative_path = os.path.relpath(mesh_filepath, self._project_root).replace(
                "\\", "/"
            )
            return mesh_filepath, relative_path
        except Exception:
            return ("", "")

    def create_file_message(
        self, mesh_data: Dict[str, Any], file_path: str, relative_path: str
    ) -> Dict[str, Any]:
        if not mesh_data or not file_path:
            return {}
        total_geoms = sum(
            len(link_data["geoms"]) for link_data in mesh_data.get("links", [])
        )
        return {
            "type": "mesh_data_file",
            "entity_idx": mesh_data["entity_idx"],
            "entity_uid": mesh_data["entity_uid"],
            "entity_name": mesh_data["entity_name"],
            "file_path": file_path,
            "file_path_relative": relative_path,
            "project_root": self._project_root,
            "total_links": len(mesh_data.get("links", [])),
            "total_geoms": total_geoms,
        }

    def _get_texture_file_map(self, model: Any) -> Dict[str, str]:
        """
        Best-effort: texture name -> absolute file path by saving last XML and parsing <texture file=...>.
        Note: MjModel does not always expose original file paths.
        """
        key = self._model_cache_key(model)
        if key in self._tex_file_map_cache:
            return self._tex_file_map_cache[key]
        out: Dict[str, str] = {}
        try:
            import mujoco

            fd, xml_path = tempfile.mkstemp(suffix=".xml", prefix="unisis_mj_lastxml_")
            os.close(fd)
            try:
                mujoco.mj_saveLastXML(xml_path, model)
                tree = ET.parse(xml_path)
                root = tree.getroot()
                for tex in root.findall(".//asset/texture"):
                    name = tex.get("name")
                    file_attr = tex.get("file")
                    if not name or not file_attr:
                        continue
                    if os.path.isabs(file_attr) and os.path.isfile(file_attr):
                        out[name] = file_attr
                        continue
                    cand = os.path.normpath(os.path.join(self._project_root, file_attr))
                    if os.path.isfile(cand):
                        out[name] = cand
                    else:
                        out[name] = file_attr
            finally:
                try:
                    os.remove(xml_path)
                except OSError:
                    pass
        except Exception:
            out = {}
        self._tex_file_map_cache[key] = out
        return out

    def _stage_texture_for_unity(self, tex_name: str, src_path: str) -> Optional[str]:
        """
        Copy texture file into outputs/render_mesh_data/textures and return relative path (for Unity LoadTextureFromPath).
        """
        if not src_path:
            return None
        abs_src = src_path
        if not os.path.isabs(abs_src):
            abs_src = os.path.normpath(os.path.join(self._project_root, abs_src))
        if not os.path.isfile(abs_src):
            return None
        tex_dir = os.path.join(mesh_cache_dir(self._project_root), "textures")
        os.makedirs(tex_dir, exist_ok=True)
        base = os.path.basename(abs_src)
        dst_name = f"{tex_name}_{base}"
        dst_path = os.path.join(tex_dir, dst_name)
        try:
            if not os.path.isfile(dst_path):
                shutil.copy2(abs_src, dst_path)
        except Exception:
            return None
        return os.path.relpath(dst_path, self._project_root).replace("\\", "/")

    def _export_texture_png_from_model(
        self, model: Any, tex_id: int, tex_name: str
    ) -> Optional[str]:
        """
        Export MuJoCo texture pixels from model.tex_data into a PNG file for Unity.
        This works even when original file paths are not available.
        """
        key = (self._model_cache_key(model), int(tex_id))
        if key in self._tex_png_cache and os.path.isfile(self._tex_png_cache[key]):
            return os.path.relpath(
                self._tex_png_cache[key], self._project_root
            ).replace("\\", "/")
        try:
            import numpy as np
            from PIL import Image

            tex_id = int(tex_id)
            h = int(model.tex_height[tex_id])
            w = int(model.tex_width[tex_id])
            c = int(model.tex_nchannel[tex_id])
            if h <= 0 or w <= 0 or c not in (1, 3, 4):
                return None
            start = int(model.tex_adr[tex_id])
            # End is either next adr or start + expected size
            if tex_id + 1 < len(model.tex_adr):
                end = int(model.tex_adr[tex_id + 1])
            else:
                end = start + h * w * c
            raw = model.tex_data[start:end]
            arr = np.array(raw, dtype=np.uint8)
            if arr.size < h * w * c:
                return None
            arr = arr[: h * w * c].reshape((h, w, c))
            if c == 1:
                img = Image.fromarray(arr[:, :, 0])
            else:
                img = Image.fromarray(arr)
            tex_dir = os.path.join(mesh_cache_dir(self._project_root), "textures")
            os.makedirs(tex_dir, exist_ok=True)
            dst_path = os.path.join(tex_dir, f"{tex_name}_{tex_id}.png")
            img.save(dst_path)
            rel_path = os.path.relpath(dst_path, self._project_root).replace("\\", "/")
            self._tex_png_cache[key] = dst_path
            return rel_path
        except Exception:
            return None
