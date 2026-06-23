"""
MuJoCo mesh collector: export mesh from MjModel for Unity sync.
Output format matches Genesis (links/geoms with vertices, faces, init_pos, init_quat, color).
Franka 等 MJCF 常用 primitive（sphere/capsule/box）而非 mesh 文件，必须一并导出否则 Unity 只收到空 mesh 显示成球。
"""

import json
import math
import os
import shutil
import tempfile
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple

from unisis.engine.data.collectors.base_collectors import IMeshCollector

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
    except Exception:
        pass
    return -1


def _auto_uv_planar(
    vertices: List[float], axis_u: int = 0, axis_v: int = 1
) -> Optional[List[float]]:
    """Planar UVs from vertex bounds on (axis_u, axis_v). vertices is flat xyz list."""
    if not vertices or len(vertices) < 6:
        return None
    xs = vertices[0::3]
    ys = vertices[1::3]
    zs = vertices[2::3]
    axes = [xs, ys, zs]
    u_list = axes[axis_u]
    v_list = axes[axis_v]
    umin, umax = float(min(u_list)), float(max(u_list))
    vmin, vmax = float(min(v_list)), float(max(v_list))
    du = umax - umin
    dv = vmax - vmin
    if du < 1e-9 or dv < 1e-9:
        return None
    out: List[float] = []
    for i in range(len(vertices) // 3):
        u = (float(u_list[i]) - umin) / du
        v = (float(v_list[i]) - vmin) / dv
        out.extend([u, v])
    return out


def _auto_uv_cylindrical(vertices: List[float]) -> Optional[List[float]]:
    """Cylindrical UVs around Z; vertices is flat xyz list."""
    if not vertices or len(vertices) < 6:
        return None
    zs = vertices[2::3]
    zmin, zmax = float(min(zs)), float(max(zs))
    dz = zmax - zmin
    if dz < 1e-9:
        return None
    out: List[float] = []
    for i in range(len(vertices) // 3):
        x = float(vertices[i * 3 + 0])
        y = float(vertices[i * 3 + 1])
        z = float(vertices[i * 3 + 2])
        u = (math.atan2(y, x) / (2 * math.pi)) + 0.5
        v = (z - zmin) / dz
        out.extend([u, v])
    return out


def _box_vertices_faces_uvs(
    hx: float, hy: float, hz: float
) -> Tuple[List[float], List[int], List[float]]:
    """
    Axis-aligned box half-extents (hx,hy,hz) -> 24 vertices (4 per face), 12 triangles,
    per-face UV islands in [0,1]^2 (same winding as legacy 8-vert MuJoCo box export).

    MuJoCo native box texturing does not give mesh_texcoord; the old planar UV projected
    all six faces onto one square (wrong table tops). Duplicated corners fix that.
    """
    verts_out: List[float] = []
    faces_out: List[int] = []
    uvs_out: List[float] = []

    def _append_face_quad(
        p0: Tuple[float, float, float],
        p1: Tuple[float, float, float],
        p2: Tuple[float, float, float],
        p3: Tuple[float, float, float],
    ) -> None:
        base = len(verts_out) // 3
        for p in (p0, p1, p2, p3):
            verts_out.extend(p)
        # Match mesh_texcoord branch: flip V for Unity/OpenGL sampling alignment.
        corners_uv = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        for u, v in corners_uv:
            uvs_out.extend([float(u), 1.0 - float(v)])
        faces_out.extend([base, base + 1, base + 2, base, base + 2, base + 3])

    # -Z then +Z (same tri split as legacy f list)
    _append_face_quad(
        (-hx, -hy, -hz),
        (hx, -hy, -hz),
        (hx, hy, -hz),
        (-hx, hy, -hz),
    )
    _append_face_quad(
        (-hx, -hy, hz),
        (hx, -hy, hz),
        (hx, hy, hz),
        (-hx, hy, hz),
    )
    # -Y wall: legacy 0,4,5 / 0,5,1
    _append_face_quad(
        (-hx, -hy, -hz),
        (-hx, -hy, hz),
        (hx, -hy, hz),
        (hx, -hy, -hz),
    )
    # +Y wall: legacy 3,2,6 / 3,6,7  -> CCW from +Y: 3,2,6,7
    _append_face_quad(
        (-hx, hy, -hz),
        (hx, hy, -hz),
        (hx, hy, hz),
        (-hx, hy, hz),
    )
    # -X wall: legacy 0,3,7 / 0,7,4
    _append_face_quad(
        (-hx, -hy, -hz),
        (-hx, hy, -hz),
        (-hx, hy, hz),
        (-hx, -hy, hz),
    )
    # +X wall: legacy 1,5,6 / 1,6,2
    _append_face_quad(
        (hx, -hy, -hz),
        (hx, -hy, hz),
        (hx, hy, hz),
        (hx, hy, -hz),
    )
    return verts_out, faces_out, uvs_out


def _box_vertices_faces(
    hx: float, hy: float, hz: float
) -> Tuple[List[float], List[int]]:
    """8 shared vertices (legacy export for pybullet/newton; no UV)."""
    v = [
        -hx,
        -hy,
        -hz,
        hx,
        -hy,
        -hz,
        hx,
        hy,
        -hz,
        -hx,
        hy,
        -hz,
        -hx,
        -hy,
        hz,
        hx,
        -hy,
        hz,
        hx,
        hy,
        hz,
        -hx,
        hy,
        hz,
    ]
    f = [
        0,
        1,
        2,
        0,
        2,
        3,
        4,
        6,
        5,
        4,
        7,
        6,
        0,
        4,
        5,
        0,
        5,
        1,
        3,
        2,
        6,
        3,
        6,
        7,
        0,
        3,
        7,
        0,
        7,
        4,
        1,
        5,
        6,
        1,
        6,
        2,
    ]
    return v, f


def _sphere_vertices_faces(r: float, n_div: int = 2) -> Tuple[List[float], List[int]]:
    """Radius r, coarse sphere (octahedron subdivided n_div times) -> vertices, faces."""
    # Octahedron 6 verts, then subdivide
    v_list = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]
    f_list = [
        (4, 0, 2),
        (4, 2, 1),
        (4, 1, 3),
        (4, 3, 0),
        (5, 2, 0),
        (5, 1, 2),
        (5, 3, 1),
        (5, 0, 3),
    ]
    for _ in range(max(0, n_div - 1)):
        new_v = list(v_list)
        new_f = []
        for a, b, c in f_list:
            mid = [(v_list[a][i] + v_list[b][i] + v_list[c][i]) / 3.0 for i in range(3)]
            norm = math.sqrt(sum(x * x for x in mid))
            if norm > 1e-9:
                mid = [x / norm for x in mid]
            idx = len(new_v)
            new_v.append(mid)
            new_f.extend([(a, b, idx), (b, c, idx), (c, a, idx)])
        v_list, f_list = new_v, new_f
    vertices = []
    for p in v_list:
        vertices.extend([p[0] * r, p[1] * r, p[2] * r])
    faces = []
    for tri in f_list:
        faces.extend(tri)
    return vertices, faces


def _cylinder_vertices_faces(
    r: float, halfh: float, n_seg: int = 12
) -> Tuple[List[float], List[int]]:
    """Cylinder along Z: radius r, half-height halfh -> vertices, faces."""
    vertices = [0, 0, -halfh, 0, 0, halfh]
    for i in range(n_seg):
        t = 2 * math.pi * i / n_seg
        x, y = r * math.cos(t), r * math.sin(t)
        vertices.extend([x, y, -halfh, x, y, halfh])
    faces = []
    for i in range(n_seg):
        j = (i + 1) % n_seg
        a, b = 2 + i * 2, 2 + j * 2
        faces.extend([0, a, b])
        faces.extend([1, b + 1, a + 1])
        faces.extend([a, a + 1, b])
        faces.extend([b, a + 1, b + 1])
    return vertices, faces


def _capsule_vertices_faces(
    r: float, halfh: float, n_seg: int = 8
) -> Tuple[List[float], List[int]]:
    """Capsule = cylinder + two half-spheres. Same as cylinder with hemispheric caps."""
    return _cylinder_vertices_faces(r, halfh, n_seg)


class MuJoCoMeshCollector(IMeshCollector):
    """Export mesh from MuJoCo model so Unity shows robot mesh instead of placeholder."""

    def __init__(self, project_root: Optional[str] = None):
        self._project_root = project_root or os.getcwd()
        # Cache: id(MjModel) -> {texture_name: abs_file_path}
        self._tex_file_map_cache: Dict[int, Dict[str, str]] = {}
        # Cache: (id(model), tex_id) -> abs_png_path
        self._tex_png_cache: Dict[tuple, str] = {}

    @property
    def project_root(self) -> str:
        return self._project_root

    def is_mesh_entity(self, entity: Any) -> bool:
        """Robot/MJCF entity has mesh to export. 对于 mjcf/urdf 类型，必须发送 mesh，不检查 _model。"""
        be = getattr(entity, "_backend_entity", entity)
        et = (
            getattr(be, "type", None) or getattr(be, "entity_type", None) or ""
        ).lower()
        return et in ("mjcf", "urdf", "robot")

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
        model = getattr(be, "_model", None)
        # If _model is None, try to get from scene (MuJoCo entity_refs entities may not have _model)
        if model is None:
            scene = getattr(be, "_scene", None)
            if scene is None:
                scene = getattr(entity, "_scene", None)
            if scene is not None:
                model = getattr(scene, "model", None)
        if model is None:
            return {}
        try:
            import mujoco
        except ImportError:
            return {}
        # robosuite wraps mujoco model in binding_utils.MjModel; unwrap for mujoco C-API helpers
        mj_model = getattr(model, "_model", model)

        # link_color_overrides: optional dict[link_name] -> [r,g,b,a], used by Unity sync.
        link_color_overrides = link_color_overrides or {}
        tex_name_to_file = self._get_texture_file_map(mj_model)

        mesh_data = {
            "type": "mesh_data",
            "entity_idx": getattr(be, "idx", 0),
            "entity_uid": str(getattr(be, "id", getattr(be, "entity_id", "0"))),
            "entity_name": f"Entity_{getattr(be, 'idx', 0)}",
            "links": [],
        }

        ngeom = getattr(model, "ngeom", 0)
        nmesh = getattr(model, "nmesh", 0)
        # Continue processing even if ngeom == 0, model may have just been built and geom not ready yet
        # if ngeom == 0:
        #     return mesh_data

        geom_type = model.geom_type
        geom_bodyid = model.geom_bodyid
        geom_dataid = model.geom_dataid
        geom_matid = getattr(model, "geom_matid", None)
        geom_pos = model.geom_pos
        geom_quat = model.geom_quat
        geom_size = getattr(model, "geom_size", None)
        geom_rgba = getattr(model, "geom_rgba", None)
        geom_contype = getattr(model, "geom_contype", None)
        geom_conaffinity = getattr(model, "geom_conaffinity", None)
        mat_texid = getattr(model, "mat_texid", None)
        mesh_vertadr = model.mesh_vertadr if nmesh > 0 else None
        mesh_faceadr = model.mesh_faceadr if nmesh > 0 else None
        mesh_vert = model.mesh_vert if nmesh > 0 else None
        mesh_face = model.mesh_face if nmesh > 0 else None
        mesh_texcoord = getattr(model, "mesh_texcoord", None) if nmesh > 0 else None
        mesh_texcoordadr = (
            getattr(model, "mesh_texcoordadr", None) if nmesh > 0 else None
        )
        mesh_texcoordnum = (
            getattr(model, "mesh_texcoordnum", None) if nmesh > 0 else None
        )

        body_geoms: Dict[int, List[Dict[str, Any]]] = {}
        for g in range(ngeom):
            body_id = int(geom_bodyid[g])
            # MuJoCo: body_id=0 is worldbody, body_id>=1 are actual bodies
            if body_id < 1:
                continue
            # Skip collision geoms (green debug cylinders etc.). LIBERO/robosuite hides these in the viewer.
            try:
                gname = (
                    mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or ""
                )
            except Exception:
                gname = ""
            if "_collision" in gname.lower():
                continue
            if geom_contype is not None and int(geom_contype[g]) > 0:
                continue
            if geom_conaffinity is not None and int(geom_conaffinity[g]) > 0:
                continue
            init_pos = (
                geom_pos[g].tolist()
                if hasattr(geom_pos[g], "tolist")
                else list(geom_pos[g])
            )
            init_quat = (
                geom_quat[g].tolist()
                if hasattr(geom_quat[g], "tolist")
                else list(geom_quat[g])
            )
            if geom_rgba is not None:
                color = (
                    geom_rgba[g].tolist()
                    if hasattr(geom_rgba[g], "tolist")
                    else list(geom_rgba[g])
                )
            else:
                color = [1.0, 1.0, 1.0, 1.0]

            gt = int(geom_type[g])
            vertices, faces = [], []
            uvs: Optional[List[float]] = None

            if gt == _GEOM_MESH and nmesh > 0:
                mesh_id = int(geom_dataid[g])
                if mesh_id < 0 or mesh_id >= nmesh:
                    continue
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
                if v_end <= v_start or f_end <= f_start:
                    continue
                if getattr(mesh_vert, "ndim", 1) == 2:
                    vert_slice = mesh_vert[v_start:v_end]
                    vertices = vert_slice.flatten().tolist()
                else:
                    vertices = mesh_vert[v_start * 3 : v_end * 3].copy().tolist()
                # Faces: MuJoCo stores int triplets. In mujoco python, mesh_face is usually (nface, 3).
                if getattr(mesh_face, "ndim", 1) == 2:
                    face_slice = mesh_face[f_start:f_end]
                    faces = face_slice.flatten().tolist()
                else:
                    face_slice = mesh_face[f_start * 3 : f_end * 3]
                    faces = (
                        face_slice.tolist()
                        if hasattr(face_slice, "tolist")
                        else list(face_slice)
                    )
                # UVs (best-effort): only for mesh geoms
                try:
                    if (
                        mesh_texcoord is not None
                        and mesh_texcoordadr is not None
                        and mesh_texcoordnum is not None
                    ):
                        tc_start = int(mesh_texcoordadr[mesh_id])
                        tc_n = int(mesh_texcoordnum[mesh_id])
                        if tc_n > 0:
                            uvs = None
                            if getattr(mesh_texcoord, "ndim", 1) == 2:
                                tc = mesh_texcoord[tc_start : tc_start + tc_n]
                                if getattr(tc, "shape", (0, 0))[1] >= 2:
                                    uvs = tc[:, :2].reshape(-1).tolist()
                            else:
                                uvs = mesh_texcoord[
                                    tc_start * 2 : (tc_start + tc_n) * 2
                                ].tolist()
                            # OpenGL/MuJoCo V convention vs Unity: flip V for correct albedo sampling.
                            if uvs:
                                for ui in range(1, len(uvs), 2):
                                    uvs[ui] = 1.0 - float(uvs[ui])
                except Exception:
                    uvs = None
            elif gt == _GEOM_SPHERE and geom_size is not None:
                s = (
                    geom_size[g]
                    if geom_size.ndim >= 2
                    else geom_size[g * 3 : (g + 1) * 3]
                )
                r = float(s[0]) if hasattr(s, "__len__") else float(s)
                vertices, faces = _sphere_vertices_faces(r)
            elif gt == _GEOM_BOX and geom_size is not None:
                s = (
                    geom_size[g]
                    if geom_size.ndim >= 2
                    else geom_size[g * 3 : (g + 1) * 3]
                )
                hx = float(s[0]) if hasattr(s, "__len__") else float(s)
                hy = float(s[1]) if hasattr(s, "__len__") and len(s) > 1 else hx
                hz = float(s[2]) if hasattr(s, "__len__") and len(s) > 2 else hx
                vertices, faces, uvs = _box_vertices_faces_uvs(hx, hy, hz)
            elif gt == _GEOM_CAPSULE and geom_size is not None:
                s = (
                    geom_size[g]
                    if geom_size.ndim >= 2
                    else geom_size[g * 3 : (g + 1) * 3]
                )
                r = float(s[0]) if hasattr(s, "__len__") else float(s)
                halfh = float(s[1]) if hasattr(s, "__len__") and len(s) > 1 else 0.0
                vertices, faces = _capsule_vertices_faces(r, halfh)
            elif gt == _GEOM_CYLINDER and geom_size is not None:
                s = (
                    geom_size[g]
                    if geom_size.ndim >= 2
                    else geom_size[g * 3 : (g + 1) * 3]
                )
                r = float(s[0]) if hasattr(s, "__len__") else float(s)
                halfh = float(s[1]) if hasattr(s, "__len__") and len(s) > 1 else 0.0
                vertices, faces = _cylinder_vertices_faces(r, halfh)
            else:
                continue

            if not vertices or not faces:
                continue
            # Unity requires triangle index buffer length to be multiple of 3
            if len(faces) % 3 != 0:
                # Drop trailing indices (best-effort safety)
                faces = faces[: (len(faces) // 3) * 3]
            geom_data = {
                "geom_idx": int(g),
                "vertices": vertices,
                "faces": faces,
                "init_pos": init_pos[:3],
                "init_quat": init_quat[:4],
                "color": color[:4],
            }
            if uvs is not None:
                geom_data["uvs"] = uvs

            # texture_path (best-effort): geom_matid -> mat_texid -> tex name -> file (from saved XML)
            try:
                if geom_matid is not None and mat_texid is not None:
                    mat_id = int(geom_matid[g])
                    nmat = (
                        int(mat_texid.shape[0])
                        if hasattr(mat_texid, "shape")
                        else len(mat_texid)
                    )
                    if 0 <= mat_id < nmat:
                        tex_roles = mat_texid[mat_id]
                        tex_id = _pick_material_texture_id(tex_roles)
                        if tex_id >= 0:
                            tex_name = None
                            try:
                                tex_name = (
                                    mujoco.mj_id2name(
                                        mj_model, mujoco.mjtObj.mjOBJ_TEXTURE, tex_id
                                    )
                                    or None
                                )
                            except Exception:
                                tex_name = None
                            if tex_name:
                                # 1) Prefer original image file path if resolvable from XML
                                if tex_name in tex_name_to_file:
                                    rel = self._stage_texture_for_unity(
                                        tex_name, tex_name_to_file[tex_name]
                                    )
                                    if rel:
                                        geom_data["texture_path"] = rel
                                # 2) Fallback: export texture pixels from MjModel.tex_data
                                if "texture_path" not in geom_data:
                                    rel = self._export_texture_png_from_model(
                                        model, tex_id, tex_name
                                    )
                                    if rel:
                                        geom_data["texture_path"] = rel
            except Exception:
                pass

            # If we have a texture but no UVs (common for MuJoCo primitives), generate simple UVs.
            if "texture_path" in geom_data and "uvs" not in geom_data:
                if gt in (_GEOM_CYLINDER, _GEOM_CAPSULE, _GEOM_SPHERE):
                    uv2 = _auto_uv_cylindrical(vertices)
                else:
                    uv2 = _auto_uv_planar(vertices, 0, 1)
                if uv2 is not None and len(uv2) == (len(vertices) // 3) * 2:
                    geom_data["uvs"] = uv2
            body_geoms.setdefault(body_id, []).append(geom_data)

        for body_id in sorted(body_geoms.keys()):
            geoms = body_geoms[body_id]
            link_name = "link"
            try:
                link_name = (
                    mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, body_id)
                    or f"body_{body_id}"
                )
            except Exception:
                link_name = f"body_{body_id}"
            # Apply optional link color override if provided
            if link_name in link_color_overrides:
                try:
                    rgba = list(link_color_overrides[link_name])[:4]
                    for g in geoms:
                        g["color"] = rgba
                except Exception:
                    pass
            link_data = {
                "link_idx": body_id,
                "link_idx_local": body_id - 1,
                "link_name": link_name,
                "geoms": geoms,
            }
            mesh_data["links"].append(link_data)

        # 即使 links 为空也返回 mesh_data，让调用方决定是否发送
        # if len(mesh_data["links"]) == 0:
        #     return {}
        return mesh_data

    def save_to_file(self, mesh_data: Dict[str, Any]) -> tuple:
        if not mesh_data or not mesh_data.get("links"):
            return ("", "")
        try:
            output_dir = os.path.join(self._project_root, "unity_mesh_data")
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
        key = id(model)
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
        Copy texture file into unity_mesh_data/textures and return relative path (for Unity LoadTextureFromPath).
        """
        if not src_path:
            return None
        abs_src = src_path
        if not os.path.isabs(abs_src):
            abs_src = os.path.normpath(os.path.join(self._project_root, abs_src))
        if not os.path.isfile(abs_src):
            return None
        tex_dir = os.path.join(self._project_root, "unity_mesh_data", "textures")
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
        key = (id(model), int(tex_id))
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
                img = Image.fromarray(arr[:, :, 0], mode="L")
            elif c == 3:
                img = Image.fromarray(arr, mode="RGB")
            else:
                img = Image.fromarray(arr, mode="RGBA")
            tex_dir = os.path.join(self._project_root, "unity_mesh_data", "textures")
            os.makedirs(tex_dir, exist_ok=True)
            dst_path = os.path.join(tex_dir, f"{tex_name}_{tex_id}.png")
            img.save(dst_path)
            rel_path = os.path.relpath(dst_path, self._project_root).replace("\\", "/")
            self._tex_png_cache[key] = dst_path
            return rel_path
        except Exception:
            return None
