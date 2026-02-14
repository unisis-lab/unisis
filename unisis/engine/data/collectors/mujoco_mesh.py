"""
MuJoCo mesh collector: export mesh from MjModel for Unity sync.
Output format matches Genesis (links/geoms with vertices, faces, init_pos, init_quat, color).
Franka 等 MJCF 常用 primitive（sphere/capsule/box）而非 mesh 文件，必须一并导出否则 Unity 只收到空 mesh 显示成球。
"""

import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

from unisis.engine.data.collectors.base_collectors import IMeshCollector

# MuJoCo geom types (mjGeom enum)
_GEOM_SPHERE = 2
_GEOM_CAPSULE = 3
_GEOM_CYLINDER = 5
_GEOM_BOX = 6
_GEOM_MESH = 7


def _box_vertices_faces(
    hx: float, hy: float, hz: float
) -> Tuple[List[float], List[int]]:
    """Unit box half-extents (hx,hy,hz) -> vertices (24 floats), faces (36 ints)."""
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
    # 12 triangles: -z, +z, -y, +y, -x, +x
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

    def collect_mesh_data(self, entity: Any) -> Dict[str, Any]:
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
        geom_pos = model.geom_pos
        geom_quat = model.geom_quat
        geom_size = getattr(model, "geom_size", None)
        geom_rgba = getattr(model, "geom_rgba", None)
        mesh_vertadr = model.mesh_vertadr if nmesh > 0 else None
        mesh_faceadr = model.mesh_faceadr if nmesh > 0 else None
        mesh_vert = model.mesh_vert if nmesh > 0 else None
        mesh_face = model.mesh_face if nmesh > 0 else None

        body_geoms: Dict[int, List[Dict[str, Any]]] = {}
        for g in range(ngeom):
            body_id = int(geom_bodyid[g])
            # MuJoCo: body_id=0 is worldbody, body_id>=1 are actual bodies
            if body_id < 1:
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
                face_slice = mesh_face[f_start * 3 : f_end * 3]
                faces = (
                    face_slice.tolist()
                    if hasattr(face_slice, "tolist")
                    else list(face_slice)
                )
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
                vertices, faces = _box_vertices_faces(hx, hy, hz)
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
            geom_data = {
                "geom_idx": int(g),
                "vertices": vertices,
                "faces": faces,
                "init_pos": init_pos[:3],
                "init_quat": init_quat[:4],
                "color": color[:4],
            }
            body_geoms.setdefault(body_id, []).append(geom_data)

        for body_id in sorted(body_geoms.keys()):
            geoms = body_geoms[body_id]
            link_name = "link"
            try:
                link_name = (
                    mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
                    or f"body_{body_id}"
                )
            except Exception:
                link_name = f"body_{body_id}"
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
