"""
PyBullet mesh collector: export URDF visual meshes for Unity sync.
Supports OBJ mesh files and primitive shapes (box, sphere, cylinder) so Unity receives full robot mesh.
"""

import json
import os
from typing import Any, Dict, List, Optional, Tuple

from unisis.engine.data.collectors.base_collectors import IMeshCollector
from unisis.engine.data.collectors.mujoco_mesh import (
    _box_vertices_faces,
    _cylinder_vertices_faces,
    _sphere_vertices_faces,
)


def _read_obj_mesh(
    path: str, scale: Tuple[float, float, float]
) -> Tuple[List[float], List[int]]:
    vertices: List[List[float]] = []
    faces: List[int] = []
    sx, sy, sz = scale
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    vertices.append(
                        [
                            float(parts[1]) * sx,
                            float(parts[2]) * sy,
                            float(parts[3]) * sz,
                        ]
                    )
            elif line.startswith("f "):
                refs = line.split()[1:]
                idxs = []
                for ref in refs:
                    token = ref.split("/")[0]
                    if not token:
                        continue
                    vi = int(token)
                    if vi < 0:
                        vi = len(vertices) + vi
                    else:
                        vi = vi - 1
                    idxs.append(vi)
                if len(idxs) >= 3:
                    for i in range(1, len(idxs) - 1):
                        faces.extend([idxs[0], idxs[i], idxs[i + 1]])
    flat_vertices: List[float] = []
    for v in vertices:
        flat_vertices.extend(v)
    return flat_vertices, faces


class PyBulletMeshCollector(IMeshCollector):
    def __init__(self, project_root: Optional[str] = None):
        self._project_root = project_root or os.getcwd()

    @property
    def project_root(self) -> str:
        return self._project_root

    def is_mesh_entity(self, entity: Any) -> bool:
        et = (
            getattr(entity, "type", None) or getattr(entity, "entity_type", None) or ""
        ).lower()
        return et in ("urdf", "mjcf", "robot")

    def collect_mesh_data(
        self,
        entity: Any,
        link_color_overrides: Optional[Dict[tuple, List[float]]] = None,
    ) -> Dict[str, Any]:
        be = getattr(entity, "_backend_entity", None) or entity
        body_id = getattr(be, "_body_id", None)
        client_id = getattr(be, "_client_id", None)
        if body_id is None or client_id is None:
            return {}
        import pybullet as p

        visual_shapes = p.getVisualShapeData(body_id, physicsClientId=client_id) or []
        num_joints = p.getNumJoints(body_id, physicsClientId=client_id)
        # One entry per link in body order (base then 0..num_joints-1), same as Genesis: one per link.
        link_order = [-1] + list(range(num_joints))
        mesh_data = {
            "type": "mesh_data",
            "entity_idx": getattr(be, "idx", 0),
            "entity_uid": str(getattr(be, "id", getattr(be, "entity_id", "0"))),
            "entity_name": f"Entity_{getattr(be, 'idx', 0)}",
            "links": [],
        }
        by_link: Dict[int, Dict[str, Any]] = {}
        for item in visual_shapes:
            link_idx = int(item[1])
            geom_type = int(item[2])
            scale = item[3] if len(item) > 3 else (1.0, 1.0, 1.0)
            mesh_path_raw = item[4]
            init_pos = list(item[5])[:3]
            init_quat_xyzw = list(item[6])[:4]
            color = list(item[7])[:4]
            # Normalize 0-255 to 0-1 if needed
            if len(color) >= 3 and max(color[:3]) > 1.0:
                color = [float(c) / 255.0 for c in color[:3]] + (
                    color[3:4] if len(color) > 3 else [1.0]
                )
            if len(color) < 4:
                color = (color + [1.0] * 4)[:4]
            rgb = [float(color[0]), float(color[1]), float(color[2])]
            # Pure black or near-black: invisible in Unity; use dark gray
            if sum(rgb) < 0.05:
                color = [0.28, 0.28, 0.28, float(color[3]) if len(color) > 3 else 1.0]
            # Pure white or near-white: invisible on light background; use mid gray (match Genesis)
            elif sum(rgb) > 2.85 or all(c >= 0.95 for c in rgb):
                color = [0.35, 0.35, 0.35, float(color[3]) if len(color) > 3 else 1.0]
            link_name = (
                getattr(be, "_base_link_name", "base")
                if link_idx == -1
                else next(
                    (
                        n
                        for n, idx in getattr(be, "_link_name_to_index", {}).items()
                        if idx == link_idx
                    ),
                    f"link_{link_idx}",
                )
            )
            unity_idx_local = 0 if link_idx == -1 else link_idx + 1
            link_entry = by_link.setdefault(
                unity_idx_local,
                {
                    "link_idx": link_idx,
                    "link_idx_local": unity_idx_local,
                    "link_name": link_name,
                    "geoms": [],
                },
            )
            init_quat = [
                float(init_quat_xyzw[3]),
                float(init_quat_xyzw[0]),
                float(init_quat_xyzw[1]),
                float(init_quat_xyzw[2]),
            ]
            vertices, faces = [], []
            if geom_type == p.GEOM_BOX and len(scale) >= 3:
                hx = float(scale[0])
                hy = float(scale[1]) if len(scale) > 1 else hx
                hz = float(scale[2]) if len(scale) > 2 else hx
                vertices, faces = _box_vertices_faces(hx, hy, hz)
            elif geom_type == p.GEOM_SPHERE and len(scale) >= 1:
                r = float(scale[0])
                vertices, faces = _sphere_vertices_faces(r, n_div=2)
            elif geom_type == p.GEOM_CYLINDER and len(scale) >= 2:
                r = float(scale[0])
                height = float(scale[1])
                vertices, faces = _cylinder_vertices_faces(r, height * 0.5)
            elif geom_type == p.GEOM_MESH:
                mesh_path = (
                    mesh_path_raw.decode("utf-8")
                    if isinstance(mesh_path_raw, (bytes, bytearray))
                    else str(mesh_path_raw)
                )
                if not mesh_path or not os.path.isfile(mesh_path):
                    # Try under pybullet_data (e.g. Franka URDF loaded from there)
                    try:
                        import pybullet_data

                        base_dir = pybullet_data.getDataPath()
                        candidate = os.path.join(base_dir, os.path.basename(mesh_path))
                        if os.path.isfile(candidate):
                            mesh_path = candidate
                        else:
                            for sub in ("franka_panda", "franka"):
                                candidate = os.path.join(
                                    base_dir, sub, os.path.basename(mesh_path)
                                )
                                if os.path.isfile(candidate):
                                    mesh_path = candidate
                                    break
                    except Exception:
                        pass
                if mesh_path and os.path.isfile(mesh_path):
                    ext = os.path.splitext(mesh_path)[1].lower()
                    if ext == ".obj":
                        s3 = (
                            float(scale[0]) if len(scale) > 0 else 1.0,
                            float(scale[1]) if len(scale) > 1 else 1.0,
                            float(scale[2]) if len(scale) > 2 else 1.0,
                        )
                        vertices, faces = _read_obj_mesh(mesh_path, s3)
            if not vertices or not faces:
                continue
            link_entry["geoms"].append(
                {
                    "geom_idx": len(link_entry["geoms"]),
                    "vertices": vertices,
                    "faces": faces,
                    "init_pos": init_pos,
                    "init_quat": init_quat,
                    "color": color,
                }
            )
        # One entry per link: base then 0..num_joints-1; empty geoms for links with no visual.
        all_link_names = getattr(be, "_all_link_names", [])
        all_link_indices = getattr(be, "_all_link_indices", [])
        base_name = getattr(be, "_base_link_name", "base")
        for seq_idx, link_idx in enumerate(link_order):
            link_idx_local = seq_idx
            key = 0 if link_idx == -1 else link_idx + 1
            if key in by_link:
                entry = dict(by_link[key])
                entry["link_idx_local"] = link_idx_local
                mesh_data["links"].append(entry)
            else:
                link_name = (
                    base_name
                    if link_idx == -1
                    else (
                        all_link_names[all_link_indices.index(link_idx)]
                        if link_idx in all_link_indices
                        else f"link_{link_idx}"
                    )
                )
                mesh_data["links"].append(
                    {
                        "link_idx": link_idx,
                        "link_idx_local": link_idx_local,
                        "link_name": link_name,
                        "geoms": [],
                    }
                )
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
