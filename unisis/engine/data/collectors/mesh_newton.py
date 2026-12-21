"""
Mesh collector for Newton backend: MJCF via MuJoCo compile; URDF via visual geometry parsing;
USD via pxr stage walk (visual meshes), with optional MuJoCo fallback from ``SolverMuJoCo.mj_model``.
Output matches Genesis / MuJoCo collectors for Unity.

``SolverMuJoCo`` defaults to ``skip_visual_only_geoms=True``, so the exported MuJoCo model may omit
purely visual USD geometry — file-based USD extraction is the reliable path for Unity.

Per-geom ``color`` [r,g,b,a] follows URDF/MJCF JSON: bound ``UsdShade.Material`` diffuse/opacity,
``UsdPreviewSurface``, Isaac/Omni MDL inputs (e.g. ``diffuse_color_constant`` on ``Looks/DefaultMaterial``),
else ``primvars:displayColor``, else path hints. Packed Isaac USD often has only ``DefaultMaterial``; then
``Payload/Materials.usda`` maps link names to black/metal, resolved from the sibling ``usd_structured``
stage's ``/Materials/black`` and ``/Materials/metal`` (not present in the binary ``g1_isaac.usd`` alone).
"""

from __future__ import annotations

import logging
import os
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple

from unisis.engine.data.collectors.base_collectors import IMeshCollector
from unisis.engine.data.collectors.mesh_chunker import MeshChunker
from unisis.engine.data.collectors.mesh_newton_usd import (  # noqa: F401
    _collect_usd_mesh_from_file,
    _newton_usd_link_names_cache,
    _structured_usd_stage_cache,
    newton_usd_link_names_for_unity,
)
from unisis.engine.data.collectors.mujoco_mesh import MuJoCoMeshCollector
from unisis.engine.geometry import (
    box_vertices_faces as _box_vertices_faces,
)
from unisis.engine.geometry import (
    cylinder_vertices_faces as _cylinder_vertices_faces,
)
from unisis.engine.geometry import (
    rpy_radians_to_quat_wxyz,
)
from unisis.engine.geometry import (
    sphere_vertices_faces as _sphere_vertices_faces,
)
from unisis.utils.paths import resolve_project_root

logger = logging.getLogger(__name__)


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


def _resolve_package_uri(uri: str, base_dir: str) -> Optional[str]:
    """
    Resolve ROS-style URDF mesh URIs like ``package://<pkg>/<relpath>``.

    This repo commonly lays out assets as:
      - <base_dir>/../<pkg>/<relpath>
      - <base_dir>/../../assets/<pkg>/<relpath>
    """
    if not uri or not uri.startswith("package://"):
        return None
    rest = uri[len("package://") :].lstrip("/")
    parts = rest.split("/", 1)
    if not parts or not parts[0]:
        return None
    pkg = parts[0]
    rel = parts[1] if len(parts) > 1 else ""
    candidates = [
        # Common layout: package name equals the asset folder itself, so drop pkg segment.
        os.path.normpath(os.path.join(base_dir, "..", rel)),
        os.path.normpath(os.path.join(base_dir, "..", pkg, rel)),
        os.path.normpath(os.path.join(base_dir, "..", "..", "assets", pkg, rel)),
    ]
    for p in candidates:
        if p and os.path.isfile(p):
            return os.path.abspath(p)
    return None


def _read_mesh_any(
    path: str, scale: Tuple[float, float, float]
) -> Tuple[List[float], List[int], List[float], List[float]]:
    """
    Read mesh file into flat (vertices, faces, uvs, normals) lists.
    - OBJ: uses the existing fast OBJ reader.
    - Others (DAE/STL/PLY/GLB...): uses trimesh when available.
    """
    if not path or not os.path.isfile(path):
        return ([], [], [], [])
    sc = scale if scale != (0.0, 0.0, 0.0) else (1.0, 1.0, 1.0)
    lp = path.lower()
    if lp.endswith(".obj"):
        verts, faces = _read_obj_mesh(path, sc)
        return (verts, faces, [], [])
    try:
        import numpy as np
        import trimesh

        loaded = trimesh.load(path, force=None, process=False)
        if loaded is None:
            return ([], [], [], [])
        if isinstance(loaded, trimesh.Scene):
            meshes = tuple(loaded.dump())
            if not meshes:
                return ([], [], [], [])
            loaded = trimesh.util.concatenate(meshes)
        if not isinstance(loaded, trimesh.Trimesh):
            return ([], [], [], [])
        v = np.asarray(loaded.vertices, dtype=np.float64)
        f = np.asarray(loaded.faces, dtype=np.int64)
        if v.size == 0 or f.size == 0:
            return ([], [], [], [])
        v = v * np.asarray(sc, dtype=np.float64).reshape(1, 3)
        uvs: List[float] = []
        vis = getattr(loaded, "visual", None)
        if vis is not None and getattr(vis, "uv", None) is not None:
            uv_arr = np.asarray(vis.uv, dtype=np.float64)
            if uv_arr.ndim == 2 and uv_arr.shape[0] == v.shape[0] and uv_arr.shape[1] >= 2:
                uvs = uv_arr[:, :2].reshape(-1).tolist()
        normals: List[float] = []
        if getattr(loaded, "vertex_normals", None) is not None:
            vn = np.asarray(loaded.vertex_normals, dtype=np.float64)
            if vn.shape == v.shape:
                normals = vn.reshape(-1).tolist()
        return (
            v.reshape(-1).astype(np.float64).tolist(),
            f.reshape(-1).astype(int).tolist(),
            uvs,
            normals,
        )
    except Exception as exc:
        logger.debug("Newton trimesh load fallback for %s: %s", path, exc)
        return ([], [], [], [])


def _parse_xyz(s: Optional[str]) -> Tuple[float, float, float]:
    if not s or not str(s).strip():
        return (0.0, 0.0, 0.0)
    p = [float(x) for x in str(s).split()[:3]]
    while len(p) < 3:
        p.append(0.0)
    return (p[0], p[1], p[2])


def _parse_rpy_to_quat_wxyz(rpy: Optional[str]) -> List[float]:
    return list(rpy_radians_to_quat_wxyz(_parse_xyz(rpy)))


def _parse_urdf_rgba(
    visual: ET.Element, named_materials: Dict[str, List[float]]
) -> List[float]:
    mat = visual.find("material")
    if mat is not None:
        color_el = mat.find("color")
        if color_el is not None and color_el.get("rgba"):
            try:
                vals = [float(x) for x in str(color_el.get("rgba")).split()[:4]]
                if len(vals) == 3:
                    vals.append(1.0)
                if len(vals) == 4:
                    return vals
            except ValueError:
                pass
        mat_name = mat.get("name")
        if mat_name and mat_name in named_materials:
            return list(named_materials[mat_name])
    return [0.75, 0.75, 0.75, 1.0]


def _collect_urdf_mesh(
    urdf_path: str, entity_idx: int, entity_uid: str
) -> Dict[str, Any]:
    mesh_data: Dict[str, Any] = {
        "type": "mesh_data",
        "entity_idx": entity_idx,
        "entity_uid": entity_uid,
        "entity_name": f"Entity_{entity_idx}",
        "links": [],
    }
    base_dir = os.path.dirname(os.path.abspath(urdf_path))
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    named_materials: Dict[str, List[float]] = {}
    for mat_el in root.findall("material"):
        mat_name = mat_el.get("name")
        color_el = mat_el.find("color")
        if mat_name and color_el is not None and color_el.get("rgba"):
            try:
                vals = [float(x) for x in str(color_el.get("rgba")).split()[:4]]
                if len(vals) == 3:
                    vals.append(1.0)
                if len(vals) == 4:
                    named_materials[mat_name] = vals
            except ValueError:
                pass
    seq = 0
    for link_el in root.findall("link"):
        link_name = link_el.get("name")
        if not link_name:
            continue
        idx_local = -1 if seq == 0 else seq - 1
        geoms: List[Dict[str, Any]] = []
        for visual in link_el.findall("visual"):
            origin = visual.find("origin")
            ip = _parse_xyz(origin.get("xyz") if origin is not None else None)
            iq = _parse_rpy_to_quat_wxyz(
                origin.get("rpy") if origin is not None else None
            )
            geom = visual.find("geometry")
            if geom is None:
                continue
            vertices: List[float] = []
            faces: List[int] = []
            uvs: List[float] = []
            normals: List[float] = []
            for box in geom.findall("box"):
                size = _parse_xyz(box.get("size"))
                hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
                vertices, faces = _box_vertices_faces(hx, hy, hz)
            for sp in geom.findall("sphere"):
                r = float(sp.get("radius") or "1")
                vertices, faces = _sphere_vertices_faces(r, n_div=2)
            for cyl in geom.findall("cylinder"):
                r = float(cyl.get("radius") or "1")
                h = float(cyl.get("length") or "1")
                vertices, faces = _cylinder_vertices_faces(r, h * 0.5)
            for mesh in geom.findall("mesh"):
                fn = mesh.get("filename")
                if not fn:
                    continue
                if fn.startswith("package://"):
                    resolved = _resolve_package_uri(fn, base_dir=base_dir)
                    if not resolved:
                        continue
                    path = resolved
                else:
                    path = (
                        fn
                        if os.path.isabs(fn)
                        else os.path.normpath(os.path.join(base_dir, fn))
                    )
                sc = _parse_xyz(mesh.get("scale"))
                if sc == (0.0, 0.0, 0.0):
                    sc = (1.0, 1.0, 1.0)
                vertices, faces, uvs, normals = _read_mesh_any(path, sc)
            if not vertices or not faces:
                continue
            geom_entry: Dict[str, Any] = {
                "geom_idx": len(geoms),
                "vertices": vertices,
                "faces": faces,
                "init_pos": list(ip),
                "init_quat": iq,
                "color": _parse_urdf_rgba(visual, named_materials),
            }
            if uvs:
                geom_entry["uvs"] = uvs
            if normals:
                geom_entry["normals"] = normals
            geoms.append(geom_entry)
        mesh_data["links"].append(
            {
                "link_idx": seq,
                "link_idx_local": idx_local,
                "link_name": link_name,
                "geoms": geoms,
            }
        )
        seq += 1

    return mesh_data


def _normalize_link_name(name: Optional[str]) -> str:
    if not name:
        return ""
    n = str(name).strip().lower()
    if "/" in n:
        n = n.rsplit("/", 1)[-1]
    if "::" in n:
        n = n.rsplit("::", 1)[-1]
    return n


def _normalize_link_name_loose(name: Optional[str]) -> str:
    """
    Match USD short names to Newton body_label when one side uses ``*_link`` / ``*_joint``
    and the other does not (common on G1 / Isaac exports).
    """
    base = _normalize_link_name(name)
    for suf in ("_visual", "_collision", "_fixed", "_link", "_joint"):
        if base.endswith(suf) and len(base) > len(suf) + 1:
            base = base[: -len(suf)]
    return "".join(c for c in base if c.isalnum())


def _reorder_mesh_links_by_backend_order(
    mesh_data: Dict[str, Any], backend_link_names: Optional[List[str]]
) -> Dict[str, Any]:
    """
    Reorder URDF mesh links to match backend body/link order so Unity link poses
    and mesh hierarchy stay aligned in Newton mode.
    """
    if not mesh_data or not backend_link_names:
        return mesh_data
    raw_links = mesh_data.get("links") or []
    if not raw_links:
        return mesh_data

    by_norm: Dict[str, Dict[str, Any]] = {}
    for link in raw_links:
        k = _normalize_link_name(link.get("link_name"))
        if k and k not in by_norm:
            by_norm[k] = link

    # Loose keys for Isaac/USD vs Newton label mismatches (exact first, then fuzzy).
    by_loose: Dict[str, Dict[str, Any]] = {}
    for link in raw_links:
        lk = _normalize_link_name_loose(link.get("link_name"))
        if lk and lk not in by_loose:
            by_loose[lk] = link

    reordered: List[Dict[str, Any]] = []
    consumed_raw_keys: set[str] = set()

    def _raw_key(link: Dict[str, Any]) -> str:
        return _normalize_link_name(link.get("link_name"))

    for i, backend_name in enumerate(backend_link_names):
        idx_local = -1 if i == 0 else i - 1
        key = _normalize_link_name(backend_name)
        src: Optional[Dict[str, Any]] = None

        if key in by_norm:
            cand = by_norm[key]
            ck = _raw_key(cand)
            if ck not in consumed_raw_keys:
                src = cand

        if src is None:
            loose_k = _normalize_link_name_loose(backend_name)
            cand = by_loose.get(loose_k)
            if cand is not None:
                ck = _raw_key(cand)
                if ck not in consumed_raw_keys:
                    src = cand

        if src is None:
            reordered.append(
                {
                    "link_idx": i,
                    "link_idx_local": idx_local,
                    "link_name": str(backend_name),
                    "geoms": [],
                }
            )
            continue

        consumed_raw_keys.add(_raw_key(src))
        reordered.append(
            {
                "link_idx": i,
                "link_idx_local": idx_local,
                "link_name": str(backend_name),
                "geoms": src.get("geoms") or [],
            }
        )

    # Keep unmatched URDF/USD links (if any) to avoid silently dropping visuals.
    for link in raw_links:
        rk = _raw_key(link)
        if rk and rk in consumed_raw_keys:
            continue
        reordered.append(link)

    out = dict(mesh_data)
    out["links"] = reordered
    return out


def _mj_mesh_filter_by_newton_bodies(
    mesh_data: Dict[str, Any],
    solver: Any,
    body_start: int,
    body_end: int,
    world: int = 0,
) -> Dict[str, Any]:
    """Keep only MuJoCo bodies whose mapped Newton body index lies in [body_start, body_end)."""
    mmap = getattr(solver, "mjc_body_to_newton", None)
    if mmap is None or body_start >= body_end:
        return mesh_data
    try:
        arr = mmap.numpy()
    except Exception:
        try:
            import numpy as np

            arr = np.asarray(mmap)
        except Exception:
            return mesh_data
    if arr.ndim != 2 or world >= arr.shape[0]:
        return mesh_data
    row = arr[world]
    new_links: List[Dict[str, Any]] = []
    for link in mesh_data.get("links") or []:
        mj_bid = int(link.get("link_idx", -1))
        if mj_bid < 0 or mj_bid >= len(row):
            continue
        nb = int(row[mj_bid])
        if body_start <= nb < body_end:
            new_links.append(link)
    out = dict(mesh_data)
    out["links"] = new_links
    return out


class NewtonMeshCollector(IMeshCollector):
    """MJCF, URDF, and USD (file-based USD visuals + optional MuJoCo fallback)."""

    def __init__(
        self,
        project_root: Optional[str] = None,
        enable_mesh_chunking: bool = True,
        max_vertices_per_chunk: int = 60000,
    ):
        if project_root is None:
            project_root = resolve_project_root()
        self._project_root = project_root
        self.enable_mesh_chunking = enable_mesh_chunking
        self.mesh_chunker = (
            MeshChunker(max_vertices_per_chunk) if enable_mesh_chunking else None
        )
        self._mjc = MuJoCoMeshCollector(project_root=project_root)

    @property
    def project_root(self) -> str:
        return self._project_root

    def is_mesh_entity(self, entity: Any) -> bool:
        et = (
            getattr(entity, "type", None) or getattr(entity, "entity_type", None) or ""
        ).lower()
        return et in ("urdf", "mjcf", "robot", "usd")

    def collect_mesh_data(
        self,
        entity: Any,
        link_color_overrides: Optional[Dict[tuple, List[float]]] = None,
    ) -> Dict[str, Any]:
        be = getattr(entity, "backend_entity", None) or entity
        et = (
            getattr(entity, "type", None)
            or getattr(entity, "entity_type", None)
            or getattr(be, "type", "")
            or ""
        ).lower()
        cfg = getattr(entity, "config", None) or getattr(be, "config", None) or {}
        path = cfg.get("file")
        idx = int(getattr(be, "idx", 0))
        uid = str(getattr(be, "uid", getattr(entity, "id", "0")))

        if et == "mjcf" and path:
            try:
                import mujoco
            except ImportError:
                return {}
            if not os.path.isfile(path):
                return {}
            model = mujoco.MjModel.from_xml_path(os.fspath(path))
            eid = getattr(entity, "id", str(idx))

            class _Stub:
                def __init__(self):
                    self._model = model
                    self.idx = idx
                    self.id = eid
                    self.entity_id = eid

            return self._mjc.collect_mesh_data(_Stub())
        if et == "urdf" and path and os.path.isfile(path):
            md = _collect_urdf_mesh(os.fspath(path), idx, uid)
            backend_link_names = getattr(be, "_link_names", None)
            return _reorder_mesh_links_by_backend_order(md, backend_link_names)
        if et == "usd" and path and os.path.isfile(path):
            md = _collect_usd_mesh_from_file(os.fspath(path), idx, uid)
            links = md.get("links") or []
            total_geoms = sum(len(ln.get("geoms") or []) for ln in links)
            if total_geoms == 0:
                scene = getattr(be, "_scene", None)
                sol = getattr(scene, "solver", None) if scene is not None else None
                mj = getattr(sol, "mj_model", None) if sol is not None else None
                if mj is not None:
                    eid = getattr(entity, "id", str(idx))

                    class _Stub:
                        def __init__(self) -> None:
                            self._model = mj
                            self.idx = idx
                            self.id = eid
                            self.entity_id = eid

                    md = self._mjc.collect_mesh_data(_Stub())
                    md = _mj_mesh_filter_by_newton_bodies(
                        md,
                        sol,
                        int(getattr(be, "body_start", 0)),
                        int(getattr(be, "body_end", 0)),
                    )
            backend_link_names = getattr(be, "_link_names", None)
            return _reorder_mesh_links_by_backend_order(md, backend_link_names)
        return {}

    def save_to_file(self, mesh_data: Dict[str, Any]) -> tuple:
        return self._mjc.save_to_file(mesh_data)

    def create_file_message(
        self, mesh_data: Dict[str, Any], file_path: str, relative_path: str
    ) -> Dict[str, Any]:
        return self._mjc.create_file_message(mesh_data, file_path, relative_path)
