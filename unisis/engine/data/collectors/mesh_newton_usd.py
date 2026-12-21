"""USD mesh extraction and Isaac material resolution helpers for NewtonMeshCollector."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from unisis.engine.geometry import (
    box_vertices_faces as _box_vertices_faces,
)
from unisis.engine.geometry import (
    cylinder_vertices_faces as _cylinder_vertices_faces,
)
from unisis.engine.geometry import (
    sphere_vertices_faces as _sphere_vertices_faces,
)

logger = logging.getLogger(__name__)

# Open structured Isaac companion stage once per process (Materials/black|metal live here, not in packed g1_isaac.usd).
_structured_usd_stage_cache: Dict[str, Any] = {}

# Prim name segments often used for grouping under a rigid link (skip when resolving link Xform).
_USD_LINK_SKIP_NAMES = frozenset(
    {
        "visuals",
        "visual",
        "geometry",
        "geometries",
        "geom",
        "geoms",
        "meshes",
        "mesh",
        "collision",
        "collisions",
        "proxies",
        "proxy",
    }
)


def _triangulate_usd_face_indices(fvi: Any, fvc: Any) -> Tuple[List[int], int]:
    """USD faceVertexIndices + faceVertexCounts -> flat triangle indices (0-based)."""
    if fvi is None or fvc is None:
        return [], 0
    indices = list(fvi)
    counts = list(fvc)
    out: List[int] = []
    k = 0
    for c in counts:
        if c < 3:
            k += c
            continue
        if c == 3:
            out.extend(indices[k : k + 3])
        else:
            for j in range(1, c - 1):
                out.extend([indices[k], indices[k + j], indices[k + j + 1]])
        k += c
    return out, len(counts)


def _mat4d_to_pos_quat_wxyz(m: Any) -> Tuple[List[float], List[float]]:
    """pxr Gf.Matrix4d -> pos + quaternion w,x,y,z."""
    tr = m.ExtractTranslation()
    q = m.ExtractRotation().GetQuat()
    w = float(q.GetReal())
    imag = q.GetImaginary()
    return (
        [float(tr[0]), float(tr[1]), float(tr[2])],
        [w, float(imag[0]), float(imag[1]), float(imag[2])],
    )


def _usd_resolve_link_xform_prim(mesh_prim: Any) -> Any:
    """Walk parents to find an Xform that represents the articulation link."""
    from pxr import UsdGeom

    p = mesh_prim.GetParent()
    while p and p.IsValid():
        if p.IsA(UsdGeom.Xform):
            name = str(p.GetName()).lower()
            if name not in _USD_LINK_SKIP_NAMES:
                return p
        p = p.GetParent()
    p = mesh_prim.GetParent()
    return p if p and p.IsValid() else mesh_prim


def _usd_path_suggests_collision_prim(path_str: str) -> bool:
    """True if prim path is under a collision scope (Isaac / Omniverse convention)."""
    parts = str(path_str).lower().strip("/").split("/")
    return "collision" in parts or "collisions" in parts


def _usd_prim_is_visual_for_sync(prim: Any) -> bool:
    """
    Exclude USD collision prims from the visual mesh export.

    Newton marks colliders with enabled ``UsdPhysics.CollisionAPI``.
    """
    try:
        from pxr import UsdGeom, UsdPhysics
    except ImportError:
        return True

    if _usd_path_suggests_collision_prim(str(prim.GetPath())):
        return False

    if UsdPhysics.CollisionAPI(prim):
        api = UsdPhysics.CollisionAPI(prim)
        en = api.GetCollisionEnabledAttr()
        if en.IsValid() and en.Get() is False:
            return True
        return False

    if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
        return False

    if prim.IsA(UsdGeom.Imageable):
        img = UsdGeom.Imageable(prim)
        pur = img.GetPurposeAttr()
        if pur.IsValid():
            t = pur.Get()
            if t is not None:
                s = str(t).lower()
                if s in ("guide", "proxy"):
                    return False
    return True


# Fallback RGBA when USD has no authored color/material (matches previous Unisis behavior).
_DEFAULT_USD_MESH_RGBA: List[float] = [0.75, 0.75, 0.75, 1.0]


def _usd_vec3f_to_rgb(v: Any) -> Optional[List[float]]:
    if v is None:
        return None
    try:
        return [float(v[0]), float(v[1]), float(v[2])]
    except Exception:
        return None


def _usd_try_shader_preview_diffuse(shader_prim: Any) -> Optional[List[float]]:
    """Read UsdPreviewSurface.inputs:diffuseColor if this prim is a Preview surface shader."""
    try:
        from pxr import UsdShade
    except ImportError:
        return None
    sh = UsdShade.Shader(shader_prim)
    id_attr = sh.GetIdAttr().Get()
    if id_attr is None or str(id_attr) != "UsdPreviewSurface":
        return None
    inp = sh.GetInput("diffuseColor")
    if inp is None:
        return None
    val = inp.Get()
    return _usd_vec3f_to_rgb(val)


def _usd_try_shader_mdl_omni_diffuse(shader_prim: Any) -> Optional[List[float]]:
    """Isaac / Omni MDL-style Shader: diffuse_color_constant, etc. (packed g1_isaac DefaultMaterial)."""
    try:
        from pxr import UsdShade
    except ImportError:
        return None
    sh = UsdShade.Shader(shader_prim)
    for nm in (
        "diffuse_color_constant",
        "diffuseColor",
        "base_color_constant",
        "baseColor",
    ):
        inp = sh.GetInput(nm)
        if inp is None:
            continue
        val = inp.Get()
        rgb = _usd_vec3f_to_rgb(val)
        if rgb is not None:
            return rgb
    return None


def _usd_rgba_from_material_prim(material_prim: Any) -> Optional[List[float]]:
    """UsdShade.Material: root diffuse, PreviewSurface child, then MDL/Omni shader inputs."""
    try:
        from pxr import UsdShade
    except ImportError:
        return None
    if material_prim is None or not material_prim.IsValid():
        return None
    m = UsdShade.Material(material_prim)
    inp = m.GetInput("diffuseColor")
    if inp is not None:
        val = inp.Get()
        rgb = _usd_vec3f_to_rgb(val)
        if rgb is not None:
            a = 1.0
            op = m.GetInput("opacity")
            if op is not None and op.Get() is not None:
                try:
                    a = float(op.Get())
                except (TypeError, ValueError):
                    a = 1.0
            return [rgb[0], rgb[1], rgb[2], a]
    for child in material_prim.GetChildren():
        rgb = _usd_try_shader_preview_diffuse(child)
        if rgb is not None:
            return [rgb[0], rgb[1], rgb[2], 1.0]
    for child in material_prim.GetChildren():
        rgb = _usd_try_shader_mdl_omni_diffuse(child)
        if rgb is not None:
            return [rgb[0], rgb[1], rgb[2], 1.0]
    return None


def _usd_rgba_hint_from_material_path(path_str: str) -> Optional[List[float]]:
    """Heuristic for Isaac / packed USD when MDL omits simple diffuse (matches Materials.usda)."""
    s = str(path_str).lower()
    if "/materials/black" in s or s.endswith("/black"):
        return [0.033, 0.033, 0.033, 1.0]
    if "/materials/metal" in s or s.endswith("/metal"):
        return [0.448, 0.448, 0.448, 1.0]
    if "defaultmaterial" in s or "/looks/default" in s:
        return [0.5, 0.5, 0.5, 1.0]
    return None


def _usd_path_is_default_looks_material(path_str: str) -> bool:
    """Packed Isaac robots often bind every visual to a single Looks/DefaultMaterial (MDL)."""
    s = str(path_str).lower()
    return "defaultmaterial" in s or "/looks/default" in s


def _find_sidecar_structured_stage_usda(usd_path: str) -> Optional[str]:
    """
    Companion ``usd_structured/g1_29dof_with_hand_rev_1_0.usda`` (or first ``*.usda`` there)
    composes ``/Materials/black`` and ``/Materials/metal``; packed ``g1_isaac.usd`` does not.
    """
    base = Path(os.path.abspath(usd_path)).parent
    candidates = (
        base / "usd_structured" / "g1_29dof_with_hand_rev_1_0.usda",
        base.parent / "usd_structured" / "g1_29dof_with_hand_rev_1_0.usda",
    )
    for cand in candidates:
        if cand.is_file():
            return os.fspath(cand)
    ud = base / "usd_structured"
    if ud.is_dir():
        for p in sorted(ud.glob("*.usda")):
            if p.is_file():
                return os.fspath(p)
    ud2 = base.parent / "usd_structured"
    if ud2.is_dir():
        for p in sorted(ud2.glob("*.usda")):
            if p.is_file():
                return os.fspath(p)
    return None


def _usd_get_cached_structured_stage(structured_usda_path: str) -> Any:
    if structured_usda_path in _structured_usd_stage_cache:
        return _structured_usd_stage_cache[structured_usda_path]
    try:
        from pxr import Usd
    except ImportError:
        _structured_usd_stage_cache[structured_usda_path] = None
        return None
    st = Usd.Stage.Open(os.fspath(structured_usda_path))
    _structured_usd_stage_cache[structured_usda_path] = st
    return st


def _usd_rgba_from_tag_materials_on_stage(
    stage: Any, tag: str
) -> Optional[List[float]]:
    """Resolve ``Materials/black`` or ``Materials/metal`` on a composed stage (e.g. structured usda)."""
    if stage is None:
        return None
    try:
        root = stage.GetDefaultPrim()
        if not root or not root.IsValid():
            return None
        name = "black" if tag == "black" else "metal"
        mp = stage.GetPrimAtPath(f"{root.GetPath()}/Materials/{name}")
        if not mp.IsValid():
            return None
        return _usd_rgba_from_material_prim(mp)
    except Exception:
        return None


def _find_sidecar_materials_usda(usd_path: str) -> Optional[str]:
    """
    Optional ``Payload/Materials.usda`` next to packaged USD (e.g. Unitree G1 ``g1_isaac.usd``),
    which authors per-mesh ``material:binding`` to black/metal when the binary stage uses one default.
    """
    base = Path(os.path.abspath(usd_path)).parent
    candidates = (
        base / "usd_structured" / "Payload" / "Materials.usda",
        base / "Payload" / "Materials.usda",
        base.parent / "usd_structured" / "Payload" / "Materials.usda",
    )
    for cand in candidates:
        if cand.is_file():
            return os.fspath(cand)
    return None


def _parse_materials_usda_mesh_bindings(path: str) -> Dict[str, str]:
    """
    Lightweight parse: ``over "mesh_name"`` stack + ``rel material:binding`` -> ``black`` | ``metal``.
    Matches official ``Materials.usda`` next to Isaac-exported assets.
    """
    out: Dict[str, str] = {}
    stack: List[str] = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped.startswith("over "):
                    m = re.match(r'over\s+"([^"]+)"', stripped)
                    if m:
                        stack.append(m.group(1))
                elif stripped == "}":
                    if stack:
                        stack.pop()
                elif "material:binding" in line and "Materials/" in line:
                    key = stack[-1] if stack else None
                    if not key:
                        continue
                    if "Materials/black" in line:
                        out[key] = "black"
                    elif "Materials/metal" in line:
                        out[key] = "metal"
    except OSError:
        return {}
    return out


def _usd_mesh_material_lookup_key(prim: Any) -> str:
    """Resolve Materials.usda ``over`` name (e.g. ``left_ankle_roll_link``) from a mesh prim."""
    try:
        p = prim
        for _ in range(12):
            if not p or not p.IsValid():
                break
            n = str(p.GetName())
            if n.endswith("_link"):
                return n
            p = p.GetParent()
        p = prim.GetParent()
        if p and p.IsValid():
            return str(p.GetName())
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug("USD parent link lookup fallback for %s: %s", prim, exc)
    return str(prim.GetName())


def _usd_rgba_is_uniform_placeholder_gray(rgba: List[float]) -> bool:
    """True when color is the packed-default gray (no per-part info), so sidecar may apply."""
    if len(rgba) < 3:
        return True
    r, g, b = float(rgba[0]), float(rgba[1]), float(rgba[2])
    if abs(r - g) > 0.02 or abs(r - b) > 0.02:
        return False
    m = r
    return (0.48 <= m <= 0.52) or (0.73 <= m <= 0.78)


def _usd_maybe_sidecar_mesh_material_rgba(
    prim: Any,
    rgba: List[float],
    mesh_material_map: Optional[Dict[str, str]],
    source_usd_path: Optional[str] = None,
) -> List[float]:
    """
    Legacy path when placeholder gray is used and structured Materials cannot be opened:
    apply tag using path hints (same numeric targets as MaterialsLibrary when available).
    """
    if not mesh_material_map or not _usd_rgba_is_uniform_placeholder_gray(rgba):
        return rgba
    key = _usd_mesh_material_lookup_key(prim)
    tag = mesh_material_map.get(key)
    if tag == "black":
        if source_usd_path:
            sp = _find_sidecar_structured_stage_usda(source_usd_path)
            if sp:
                st = _usd_get_cached_structured_stage(sp)
                got = _usd_rgba_from_tag_materials_on_stage(st, "black")
                if got is not None:
                    return got
        fb = _usd_rgba_hint_from_material_path("/Materials/black")
        return fb if fb is not None else rgba
    if tag == "metal":
        if source_usd_path:
            sp = _find_sidecar_structured_stage_usda(source_usd_path)
            if sp:
                st = _usd_get_cached_structured_stage(sp)
                got = _usd_rgba_from_tag_materials_on_stage(st, "metal")
                if got is not None:
                    return got
        fb = _usd_rgba_hint_from_material_path("/Materials/metal")
        return fb if fb is not None else rgba
    return rgba


def _usd_rgba_for_geom_prim(
    prim: Any,
    time_code: Any,
    mesh_material_map: Optional[Dict[str, str]] = None,
    source_usd_path: Optional[str] = None,
) -> List[float]:
    """
    Resolve per-geom RGBA for Unity ``color`` field.

    Packed Isaac USD (``g1_isaac.usd``) binds Omni/MDL ``Looks/DefaultMaterial`` only; per-link
    ``Materials/black`` / ``Materials/metal`` live on a sibling structured stage — resolve those
    when ``Payload/Materials.usda`` sidecar maps link names. Also reads MDL ``diffuse_color_constant``.

    Same JSON shape as URDF/MJCF collectors (``color``: [r,g,b,a]); Unity unchanged.
    """
    try:
        from pxr import UsdGeom, UsdShade
    except ImportError:
        return _usd_maybe_sidecar_mesh_material_rgba(
            prim, list(_DEFAULT_USD_MESH_RGBA), mesh_material_map, source_usd_path
        )

    try:
        mb = UsdShade.MaterialBindingAPI(prim)
        mat, _rel = mb.ComputeBoundMaterial()
        if mat:
            mp = mat.GetPrim()
            path_str = str(mp.GetPath())
            # Single MDL default for all geoms + Materials.usda link -> Materials/black|metal on structured stage
            if (
                _usd_path_is_default_looks_material(path_str)
                and mesh_material_map
                and source_usd_path
            ):
                key = _usd_mesh_material_lookup_key(prim)
                tag = mesh_material_map.get(key)
                if tag in ("black", "metal"):
                    sp = _find_sidecar_structured_stage_usda(source_usd_path)
                    if sp:
                        st = _usd_get_cached_structured_stage(sp)
                        rgba_tag = _usd_rgba_from_tag_materials_on_stage(st, tag)
                        if rgba_tag is not None:
                            return rgba_tag
                    hint_fb = _usd_rgba_hint_from_material_path(f"/Materials/{tag}")
                    if hint_fb is not None:
                        return hint_fb
            rgba = _usd_rgba_from_material_prim(mp)
            if rgba is not None:
                return _usd_maybe_sidecar_mesh_material_rgba(
                    prim, rgba, mesh_material_map, source_usd_path
                )
            hint = _usd_rgba_hint_from_material_path(path_str)
            if hint is not None:
                return _usd_maybe_sidecar_mesh_material_rgba(
                    prim, hint, mesh_material_map, source_usd_path
                )
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug("USD shader rgba hint fallback skipped: %s", exc)

    try:
        g = UsdGeom.Gprim(prim)
        ca = g.GetDisplayColorAttr()
        if ca.IsValid():
            v = ca.Get(time_code)
            if v is not None and len(v) > 0:
                rgb = _usd_vec3f_to_rgb(v[0])
                if rgb is not None:
                    a = 1.0
                    oa = g.GetDisplayOpacityAttr()
                    if oa.IsValid():
                        ov = oa.Get(time_code)
                        if ov is not None:
                            try:
                                if hasattr(ov, "__len__") and len(ov) > 0:
                                    a = float(ov[0])
                                else:
                                    a = float(ov)
                            except (IndexError, TypeError, ValueError):
                                a = 1.0
                    return _usd_maybe_sidecar_mesh_material_rgba(
                        prim,
                        [rgb[0], rgb[1], rgb[2], a],
                        mesh_material_map,
                        source_usd_path,
                    )
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug("USD MDL material lookup fallback skipped: %s", exc)

    return _usd_maybe_sidecar_mesh_material_rgba(
        prim, list(_DEFAULT_USD_MESH_RGBA), mesh_material_map, source_usd_path
    )


def _collect_usd_mesh_from_file(
    usd_path: str, entity_idx: int, entity_uid: str
) -> Dict[str, Any]:
    """
    Walk a USD stage for UsdGeom mesh primitives and simple shapes; build Unity mesh_data dict.
    """
    try:
        from pxr import Usd, UsdGeom
    except ImportError:
        return {}

    mesh_data: Dict[str, Any] = {
        "type": "mesh_data",
        "entity_idx": entity_idx,
        "entity_uid": entity_uid,
        "entity_name": f"Entity_{entity_idx}",
        "links": [],
    }
    stage = Usd.Stage.Open(os.fspath(usd_path))
    if not stage:
        return {}

    sidecar = _find_sidecar_materials_usda(usd_path)
    mesh_material_map: Dict[str, str] = (
        _parse_materials_usda_mesh_bindings(sidecar) if sidecar else {}
    )

    # link_key (normalized path string) -> { "link_name": str, "geoms": [...] }
    links_acc: Dict[str, Dict[str, Any]] = {}

    time_code = Usd.TimeCode.Default()

    def _ensure_link(link_key: str, display_name: str) -> Dict[str, Any]:
        if link_key not in links_acc:
            links_acc[link_key] = {
                "link_name": display_name,
                "geoms": [],
            }
        return links_acc[link_key]

    # Expand instance proxies so referenced asset meshes are visited (Franka URDF path does not need this).
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        if not prim.IsValid() or not prim.IsActive():
            continue
        if not _usd_prim_is_visual_for_sync(prim):
            continue
        if not (
            prim.IsA(UsdGeom.Mesh)
            or prim.IsA(UsdGeom.Cube)
            or prim.IsA(UsdGeom.Sphere)
            or prim.IsA(UsdGeom.Cylinder)
        ):
            continue

        link_xform = _usd_resolve_link_xform_prim(prim)
        link_key = str(link_xform.GetPath())
        display_name = str(link_xform.GetName()) or link_key

        mesh_to_world = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(time_code)
        link_to_world = UsdGeom.Xformable(link_xform).ComputeLocalToWorldTransform(
            time_code
        )
        mesh_to_link = mesh_to_world * link_to_world.GetInverse()

        bucket = _ensure_link(link_key, display_name)
        rgba = _usd_rgba_for_geom_prim(
            prim, time_code, mesh_material_map, os.fspath(usd_path)
        )

        if prim.IsA(UsdGeom.Mesh):
            usd_mesh = UsdGeom.Mesh(prim)
            pts = usd_mesh.GetPointsAttr().Get(time_code)
            fvi = usd_mesh.GetFaceVertexIndicesAttr().Get(time_code)
            fvc = usd_mesh.GetFaceVertexCountsAttr().Get(time_code)
            if not pts or fvi is None or fvc is None:
                continue
            tri_idx, _ = _triangulate_usd_face_indices(fvi, fvc)
            if not tri_idx:
                continue
            vertices: List[float] = []
            for p in pts:
                vertices.extend([float(p[0]), float(p[1]), float(p[2])])
            ip, iq = _mat4d_to_pos_quat_wxyz(mesh_to_link)
            bucket["geoms"].append(
                {
                    "geom_idx": len(bucket["geoms"]),
                    "vertices": vertices,
                    "faces": tri_idx,
                    "init_pos": ip,
                    "init_quat": iq,
                    "color": rgba,
                }
            )
            continue

        if prim.IsA(UsdGeom.Cube):
            cube = UsdGeom.Cube(prim)
            sz = cube.GetSizeAttr().Get(time_code)
            h = float(sz) * 0.5 if sz is not None else 0.5
            v, f = _box_vertices_faces(h, h, h)
            ip, iq = _mat4d_to_pos_quat_wxyz(mesh_to_link)
            bucket["geoms"].append(
                {
                    "geom_idx": len(bucket["geoms"]),
                    "vertices": v,
                    "faces": f,
                    "init_pos": ip,
                    "init_quat": iq,
                    "color": rgba,
                }
            )
            continue

        if prim.IsA(UsdGeom.Sphere):
            sp = UsdGeom.Sphere(prim)
            r_attr = sp.GetRadiusAttr().Get(time_code)
            r = float(r_attr) if r_attr is not None else 0.5
            v, f = _sphere_vertices_faces(r, n_div=2)
            ip, iq = _mat4d_to_pos_quat_wxyz(mesh_to_link)
            bucket["geoms"].append(
                {
                    "geom_idx": len(bucket["geoms"]),
                    "vertices": v,
                    "faces": f,
                    "init_pos": ip,
                    "init_quat": iq,
                    "color": rgba,
                }
            )
            continue

        if prim.IsA(UsdGeom.Cylinder):
            cyl = UsdGeom.Cylinder(prim)
            rad = cyl.GetRadiusAttr().Get(time_code)
            hgt = cyl.GetHeightAttr().Get(time_code)
            r = float(rad) if rad is not None else 0.5
            hh = float(hgt) * 0.5 if hgt is not None else 0.5
            v, f = _cylinder_vertices_faces(r, hh)
            ip, iq = _mat4d_to_pos_quat_wxyz(mesh_to_link)
            bucket["geoms"].append(
                {
                    "geom_idx": len(bucket["geoms"]),
                    "vertices": v,
                    "faces": f,
                    "init_pos": ip,
                    "init_quat": iq,
                    "color": rgba,
                }
            )

    seq = 0
    for _k, blk in links_acc.items():
        geoms = blk.get("geoms") or []
        if not geoms:
            continue
        mesh_data["links"].append(
            {
                "link_idx": seq,
                "link_idx_local": -1 if seq == 0 else seq - 1,
                "link_name": blk["link_name"],
                "geoms": geoms,
            }
        )
        seq += 1

    return mesh_data


# (usd_path_abspath, mtime) -> body label list; same order as NewtonBackendBody._link_names for that USD.
_newton_usd_link_names_cache: Dict[str, Tuple[float, List[str]]] = {}


def newton_usd_link_names_for_unity(usd_path: str) -> Optional[List[str]]:
    """
    Build a minimal Newton ``ModelBuilder`` (same USD path + defaults as
    :meth:`unisis.engine.newton_engine.NewtonEngine.create_entity` for ``type=="usd"``),
    finalize, and return ``model.body_label`` for **only** the articulation added by ``add_usd``.
    This matches the link order used by :class:`~unisis.engine.data.collectors.mesh_newton.NewtonMeshCollector` and
    :class:`~unisis.engine.data.collectors.state_newton.NewtonStateCollector`, so Genesis USD can emit
    the **same** ``link_idx`` / ``link_idx_local`` protocol as Newton without changing Unity.
    """
    path = os.path.abspath(os.fspath(usd_path))
    if not os.path.isfile(path):
        return None
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return None
    hit = _newton_usd_link_names_cache.get(path)
    if hit is not None and hit[0] == mtime:
        return list(hit[1])

    try:
        import newton
        import warp as wp
        from newton.solvers import SolverMuJoCo
    except ImportError:
        return None

    try:
        b = newton.ModelBuilder()
        SolverMuJoCo.register_custom_attributes(b)
        b.default_joint_cfg = newton.ModelBuilder.JointDofConfig(
            armature=0.1,
            limit_ke=1.0e2,
            limit_kd=1.0e0,
        )
        b.default_shape_cfg.ke = 5.0e4
        b.default_shape_cfg.kd = 5.0e2
        b.default_shape_cfg.kf = 1.0e3
        b.default_shape_cfg.mu = 0.75
        # Identity pose (matches empty entity_config base pose in Newton).
        xf = wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat(0.0, 0.0, 0.0, 1.0))
        start_b = int(b.body_count)
        b.add_usd(
            path,
            xform=xf,
            collapse_fixed_joints=False,
            enable_self_collisions=False,
            joint_ordering="dfs",
            hide_collision_shapes=True,
        )
        b.approximate_meshes("convex_hull")
        end_b = int(b.body_count)
        model = b.finalize()
        labels = [str(x) for x in model.body_label]
        out = labels[start_b:end_b] if 0 <= start_b < end_b <= len(labels) else labels
        _newton_usd_link_names_cache[path] = (mtime, list(out))
        return list(out)
    except Exception as exc:
        logger.warning("newton_usd_link_names_for_unity(%s): %s", path, exc)
        return None
