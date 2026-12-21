"""
Resolve MJCF <material texture="..."> paths for Unity mesh export.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Tuple

_MESH_INDEX_CACHE: Dict[str, Tuple[float, Dict[str, str]]] = {}
_LINK_INDEX_CACHE: Dict[str, Tuple[float, Dict[str, List[Optional[str]]]]] = {}
_LINK_MAT_INDEX_CACHE: Dict[str, Tuple[float, Dict[str, List[Optional[str]]]]] = {}
_MAT_TYPE_INDEX_CACHE: Dict[str, Tuple[float, Dict[str, str]]] = {}


def _resolve_mjcf_path(morph, project_root: str) -> Optional[str]:
    if type(morph).__name__ != "MJCF":
        return None
    raw = getattr(morph, "file", None)
    if not raw:
        return None
    path = os.fspath(raw)
    if os.path.isabs(path) and os.path.isfile(path):
        return os.path.abspath(path)
    for candidate in (
        path,
        os.path.join(project_root, path),
    ):
        if os.path.isfile(candidate):
            return os.path.abspath(candidate)
    return None


def _mjcf_mtime(path: str) -> float:
    try:
        return os.stat(path).st_mtime_ns
    except OSError:
        return 0.0


_XML_CACHE: Dict[str, Tuple[float, Optional[ET.Element]]] = {}


def _load_mjcf_root(mjcf_path: str) -> Optional[ET.Element]:
    mtime = _mjcf_mtime(mjcf_path)
    cached = _XML_CACHE.get(mjcf_path)
    if cached and cached[0] == mtime:
        return cached[1]
    try:
        root = ET.parse(mjcf_path).getroot()
    except (ET.ParseError, OSError):
        root = None
    _XML_CACHE[mjcf_path] = (mtime, root)
    return root


def _compiler_search_dirs(
    root: Optional[ET.Element], mjcf_dir: str, kind: str = "texture"
) -> List[str]:
    dirs = [mjcf_dir]
    if root is not None:
        comp = root.find("compiler")
        if comp is not None:
            attrs = (
                ("texturedir", "assetdir")
                if kind == "texture"
                else ("meshdir", "assetdir")
            )
            for attr in attrs:
                val = comp.get(attr)
                if not val:
                    continue
                cand = val if os.path.isabs(val) else os.path.normpath(os.path.join(mjcf_dir, val))
                if cand not in dirs:
                    dirs.insert(0, cand)
    return dirs


def _resolve_asset_path(
    mjcf_dir: str, file_attr: str, search_dirs: Optional[List[str]] = None
) -> Optional[str]:
    if not file_attr or file_attr.strip().lower() == "builtin":
        return None
    if os.path.isabs(file_attr):
        path = os.path.normpath(file_attr)
        return path if os.path.isfile(path) else None
    for base in search_dirs or [mjcf_dir]:
        path = os.path.normpath(os.path.join(base, file_attr))
        if os.path.isfile(path):
            return path
    return None


def _class_default_material(
    default_elem: Optional[ET.Element], class_name: str
) -> Optional[str]:
    if default_elem is None or not class_name:
        return None
    for child in default_elem.findall("default"):
        if child.get("class") == class_name:
            geom = child.find("geom")
            if geom is not None:
                mat = geom.get("material")
                if mat:
                    return mat
    return None


def _geom_material_name(
    geom: ET.Element, default_elem: Optional[ET.Element]
) -> Optional[str]:
    mat_name = geom.get("material")
    if mat_name:
        return mat_name
    return _class_default_material(default_elem, geom.get("class") or "")


def _is_visual_geom(geom: ET.Element) -> bool:
    group = geom.get("group")
    if group is not None:
        try:
            return int(group) == 1
        except ValueError:
            pass
    cls = (geom.get("class") or "").lower()
    if "collision" in cls:
        return False
    if geom.get("contype") == "0" and geom.get("conaffinity") == "0":
        return True
    return group is None and "collision" not in cls


def _parse_material_texture_map(
    root: ET.Element, mjcf_dir: str
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Return (material -> texture abs path, material -> texture type e.g. cube/2d)."""
    texture_files: Dict[str, str] = {}
    texture_types: Dict[str, str] = {}
    material_texture: Dict[str, str] = {}
    material_tex_type: Dict[str, str] = {}
    tex_dirs = _compiler_search_dirs(root, mjcf_dir, "texture")
    for asset in root.iter("asset"):
        for tex in asset.findall("texture"):
            tex_name = tex.get("name")
            file_attr = tex.get("file")
            if not tex_name:
                continue
            tex_type = (tex.get("type") or "2d").strip().lower()
            texture_types[tex_name] = tex_type
            if not file_attr:
                continue
            resolved = _resolve_asset_path(mjcf_dir, file_attr, search_dirs=tex_dirs)
            if resolved:
                texture_files[tex_name] = resolved
        for mat in asset.findall("material"):
            mat_name = mat.get("name")
            tex_name = mat.get("texture")
            if mat_name and tex_name and tex_name in texture_files:
                material_texture[mat_name] = texture_files[tex_name]
                material_tex_type[mat_name] = texture_types.get(tex_name, "2d")
    return material_texture, material_tex_type


def get_mjcf_material_texture_types(mjcf_path: str) -> Dict[str, str]:
    mtime = _mjcf_mtime(mjcf_path)
    cached = _MAT_TYPE_INDEX_CACHE.get(mjcf_path)
    if cached and cached[0] == mtime:
        return cached[1]
    mjcf_dir = os.path.dirname(os.path.abspath(mjcf_path))
    try:
        root = ET.parse(mjcf_path).getroot()
    except (ET.ParseError, OSError):
        return {}
    _, material_tex_type = _parse_material_texture_map(root, mjcf_dir)
    _MAT_TYPE_INDEX_CACHE[mjcf_path] = (mtime, material_tex_type)
    return material_tex_type


def _build_link_visual_material_lists(mjcf_path: str) -> Dict[str, List[Optional[str]]]:
    try:
        root = ET.parse(mjcf_path).getroot()
    except (ET.ParseError, OSError):
        return {}

    default_elem = root.find("default")
    out: Dict[str, List[Optional[str]]] = {}

    def walk(body: ET.Element) -> None:
        name = body.get("name") or ""
        mats: List[Optional[str]] = []
        for geom in body.findall("geom"):
            if not _is_visual_geom(geom):
                continue
            mats.append(_geom_material_name(geom, default_elem))
        if name and mats:
            out[name] = mats
        for child in body.findall("body"):
            walk(child)

    worldbody = root.find("worldbody")
    if worldbody is not None:
        for body in worldbody.findall("body"):
            walk(body)
    return out


def get_mjcf_link_visual_materials(mjcf_path: str) -> Dict[str, List[Optional[str]]]:
    mtime = _mjcf_mtime(mjcf_path)
    cached = _LINK_MAT_INDEX_CACHE.get(mjcf_path)
    if cached and cached[0] == mtime:
        return cached[1]
    index = _build_link_visual_material_lists(mjcf_path)
    _LINK_MAT_INDEX_CACHE[mjcf_path] = (mtime, index)
    return index


def _material_name_for_vgeom(mjcf_path: str, vis_geom, link: Any) -> Optional[str]:
    mesh_path = None
    vmesh = getattr(vis_geom, "vmesh", None)
    if vmesh is not None and getattr(vmesh, "metadata", None):
        mesh_path = vmesh.metadata.get("mesh_path")

    if mesh_path:
        root = _load_mjcf_root(mjcf_path)
        if root is not None:
            default_elem = root.find("default")
            mjcf_dir = os.path.dirname(os.path.abspath(mjcf_path))
            mesh_dirs = _compiler_search_dirs(root, mjcf_dir, "mesh")
            candidates = {
                mesh_path.replace("\\", "/"),
                os.path.basename(mesh_path),
                os.path.splitext(os.path.basename(mesh_path))[0],
            }
            mesh_asset_names: Dict[str, str] = {}
            for asset in root.iter("asset"):
                for mesh in asset.findall("mesh"):
                    mesh_name = mesh.get("name")
                    file_attr = mesh.get("file")
                    if not mesh_name or not file_attr:
                        continue
                    resolved = _resolve_asset_path(mjcf_dir, file_attr, search_dirs=mesh_dirs)
                    if resolved:
                        rel = os.path.relpath(resolved, mjcf_dir).replace("\\", "/")
                        mesh_asset_names[rel] = mesh_name
                        mesh_asset_names[os.path.basename(resolved)] = mesh_name
                        mesh_asset_names[mesh_name] = mesh_name
            mesh_key = None
            for key in candidates:
                if key in mesh_asset_names:
                    mesh_key = mesh_asset_names[key]
                    break
            if mesh_key:
                for body in root.iter("body"):
                    for geom in body.findall("geom"):
                        if geom.get("mesh") == mesh_key:
                            return _geom_material_name(geom, default_elem)

    link_name = getattr(link, "name", None)
    if link_name:
        vgeoms = list(getattr(link, "vgeoms", None) or [])
        try:
            local_idx = vgeoms.index(vis_geom)
        except ValueError:
            local_idx = -1
        if local_idx >= 0:
            mat_list = get_mjcf_link_visual_materials(mjcf_path).get(str(link_name))
            if mat_list and local_idx < len(mat_list):
                return mat_list[local_idx]
    return None


def mjcf_geom_uses_cube_texture(morph, vis_geom, link: Any, project_root: str) -> bool:
    mjcf_path = _resolve_mjcf_path(morph, project_root)
    if not mjcf_path:
        return False
    mat_name = _material_name_for_vgeom(mjcf_path, vis_geom, link)
    if not mat_name:
        return False
    tex_types = get_mjcf_material_texture_types(mjcf_path)
    return tex_types.get(mat_name, "2d") == "cube"


def _build_mesh_texture_index(mjcf_path: str) -> Dict[str, str]:
    """Map mesh asset keys -> texture abs path."""
    mjcf_dir = os.path.dirname(os.path.abspath(mjcf_path))
    try:
        root = ET.parse(mjcf_path).getroot()
    except (ET.ParseError, OSError):
        return {}

    default_elem = root.find("default")
    material_texture, _ = _parse_material_texture_map(root, mjcf_dir)

    mesh_dirs = _compiler_search_dirs(root, mjcf_dir, "mesh")
    mesh_asset_file: Dict[str, str] = {}
    for asset in root.iter("asset"):
        for mesh in asset.findall("mesh"):
            mesh_name = mesh.get("name")
            file_attr = mesh.get("file")
            if not mesh_name or not file_attr:
                continue
            resolved = _resolve_asset_path(mjcf_dir, file_attr, search_dirs=mesh_dirs)
            if resolved:
                mesh_asset_file[mesh_name] = resolved

    mesh_to_texture: Dict[str, str] = {}

    def _record(mesh_key: Optional[str], texture_abs: str) -> None:
        if not mesh_key or not texture_abs:
            return
        mesh_to_texture[mesh_key] = texture_abs
        file_path = mesh_asset_file.get(mesh_key)
        if file_path:
            rel = os.path.relpath(file_path, mjcf_dir).replace("\\", "/")
            mesh_to_texture[rel] = texture_abs
            mesh_to_texture[os.path.basename(file_path)] = texture_abs
            stem = os.path.splitext(os.path.basename(file_path))[0]
            mesh_to_texture[stem] = texture_abs

    for body in root.iter("body"):
        for geom in body.findall("geom"):
            mesh_name = geom.get("mesh")
            if not mesh_name:
                continue
            mat_name = _geom_material_name(geom, default_elem)
            if not mat_name:
                continue
            texture_abs = material_texture.get(mat_name)
            if texture_abs:
                _record(mesh_name, texture_abs)

    return mesh_to_texture


def _build_link_visual_texture_lists(mjcf_path: str) -> Dict[str, List[Optional[str]]]:
    """Per MJCF body name: visual geoms in order -> texture abs path (or None)."""
    mjcf_dir = os.path.dirname(os.path.abspath(mjcf_path))
    try:
        root = ET.parse(mjcf_path).getroot()
    except (ET.ParseError, OSError):
        return {}

    default_elem = root.find("default")
    material_texture, _ = _parse_material_texture_map(root, mjcf_dir)
    out: Dict[str, List[Optional[str]]] = {}

    def walk(body: ET.Element) -> None:
        name = body.get("name") or ""
        visuals: List[Optional[str]] = []
        for geom in body.findall("geom"):
            if not _is_visual_geom(geom):
                continue
            mat_name = _geom_material_name(geom, default_elem)
            tex = material_texture.get(mat_name) if mat_name else None
            visuals.append(tex)
        if name and visuals:
            out[name] = visuals
        for child in body.findall("body"):
            walk(child)

    worldbody = root.find("worldbody")
    if worldbody is not None:
        for body in worldbody.findall("body"):
            walk(body)
    return out


def get_mjcf_mesh_texture_index(mjcf_path: str) -> Dict[str, str]:
    mtime = _mjcf_mtime(mjcf_path)
    cached = _MESH_INDEX_CACHE.get(mjcf_path)
    if cached and cached[0] == mtime:
        return cached[1]
    index = _build_mesh_texture_index(mjcf_path)
    _MESH_INDEX_CACHE[mjcf_path] = (mtime, index)
    return index


def get_mjcf_link_visual_textures(mjcf_path: str) -> Dict[str, List[Optional[str]]]:
    mtime = _mjcf_mtime(mjcf_path)
    cached = _LINK_INDEX_CACHE.get(mjcf_path)
    if cached and cached[0] == mtime:
        return cached[1]
    index = _build_link_visual_texture_lists(mjcf_path)
    _LINK_INDEX_CACHE[mjcf_path] = (mtime, index)
    return index


def mjcf_texture_fingerprint_tokens(mjcf_path: str) -> list[str]:
    tokens: list[str] = []
    seen: set[str] = set()
    for abs_path in get_mjcf_mesh_texture_index(mjcf_path).values():
        if abs_path in seen:
            continue
        seen.add(abs_path)
        try:
            st = os.stat(abs_path)
            tokens.append(f"{abs_path}:{st.st_mtime_ns}:{st.st_size}")
        except OSError:
            tokens.append(abs_path)
    return sorted(tokens)


def _rel_texture_path(abs_tex: str, project_root: str) -> str:
    return os.path.relpath(abs_tex, project_root).replace("\\", "/")


def lookup_mjcf_geom_texture(
    morph,
    vis_geom,
    link: Any,
    project_root: str,
) -> Optional[str]:
    mjcf_path = _resolve_mjcf_path(morph, project_root)
    if not mjcf_path:
        return None

    mesh_path = None
    vmesh = getattr(vis_geom, "vmesh", None)
    if vmesh is not None and getattr(vmesh, "metadata", None):
        mesh_path = vmesh.metadata.get("mesh_path")

    if mesh_path:
        index = get_mjcf_mesh_texture_index(mjcf_path)
        candidates = [
            mesh_path.replace("\\", "/"),
            os.path.basename(mesh_path),
            os.path.splitext(os.path.basename(mesh_path))[0],
        ]
        for key in candidates:
            abs_tex = index.get(key)
            if abs_tex and os.path.isfile(abs_tex):
                return _rel_texture_path(abs_tex, project_root)

    link_name = getattr(link, "name", None)
    if link_name:
        vgeoms = list(getattr(link, "vgeoms", None) or [])
        try:
            local_idx = vgeoms.index(vis_geom)
        except ValueError:
            local_idx = -1
        if local_idx >= 0:
            link_lists = get_mjcf_link_visual_textures(mjcf_path)
            tex_list = link_lists.get(str(link_name))
            if tex_list and local_idx < len(tex_list):
                abs_tex = tex_list[local_idx]
                if abs_tex and os.path.isfile(abs_tex):
                    return _rel_texture_path(abs_tex, project_root)
    return None
