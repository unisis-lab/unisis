"""Config parsing, surface/material builders, viewer guard, and exception helpers for Genesis."""

import hashlib
import logging
import math
import os
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

from unisis.engine.geometry import (
    parse_entity_density as _parse_entity_density,
)
from unisis.engine.geometry import (
    parse_entity_friction as _parse_entity_friction,
)
from unisis.engine.geometry import (
    parse_entity_gravity_compensation as _parse_entity_gravity_compensation,
)
from unisis.engine.geometry import (
    parse_entity_mass as _parse_entity_mass,
)

logger = logging.getLogger(__name__)


def _genesis_backend_errors(
    *extra: type[BaseException],
) -> tuple[type[BaseException], ...]:
    """Return Genesis query exception types, including GenesisException when loaded."""
    errors: list[type[BaseException]] = [
        AttributeError,
        IndexError,
        RuntimeError,
        TypeError,
        ValueError,
        *extra,
    ]
    genesis_mod = sys.modules.get("genesis")
    genesis_exc = getattr(genesis_mod, "GenesisException", None)
    if isinstance(genesis_exc, type) and issubclass(genesis_exc, BaseException):
        errors.append(genesis_exc)
    return tuple(errors)


def _guard_viewer_keybinds() -> None:
    """Keep a stray viewer shortcut from killing the process."""
    try:
        from genesis.ext.pyrender.viewer import Viewer
    except Exception:
        return
    if getattr(Viewer, "_unisis_keybind_guard", False):
        return

    original_message = Viewer.set_message_text
    original_keybind = Viewer._call_keybind_callback

    def set_message_text(self, text: str):
        try:
            return original_message(self, text)
        except Exception:
            return None

    def _call_keybind_callback(self, symbol, modifiers, action):
        try:
            return original_keybind(self, symbol, modifiers, action)
        except Exception as exc:
            logger.debug(f"[viewer] ignored keybind error: {exc}")
            return None

    Viewer.set_message_text = set_message_text
    Viewer._call_keybind_callback = _call_keybind_callback
    Viewer._unisis_keybind_guard = True


def _normalize_mesh_scale(value: Any) -> Union[float, Tuple[float, float, float]]:
    """
    Parse ``scale`` for mesh entities from YAML/config.

    Accepts a uniform scalar or per-axis ``[sx, sy, sz]`` (or length-1 sequence).
    """
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, (list, tuple)):
        n = len(value)
        if n == 1:
            return float(value[0])
        if n == 3:
            return (float(value[0]), float(value[1]), float(value[2]))
        raise ValueError(
            "mesh scale must be a number or a sequence of 1 or 3 floats, "
            f"got length {n}"
        )
    raise TypeError(
        f"mesh scale must be a number or sequence, got {type(value).__name__}"
    )


def _apply_yaml_fixed_prop(
    entity_type: str, entity_config: dict, morph_kwargs: dict
) -> None:
    """
    Scene YAML ``fixed`` -> Genesis morph ``fixed`` (weld world pose). Does not change
    ``collision`` / ``visualization`` (use separate YAML keys). Skipped for ``plane``,
    ``mjcf``, ``urdf`` (robots use ``fixed`` / ``use_fixed_base`` on URDF morph only).
    """
    if entity_type in ("plane", "mjcf", "urdf"):
        return
    if entity_type not in ("mesh", "box", "sphere", "cylinder", "usd"):
        return
    if entity_config.get("fixed") is None and entity_config.get("kinematic") is None:
        return
    morph_kwargs["fixed"] = bool(entity_config.get("fixed", False)) or bool(
        entity_config.get("kinematic", False)
    )


def _plane_size_from_entity_config(entity_config: dict) -> tuple[float, float] | None:
    """YAML ``size`` or ``plane_size`` -> Genesis ``plane_size`` (width, length) in meters."""
    raw = entity_config.get("plane_size")
    if raw is None:
        raw = entity_config.get("size")
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)):
        if len(raw) >= 2:
            return (float(raw[0]), float(raw[1]))
        if len(raw) >= 1:
            s = float(raw[0])
            return (s, s)
        return None
    s = float(raw)
    return (s, s)


def _apply_robot_adapter_defaults(backend_entity: Any, entity_config: dict) -> None:
    """
    Extract robot_adapter_kwargs.default_qpos for application after add_entity.
    Genesis morphs reject these adapter-only keys.
    """
    rk = entity_config.get("robot_adapter_kwargs")
    if not isinstance(rk, dict):
        return
    dq = rk.get("default_qpos")
    if dq is None:
        return
    arr = np.asarray(dq, dtype=np.float64).flatten()
    if arr.size == 0:
        return
    n_dofs = getattr(backend_entity, "n_dofs", None)
    if n_dofs is None or int(n_dofs) <= 0:
        return
    n_dofs = int(n_dofs)
    if arr.size < n_dofs:
        logger.debug(
            f"[GenesisEngine] robot_adapter_kwargs.default_qpos length {arr.size} < n_dofs={n_dofs}, skip"
        )
        return
    positions = arr[:n_dofs]
    dofs_idx = list(range(n_dofs))
    try:
        if hasattr(backend_entity, "set_dofs_position"):
            backend_entity.set_dofs_position(positions, dofs_idx)
        else:
            logger.debug("[GenesisEngine] default_qpos: backend entity has no set_dofs_position")
    except Exception as e:
        logger.debug(f"[GenesisEngine] default_qpos apply failed: {e}")


def _normalize_surface_color(value: Any) -> Optional[Tuple[float, float, float]]:
    """
    Parse entity ``surface_color`` from YAML/config.

    Returns ``None`` when the key is absent, null, or invalid so Genesis can keep
    embedded GLB/GLTF PBR materials (a preset solid color would override them).
    """
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    try:
        return (float(value[0]), float(value[1]), float(value[2]))
    except (TypeError, ValueError):
        return None


_SURFACE_TEXTURE_SPECS = {
    "surface_texture": ("diffuse_texture", "srgb"),
    "surface_normal_texture": ("normal_texture", "linear"),
    "surface_roughness_texture": ("roughness_texture", "linear"),
    "surface_specular_texture": ("specular_texture", "linear"),
}


def _create_textured_box_mesh(size: Any) -> Any:
    """Create a box mesh with per-face UV coordinates for Genesis textures."""
    import trimesh

    extents = np.asarray(size, dtype=np.float64)
    if (
        extents.shape != (3,)
        or not np.all(np.isfinite(extents))
        or np.any(extents <= 0)
    ):
        raise ValueError(
            f"box size must contain 3 positive finite values, got {size!r}"
        )

    box = trimesh.creation.box(extents=extents)
    triangle_vertices = np.asarray(box.vertices)[np.asarray(box.faces)]
    vertices = triangle_vertices.reshape(-1, 3)
    faces = np.arange(len(vertices), dtype=np.int64).reshape(-1, 3)

    # Each face uses the complete texture. Vertices are intentionally duplicated at
    # face boundaries so every side can have an independent UV orientation.
    uvs = np.empty((len(vertices), 2), dtype=np.float64)
    for face_index, normal in enumerate(np.asarray(box.face_normals)):
        axis = int(np.argmax(np.abs(normal)))
        texture_axes = tuple(index for index in range(3) if index != axis)
        face_vertices = triangle_vertices[face_index]
        face_uvs = (face_vertices[:, texture_axes] / extents[list(texture_axes)]) + 0.5
        uvs[face_index * 3 : (face_index + 1) * 3] = face_uvs

    visual = trimesh.visual.TextureVisuals(uv=uvs)
    return trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        visual=visual,
        process=False,
    )


def _surface_from_entity_config(
    gs: Any,
    entity_config: dict,
    surface_color: Optional[Tuple[float, float, float]],
) -> Any:
    """Build the optional Genesis surface configured by scene YAML fields."""
    texture_kwargs = {}
    for field, (surface_field, encoding) in _SURFACE_TEXTURE_SPECS.items():
        path = entity_config.get(field)
        if path is not None:
            texture_kwargs[surface_field] = gs.textures.ImageTexture(
                image_path=str(path),
                encoding=encoding,
            )
    if texture_kwargs:
        return gs.surfaces.Plastic(**texture_kwargs)
    if surface_color is not None:
        return gs.surfaces.Default(color=tuple(surface_color))
    return None


_RIGID_MATERIAL_PARAMS = (
    "sdf_cell_size",
    "sdf_min_res",
    "sdf_max_res",
)


def _primitive_volume(entity_config: dict) -> Optional[float]:
    """Compute exact geometric volume for box/sphere/cylinder primitive configs."""
    et = str(entity_config.get("type", "")).lower()
    if et == "box":
        size = entity_config.get("size", [1.0, 1.0, 1.0])
        return abs(float(size[0]) * float(size[1]) * float(size[2]))
    if et == "sphere":
        r = abs(float(entity_config.get("radius", 0.5)))
        return (4.0 / 3.0) * math.pi * (r**3)
    if et == "cylinder":
        r = abs(float(entity_config.get("radius", 0.5)))
        h = abs(float(entity_config.get("height", 1.0)))
        return math.pi * r * r * h
    return None


def _collect_rigid_material_kwargs(entity_config: dict) -> Tuple[Dict[str, Any], bool]:
    """Collect Unisis YAML fields that map to ``gs.materials.Rigid`` kwargs."""
    material_cfg = entity_config.get("material")
    if not isinstance(material_cfg, dict):
        material_cfg = {}

    material_type = material_cfg.get("type")
    material_requested = (
        str(material_type).lower() == "rigid" if material_type else False
    )
    material_kw: Dict[str, Any] = {}

    custom_mass = _parse_entity_mass(entity_config)
    custom_rho = _parse_entity_density(entity_config)
    if custom_mass is not None:
        vol = _primitive_volume(entity_config)
        if vol is not None and vol > 0.0:
            material_kw["rho"] = custom_mass / vol
            material_requested = True
        else:
            logger.warning(
                "Genesis backend expects 'density'/'rho' rather than 'mass' for entity type %r",
                entity_config.get("type"),
            )
    elif custom_rho is not None:
        material_kw["rho"] = custom_rho
        material_requested = True

    mu, mu_torsional, mu_rolling = _parse_entity_friction(entity_config)
    if mu is not None:
        clamped_mu = min(max(mu, 0.01), 5.0)
        if clamped_mu != mu:
            logger.warning(
                "Genesis Rigid friction supports [0.01, 5.0]; clamping %s to %s",
                mu,
                clamped_mu,
            )
        material_kw["friction"] = clamped_mu
        material_requested = True
    if mu_torsional is not None:
        material_kw["friction_torsional"] = mu_torsional
        material_requested = True
    if mu_rolling is not None:
        material_kw["friction_rolling"] = mu_rolling
        material_requested = True

    gravity_compensation = _parse_entity_gravity_compensation(entity_config)
    if gravity_compensation is not None:
        material_kw["gravity_compensation"] = gravity_compensation
        material_requested = True

    for key in _RIGID_MATERIAL_PARAMS:
        value = material_cfg.get(key)
        if entity_config.get(key) is not None:
            value = entity_config[key]
        if value is None:
            continue
        material_kw[key] = int(value) if key.endswith("_res") else float(value)
        material_requested = True

    return material_kw, material_requested


def _prepare_fixed_mjcf_for_genesis(file_path: str) -> str:
    """Strip root/free joints from an MJCF file when loaded with ``fixed=True`` or ``kinematic=True``."""
    src = Path(file_path).resolve()
    tree = ET.parse(src)
    root = tree.getroot()
    wb = root.find("worldbody")
    if wb is None:
        return file_path

    to_remove: list[tuple[ET.Element, ET.Element]] = []
    for parent in wb.iter():
        for child in list(parent):
            if child.tag == "freejoint" or (
                child.tag == "joint" and child.get("type") == "free"
            ):
                to_remove.append((parent, child))
    if not to_remove:
        return file_path

    for parent, child in to_remove:
        parent.remove(child)

    src_dir = src.parent
    compiler = root.find("compiler")
    dir_map: dict[str, Path] = {}
    if compiler is not None:
        for attr in ("assetdir", "meshdir", "texturedir"):
            raw_dir = compiler.get(attr)
            if raw_dir:
                p = Path(raw_dir)
                resolved_dir = p if p.is_absolute() else (src_dir / p).resolve()
                compiler.set(attr, str(resolved_dir))
                dir_map[attr] = resolved_dir

    for el in root.iter():
        if el.tag not in ("mesh", "texture", "hfield", "include"):
            continue
        raw_file = el.get("file")
        if not raw_file or os.path.isabs(raw_file):
            continue
        if el.tag == "mesh" and "meshdir" in dir_map:
            continue
        if el.tag == "texture" and "texturedir" in dir_map:
            continue
        if el.tag in ("mesh", "texture", "hfield") and "assetdir" in dir_map:
            continue
        el.set("file", str((src_dir / raw_file).resolve()))

    stat = src.stat()
    key = hashlib.sha1(
        f"{src}:{stat.st_mtime_ns}:{stat.st_size}".encode("utf-8")
    ).hexdigest()[:16]
    cache_dir = Path(tempfile.gettempdir()) / "unisis_genesis_fixed_mjcf"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"{src.stem}_{key}.xml"
    tree.write(out_path, encoding="utf-8", xml_declaration=True)
    return str(out_path)


def _is_robot_entity(entity: Any) -> bool:
    cfg = getattr(entity, "config", None) or {}
    return bool(cfg.get("robot", False))
