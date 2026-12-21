"""Shared pose conversions, UV generation, and primitive triangulation helpers."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple


def euler_degrees_to_quat_wxyz(
    euler: Sequence[float],
) -> Tuple[float, float, float, float]:
    """Convert extrinsic XYZ (equivalently intrinsic ZYX) Euler angles in degrees to quaternion ``(w, x, y, z)``."""
    rx, ry, rz = [math.radians(float(x)) for x in list(euler)[:3]]
    return rpy_radians_to_quat_wxyz((rx, ry, rz))


def rpy_radians_to_quat_wxyz(
    rpy: Sequence[float],
) -> Tuple[float, float, float, float]:
    """Convert extrinsic XYZ (equivalently intrinsic ZYX) (roll, pitch, yaw) radians to quaternion ``(w, x, y, z)``."""
    vals = [float(x) for x in list(rpy)[:3]]
    while len(vals) < 3:
        vals.append(0.0)
    rx, ry, rz = vals
    cx, sx = math.cos(rx * 0.5), math.sin(rx * 0.5)
    cy, sy = math.cos(ry * 0.5), math.sin(ry * 0.5)
    cz, sz = math.cos(rz * 0.5), math.sin(rz * 0.5)
    w = cz * cy * cx + sz * sy * sx
    x = cz * cy * sx - sz * sy * cx
    y = sz * cy * sx + cz * sy * cx
    z = sz * cy * cx - cz * sy * sx
    return (float(w), float(x), float(y), float(z))


def entity_pose_pos_quat_wxyz(cfg: Dict[str, Any]) -> Tuple[List[float], List[float]]:
    """Extract normalized ``(pos[3], quat[4] wxyz)`` from an entity config mapping."""
    pos_raw = cfg.get("position") or [0.0, 0.0, 0.0]
    pos = [float(x) for x in list(pos_raw)[:3]]
    while len(pos) < 3:
        pos.append(0.0)
    if cfg.get("euler") is not None:
        eu = [float(x) for x in list(cfg["euler"])[:3]]
        while len(eu) < 3:
            eu.append(0.0)
        return pos, list(euler_degrees_to_quat_wxyz(eu))
    rot_raw = cfg.get("rotation") or [1.0, 0.0, 0.0, 0.0]
    quat = [float(x) for x in list(rot_raw)[:4]]
    while len(quat) < 4:
        quat.append(1.0 if len(quat) == 0 else 0.0)
    return pos, quat


def has_non_origin_pose(cfg: Dict[str, Any]) -> bool:
    """Return True if entity config specifies non-zero translation or non-identity orientation."""
    pos, quat = entity_pose_pos_quat_wxyz(cfg)
    if any(abs(v) > 1e-9 for v in pos):
        return True
    if abs(quat[0] - 1.0) > 1e-9 or any(abs(v) > 1e-9 for v in quat[1:]):
        return True
    return False


def auto_uv_planar(
    vertices: List[float], axis_u: int = 0, axis_v: int = 1
) -> Optional[List[float]]:
    """Planar UVs from vertex bounds on ``(axis_u, axis_v)`` for flat xyz vertices."""
    if not vertices or len(vertices) < 6:
        return None
    axes = [vertices[0::3], vertices[1::3], vertices[2::3]]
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
        out.extend([(float(u_list[i]) - umin) / du, (float(v_list[i]) - vmin) / dv])
    return out


def auto_uv_cylindrical(vertices: List[float]) -> Optional[List[float]]:
    """Cylindrical UVs around Z for flat xyz vertices."""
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


def box_vertices_faces_uvs(
    hx: float, hy: float, hz: float
) -> Tuple[List[float], List[int], List[float]]:
    """Box half-extents -> 24 vertices (4 per face), 12 triangles, and per-face UVs."""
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
        for u, v in ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)):
            uvs_out.extend([float(u), 1.0 - float(v)])
        faces_out.extend([base, base + 1, base + 2, base, base + 2, base + 3])

    _append_face_quad((-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz))
    _append_face_quad((-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz))
    _append_face_quad((-hx, -hy, -hz), (-hx, -hy, hz), (hx, -hy, hz), (hx, -hy, -hz))
    _append_face_quad((-hx, hy, -hz), (hx, hy, -hz), (hx, hy, hz), (-hx, hy, hz))
    _append_face_quad((-hx, -hy, -hz), (-hx, hy, -hz), (-hx, hy, hz), (-hx, -hy, hz))
    _append_face_quad((hx, -hy, -hz), (hx, -hy, hz), (hx, hy, hz), (hx, hy, -hz))
    return verts_out, faces_out, uvs_out


def box_vertices_faces(
    hx: float, hy: float, hz: float
) -> Tuple[List[float], List[int]]:
    """8-vertex box triangulation (shared vertices, no UVs)."""
    v = [
        -hx, -hy, -hz,
        hx, -hy, -hz,
        hx, hy, -hz,
        -hx, hy, -hz,
        -hx, -hy, hz,
        hx, -hy, hz,
        hx, hy, hz,
        -hx, hy, hz,
    ]
    f = [
        0, 1, 2, 0, 2, 3,
        4, 6, 5, 4, 7, 6,
        0, 4, 5, 0, 5, 1,
        3, 2, 6, 3, 6, 7,
        0, 3, 7, 0, 7, 4,
        1, 5, 6, 1, 6, 2,
    ]
    return v, f


def sphere_vertices_faces(r: float, n_div: int = 2) -> Tuple[List[float], List[int]]:
    """Subdivided octahedron sphere mesh for radius ``r``."""
    v_list = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]
    f_list = [
        (4, 0, 2), (4, 2, 1), (4, 1, 3), (4, 3, 0),
        (5, 2, 0), (5, 1, 2), (5, 3, 1), (5, 0, 3),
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
    vertices: List[float] = []
    for p in v_list:
        vertices.extend([p[0] * r, p[1] * r, p[2] * r])
    faces: List[int] = []
    for tri in f_list:
        faces.extend(tri)
    return vertices, faces


def cylinder_vertices_faces(
    r: float, halfh: float, n_seg: int = 12
) -> Tuple[List[float], List[int]]:
    """Closed Z-aligned cylinder mesh from radius and half-height."""
    vertices: List[float] = [0.0, 0.0, -halfh, 0.0, 0.0, halfh]
    for i in range(n_seg):
        t = 2 * math.pi * i / n_seg
        x, y = r * math.cos(t), r * math.sin(t)
        vertices.extend([x, y, -halfh, x, y, halfh])
    faces: List[int] = []
    for i in range(n_seg):
        j = (i + 1) % n_seg
        a, b = 2 + i * 2, 2 + j * 2
        faces.extend([0, a, b, 1, b + 1, a + 1, a, a + 1, b, b, a + 1, b + 1])
    return vertices, faces


def capsule_vertices_faces(
    r: float, halfh: float, n_seg: int = 8
) -> Tuple[List[float], List[int]]:
    """Coarse capsule approximation using Z-aligned cylinder segments."""
    return cylinder_vertices_faces(r, halfh, n_seg)


def resolve_entity_material_value(cfg: Dict[str, Any], *keys: str) -> Any:
    """Return the first non-None field from top-level ``cfg`` or nested ``cfg['material']``."""
    for key in keys:
        if cfg.get(key) is not None:
            return cfg[key]
    material = cfg.get("material")
    if isinstance(material, dict):
        for key in keys:
            if material.get(key) is not None:
                return material[key]
    return None


def parse_optional_float(
    raw: Any,
    field: str,
    *,
    min_value: float = 0.0,
    allow_min: bool = True,
    max_value: Optional[float] = None,
) -> Optional[float]:
    """Validate an optional numeric config value with finite bounds checking."""
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValueError(f"{field} must be numeric, got bool")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {field}: {raw!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"{field} must be finite, got {raw!r}")
    if (val < min_value) if allow_min else (val <= min_value):
        op = ">=" if allow_min else ">"
        raise ValueError(f"{field} must be {op} {min_value}, got {val}")
    if max_value is not None and val > max_value:
        raise ValueError(f"{field} must be <= {max_value}, got {val}")
    return val


def parse_entity_friction(
    cfg: Dict[str, Any],
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Parse ``(sliding, torsional, rolling)`` friction coefficients from an entity config."""
    mu: Optional[float] = None
    mu_torsional: Optional[float] = None
    mu_rolling: Optional[float] = None

    raw_friction = resolve_entity_material_value(cfg, "friction")
    if raw_friction is not None:
        if isinstance(raw_friction, Sequence) and not isinstance(
            raw_friction, (str, bytes)
        ):
            items = list(raw_friction)
            if not 1 <= len(items) <= 3:
                raise ValueError(
                    f"friction sequence must have 1 to 3 elements, got {len(items)}"
                )
            mu = parse_optional_float(items[0], "friction[0]")
            if len(items) >= 2:
                mu_torsional = parse_optional_float(items[1], "friction[1]")
            if len(items) >= 3:
                mu_rolling = parse_optional_float(items[2], "friction[2]")
        else:
            mu = parse_optional_float(raw_friction, "friction")

    explicit_torsional = resolve_entity_material_value(cfg, "friction_torsional")
    if explicit_torsional is not None:
        mu_torsional = parse_optional_float(explicit_torsional, "friction_torsional")

    explicit_rolling = resolve_entity_material_value(cfg, "friction_rolling")
    if explicit_rolling is not None:
        mu_rolling = parse_optional_float(explicit_rolling, "friction_rolling")

    return mu, mu_torsional, mu_rolling


def parse_entity_density(cfg: Dict[str, Any]) -> Optional[float]:
    """Parse strictly positive ``density`` / ``rho`` from an entity config."""
    return parse_optional_float(
        resolve_entity_material_value(cfg, "density", "rho"),
        "density",
        min_value=0.0,
        allow_min=False,
    )


def parse_entity_mass(cfg: Dict[str, Any]) -> Optional[float]:
    """Parse strictly positive ``mass`` from an entity config."""
    return parse_optional_float(
        cfg.get("mass"), "mass", min_value=0.0, allow_min=False
    )


def parse_entity_restitution(cfg: Dict[str, Any]) -> Optional[float]:
    """Parse ``restitution`` in ``[0.0, 1.0]`` from an entity config."""
    return parse_optional_float(
        resolve_entity_material_value(cfg, "restitution"),
        "restitution",
        min_value=0.0,
        allow_min=True,
        max_value=1.0,
    )


def parse_entity_gravity_compensation(cfg: Dict[str, Any]) -> Optional[float]:
    """Parse ``gravity_compensation`` in ``[0.0, 1.0]`` from an entity config."""
    raw = resolve_entity_material_value(cfg, "gravity_compensation")
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValueError("gravity_compensation must be a finite scalar in [0, 1]")
    try:
        factor = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("gravity_compensation must be a finite scalar in [0, 1]") from exc
    if not math.isfinite(factor) or not 0.0 <= factor <= 1.0:
        raise ValueError("gravity_compensation must be a finite scalar in [0, 1]")
    return factor
