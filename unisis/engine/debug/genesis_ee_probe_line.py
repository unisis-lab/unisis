"""Genesis viewer-only end-effector probe line (no physics).

Draws a thin cylinder from the EE origin along either the tool +Z axis in world
frame (default) or along world -Z until the horizontal plane z=floor_z.
Optionally draws a radial-gradient aim disc on the first surface hit by that
ray (AABB query over non-robot entities). Uses pyrender marker meshes
(``is_marker=True``), same as other Genesis debug draws.

Implementation uses ``draw_debug_line`` / ``draw_debug_mesh`` and replaces the
previous objects each frame so it works with stock PyPI Genesis.
"""

from __future__ import annotations

from typing import Any, Literal, Sequence, Tuple

import numpy as np

from unisis.engine.debug.genesis_debug_draw import (
    genesis_clear_debug_object,
    genesis_draw_debug_line,
    genesis_draw_debug_mesh,
)

ProbeMode = Literal["tool_z", "world_down"]


def _to_numpy_vec3(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    v = np.asarray(x, dtype=np.float64).reshape(-1)
    return v[:3].copy()


def _to_numpy_quat_wxyz(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    q = np.asarray(x, dtype=np.float64).reshape(-1)
    return q[:4].copy()


def ee_probe_segment_endpoints(
    pos: Any,
    quat_wxyz: Any,
    *,
    mode: ProbeMode = "tool_z",
    max_length: float = 1.5,
    local_axis: Tuple[float, float, float] = (0.0, 0.0, 1.0),
    floor_z: float = 0.0,
    min_length: float = 0.02,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    World-frame segment (start, end) from EE origin along the probe direction.

    ``quat_wxyz`` is (w, x, y, z) in the world frame, matching Genesis links.
    """
    import genesis.utils.geom as gu

    p = _to_numpy_vec3(pos)
    q = _to_numpy_quat_wxyz(quat_wxyz)
    R_q = np.asarray(gu.quat_to_R(q), dtype=np.float64)

    if mode == "tool_z":
        ax = np.array(local_axis, dtype=np.float64).reshape(3)
        n = float(np.linalg.norm(ax))
        if n < 1e-9:
            ax = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            ax /= n
        dir_w = R_q @ ax
        dn = float(np.linalg.norm(dir_w))
        if dn < 1e-9:
            dir_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            dir_w /= dn
        seg_len = float(max_length)
    elif mode == "world_down":
        dir_w = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        dz = float(p[2] - floor_z)
        if dz <= 1e-6:
            seg_len = float(min_length)
        else:
            seg_len = min(float(max_length), dz)
    else:
        raise ValueError(f"Unknown probe mode: {mode}")

    seg_len = max(seg_len, float(min_length))
    end = p + dir_w * seg_len
    return p, end


def ee_probe_line_transform(
    pos: Any,
    quat_wxyz: Any,
    *,
    mode: ProbeMode = "tool_z",
    max_length: float = 1.5,
    local_axis: Tuple[float, float, float] = (0.0, 0.0, 1.0),
    floor_z: float = 0.0,
    min_length: float = 0.02,
) -> np.ndarray:
    """
    4x4 transform for a unit cylinder along +Z (length scaled to segment), base at EE.
    Useful if a future Genesis build supports ``update_debug_objects`` for meshes.
    """
    import genesis.utils.geom as gu

    start, end = ee_probe_segment_endpoints(
        pos,
        quat_wxyz,
        mode=mode,
        max_length=max_length,
        local_axis=local_axis,
        floor_z=floor_z,
        min_length=min_length,
    )
    d = end - start
    seg_len = float(np.linalg.norm(d))
    if seg_len < 1e-12:
        d = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        seg_len = float(min_length)
    else:
        d /= seg_len
    R_align = np.asarray(gu.z_up_to_R(d.astype(np.float32)), dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_align @ np.diag([1.0, 1.0, seg_len])
    T[:3, 3] = start
    return T


def ray_aabb_first_hit(
    origin: np.ndarray,
    direction: np.ndarray,
    aabb_min: np.ndarray,
    aabb_max: np.ndarray,
    *,
    t_min: float = 1e-4,
    t_max: float = float("inf"),
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """
    First forward intersection of a ray with an AABB.

    Returns ``(point, outward_normal, t)`` or ``None``. Origins inside the box
    are treated as a miss (no surface entry along +direction).
    """
    o = np.asarray(origin, dtype=np.float64).reshape(3)
    d = np.asarray(direction, dtype=np.float64).reshape(3)
    dn = float(np.linalg.norm(d))
    if dn < 1e-12:
        return None
    d = d / dn
    bmin = np.asarray(aabb_min, dtype=np.float64).reshape(3)
    bmax = np.asarray(aabb_max, dtype=np.float64).reshape(3)

    t_enter = float(t_min)
    t_exit = float(t_max)
    normal = np.zeros(3, dtype=np.float64)
    hit_axis = -1
    hit_sign = 0.0

    for i in range(3):
        if abs(d[i]) < 1e-12:
            if o[i] < bmin[i] or o[i] > bmax[i]:
                return None
            continue
        inv = 1.0 / d[i]
        t1 = (bmin[i] - o[i]) * inv
        t2 = (bmax[i] - o[i]) * inv
        if t1 > t2:
            t1, t2 = t2, t1
        # Enter face outward normal: bmin → -e_i, bmax → +e_i.
        enter_sign = -1.0 if inv > 0.0 else 1.0
        if t1 > t_enter:
            t_enter = float(t1)
            hit_axis = i
            hit_sign = float(enter_sign)
        t_exit = min(t_exit, float(t2))
        if t_enter > t_exit:
            return None

    if t_enter < t_min or not np.isfinite(t_enter) or hit_axis < 0:
        return None
    normal[hit_axis] = hit_sign
    point = o + d * t_enter
    return point, normal, t_enter


def first_surface_hit_along_ray(
    scene: Any,
    origin: np.ndarray,
    direction: np.ndarray,
    *,
    exclude: Sequence[Any] = (),
    max_distance: float = 3.0,
    min_distance: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, float, Any] | None:
    """
    Nearest AABB surface hit along a ray among ``scene.entities``.

    Skips entities in ``exclude`` (typically the teleop robot) and entities
    without ``get_AABB``. Entities whose surface is nearer than
    ``min_distance`` are skipped entirely, so an object held in the gripper
    does not mask the placement surface underneath it.
    Returns ``(point, normal, t, entity)``.
    """
    if scene is None or not hasattr(scene, "entities"):
        return None
    exclude_ids = {id(e) for e in exclude if e is not None}
    best: tuple[np.ndarray, np.ndarray, float, Any] | None = None
    o = np.asarray(origin, dtype=np.float64).reshape(3)
    d = np.asarray(direction, dtype=np.float64).reshape(3)

    for entity in scene.entities:
        if id(entity) in exclude_ids:
            continue
        if not hasattr(entity, "get_AABB"):
            continue
        try:
            aabb = entity.get_AABB()
        except Exception:
            continue
        try:
            raw = aabb
            if hasattr(raw, "detach"):
                raw = raw.detach().cpu().numpy()
            raw = np.asarray(raw, dtype=np.float64)
            if raw.ndim == 3:
                raw = raw[0]
            if raw.shape != (2, 3):
                continue
            bmin, bmax = raw[0], raw[1]
        except Exception:
            continue
        hit = ray_aabb_first_hit(o, d, bmin, bmax, t_min=1e-3, t_max=float(max_distance))
        if hit is None:
            continue
        point, normal, t = hit
        if t < float(min_distance):
            continue
        if best is None or t < best[2]:
            best = (point, normal, t, entity)
    return best


def build_aim_disc_mesh(
    *,
    radius: float = 0.045,
    n_rings: int = 8,
    n_segments: int = 48,
    color_rgb: Tuple[float, float, float] = (1.0, 0.0, 0.0),
    center_alpha: float = 0.85,
) -> Any:
    """
    Flat disc in local XY with a radial red→transparent vertex-color gradient.

    Static mesh; pose is applied via ``draw_debug_mesh(..., T=)``.
    """
    import trimesh

    verts: list[list[float]] = [[0.0, 0.0, 0.0]]
    colors: list[list[int]] = [
        [
            int(np.clip(color_rgb[0], 0.0, 1.0) * 255),
            int(np.clip(color_rgb[1], 0.0, 1.0) * 255),
            int(np.clip(color_rgb[2], 0.0, 1.0) * 255),
            int(np.clip(center_alpha, 0.0, 1.0) * 255),
        ]
    ]
    faces: list[list[int]] = []

    for ring in range(1, n_rings + 1):
        frac = float(ring) / float(n_rings)
        r = float(radius) * frac
        # Soft radial falloff (opaque center → transparent rim).
        alpha = float(center_alpha) * (1.0 - frac) ** 1.35
        for seg in range(n_segments):
            ang = 2.0 * np.pi * seg / n_segments
            verts.append([r * float(np.cos(ang)), r * float(np.sin(ang)), 0.0])
            colors.append(
                [
                    int(np.clip(color_rgb[0], 0.0, 1.0) * 255),
                    int(np.clip(color_rgb[1], 0.0, 1.0) * 255),
                    int(np.clip(color_rgb[2], 0.0, 1.0) * 255),
                    int(np.clip(alpha, 0.0, 1.0) * 255),
                ]
            )
        if ring == 1:
            for seg in range(n_segments):
                a = 1 + seg
                b = 1 + (seg + 1) % n_segments
                faces.append([0, a, b])
        else:
            prev = 1 + (ring - 2) * n_segments
            cur = 1 + (ring - 1) * n_segments
            for seg in range(n_segments):
                a0 = prev + seg
                a1 = prev + (seg + 1) % n_segments
                b0 = cur + seg
                b1 = cur + (seg + 1) % n_segments
                faces.append([a0, b0, b1])
                faces.append([a0, b1, a1])

    mesh = trimesh.Trimesh(
        vertices=np.asarray(verts, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int64),
        process=False,
    )
    mesh.visual = trimesh.visual.ColorVisuals(
        mesh=mesh,
        vertex_colors=np.asarray(colors, dtype=np.uint8),
    )
    return mesh


def aim_disc_world_transform(
    hit_point: np.ndarray,
    hit_normal: np.ndarray,
    *,
    lift_m: float = 0.0015,
) -> np.ndarray:
    """Place disc slightly outside the hit surface along the outward normal."""
    import genesis.utils.geom as gu

    n = np.asarray(hit_normal, dtype=np.float64).reshape(3)
    nn = float(np.linalg.norm(n))
    if nn < 1e-9:
        n = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        n = n / nn
    p = np.asarray(hit_point, dtype=np.float64).reshape(3) + n * float(lift_m)
    R = np.asarray(gu.z_up_to_R(n.astype(np.float32)), dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


class GenesisEEProbeLine:
    """
    Thin red debug line from an end-effector link, updated each simulation step.

    When ``show_surface_marker`` is true (default), also draws a radial-gradient
    disc on the first non-robot AABB surface hit by the probe ray.

    Call :meth:`update` after ``scene.step()`` so the line matches the realized EE pose.
    """

    def __init__(
        self,
        scene: Any,
        robot: Any,
        ee_link_name: str,
        *,
        mode: ProbeMode = "tool_z",
        max_length: float = 1.5,
        radius: float = 0.0018,
        local_axis: Tuple[float, float, float] = (0.0, 0.0, 1.0),
        floor_z: float = 0.0,
        color: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 1.0),
        show_surface_marker: bool = True,
        surface_marker_radius: float = 0.045,
        surface_marker_lift_m: float = 0.0015,
        hold_skip_distance_m: float = 0.05,
    ) -> None:
        self._scene = scene
        self._robot = robot
        self._ee_link_name = ee_link_name
        self._mode = mode
        self._max_length = max_length
        self._radius = radius
        self._local_axis = local_axis
        self._floor_z = floor_z
        self._color = color
        self._show_surface_marker = bool(show_surface_marker)
        self._surface_marker_radius = float(surface_marker_radius)
        self._surface_marker_lift_m = float(surface_marker_lift_m)
        self._hold_skip_distance_m = float(hold_skip_distance_m)
        self._hold_active = False
        self._excluded: tuple[Any, ...] = ()
        self._node = None
        self._marker_node = None
        self._marker_mesh = None
        self._ok = scene is not None and hasattr(scene, "draw_debug_line")
        if self._show_surface_marker and self._ok and hasattr(scene, "draw_debug_mesh"):
            try:
                # Yellow aim disc (independent of the red probe line color).
                self._marker_mesh = build_aim_disc_mesh(
                    radius=self._surface_marker_radius,
                    color_rgb=(1.0, 0.92, 0.15),
                )
            except Exception:
                self._marker_mesh = None

    @property
    def enabled(self) -> bool:
        return bool(self._ok)

    def set_hold_active(self, holding: bool) -> None:
        """While an object is in the jaws, aim past it at the surface below."""
        self._hold_active = bool(holding)

    def set_excluded_entities(self, entities: Sequence[Any]) -> None:
        """Never aim at these entities (e.g. a known held object)."""
        self._excluded = tuple(e for e in entities if e is not None)

    def _clear_nodes(self) -> None:
        if self._node is not None:
            genesis_clear_debug_object(self._scene, self._node)
            self._node = None
        if self._marker_node is not None:
            genesis_clear_debug_object(self._scene, self._marker_node)
            self._marker_node = None

    def update(self, pos: Any | None = None, quat_wxyz: Any | None = None) -> None:
        if not self._ok or self._scene is None:
            return

        if pos is None or quat_wxyz is None:
            link = self._robot.get_link(self._ee_link_name)
            if (
                link is None
                or not hasattr(link, "get_pos")
                or not hasattr(link, "get_quat")
            ):
                return
            pos = link.get_pos()
            quat_wxyz = link.get_quat()

        start, end = ee_probe_segment_endpoints(
            pos,
            quat_wxyz,
            mode=self._mode,
            max_length=self._max_length,
            local_axis=self._local_axis,
            floor_z=self._floor_z,
        )
        direction = end - start
        seg_len = float(np.linalg.norm(direction))
        if seg_len > 1e-9:
            direction = direction / seg_len
        else:
            direction = np.array([0.0, 0.0, -1.0], dtype=np.float64)

        self._clear_nodes()

        self._node = genesis_draw_debug_line(
            self._scene,
            start,
            end,
            radius=self._radius,
            color=self._color,
        )

        if not self._show_surface_marker or self._marker_mesh is None:
            return
        hit = first_surface_hit_along_ray(
            self._scene,
            start,
            direction,
            exclude=(self._robot, *self._excluded),
            max_distance=max(seg_len, float(self._max_length)),
            min_distance=self._hold_skip_distance_m if self._hold_active else 0.0,
        )
        if hit is None:
            return
        point, normal, _t, _entity = hit
        T = aim_disc_world_transform(
            point,
            normal,
            lift_m=self._surface_marker_lift_m,
        )
        self._marker_node = genesis_draw_debug_mesh(self._scene, self._marker_mesh, T=T)
