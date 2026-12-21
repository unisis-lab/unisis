"""Genesis viewer-only wrist-roll ring around an end-effector (no physics).

Draws a flat ring in the plane orthogonal to the tool approach axis, with:

* two bright ticks on the tool X axis — where the jaws currently point;
* an arrow on the ring at the roll angle being commanded, its tip pointing the
  way the tool is about to turn.

Prebuilt marker meshes are reposed each update, so the per-frame cost is one
transform per node (same pattern as the EE probe line).
"""

from __future__ import annotations

from typing import Any, Tuple

import numpy as np

from unisis.engine.debug.genesis_debug_draw import (
    genesis_clear_debug_object,
    genesis_draw_debug_mesh,
)

Color = Tuple[float, float, float, float]

RING_COLOR: Color = (0.25, 0.80, 1.00, 0.40)
JAW_TICK_COLOR: Color = (0.20, 1.00, 0.35, 0.90)
TARGET_ARROW_COLOR: Color = (1.00, 0.55, 0.05, 0.95)


def _colorize(mesh: Any, color: Color) -> Any:
    import trimesh

    rgba = np.array(
        [int(np.clip(c, 0.0, 1.0) * 255) for c in color],
        dtype=np.uint8,
    )
    mesh.visual = trimesh.visual.ColorVisuals(
        mesh=mesh,
        vertex_colors=np.tile(rgba, (len(mesh.vertices), 1)),
    )
    return mesh


def _polygon_mesh(loops: list[np.ndarray], color: Color) -> Any:
    """Flat mesh from convex quads/triangles given as local-XY point loops."""
    import trimesh

    verts: list[list[float]] = []
    faces: list[list[int]] = []
    for loop in loops:
        base = len(verts)
        for point in loop:
            verts.append([float(point[0]), float(point[1]), 0.0])
        for i in range(1, len(loop) - 1):
            faces.append([base, base + i, base + i + 1])
    mesh = trimesh.Trimesh(
        vertices=np.asarray(verts, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int64),
        process=False,
    )
    return _colorize(mesh, color)


def build_ring_mesh(
    *,
    inner_radius: float,
    outer_radius: float,
    n_segments: int = 72,
    color: Color = RING_COLOR,
) -> Any:
    """Flat annulus in local XY."""
    loops: list[np.ndarray] = []
    for seg in range(n_segments):
        a0 = 2.0 * np.pi * seg / n_segments
        a1 = 2.0 * np.pi * (seg + 1) / n_segments
        loops.append(
            np.array(
                [
                    [inner_radius * np.cos(a0), inner_radius * np.sin(a0)],
                    [outer_radius * np.cos(a0), outer_radius * np.sin(a0)],
                    [outer_radius * np.cos(a1), outer_radius * np.sin(a1)],
                    [inner_radius * np.cos(a1), inner_radius * np.sin(a1)],
                ]
            )
        )
    return _polygon_mesh(loops, color)


def build_jaw_tick_mesh(
    *,
    inner_radius: float,
    outer_radius: float,
    half_angle_rad: float = float(np.deg2rad(7.0)),
    color: Color = JAW_TICK_COLOR,
) -> Any:
    """Two wedges on local ±X: the jaw line, i.e. the current tool roll."""
    loops: list[np.ndarray] = []
    for center in (0.0, np.pi):
        a0 = center - half_angle_rad
        a1 = center + half_angle_rad
        loops.append(
            np.array(
                [
                    [inner_radius * np.cos(a0), inner_radius * np.sin(a0)],
                    [outer_radius * np.cos(a0), outer_radius * np.sin(a0)],
                    [outer_radius * np.cos(a1), outer_radius * np.sin(a1)],
                    [inner_radius * np.cos(a1), inner_radius * np.sin(a1)],
                ]
            )
        )
    return _polygon_mesh(loops, color)


def build_direction_arrow_mesh(
    *,
    radius: float,
    length_rad: float = float(np.deg2rad(26.0)),
    width: float = 0.011,
    color: Color = TARGET_ARROW_COLOR,
    counter_clockwise: bool = True,
) -> Any:
    """Arc arrow starting on local +X, sweeping toward the turn direction."""
    sign = 1.0 if counter_clockwise else -1.0
    n_segments = 12
    inner = radius - 0.5 * width
    outer = radius + 0.5 * width
    loops: list[np.ndarray] = []
    for seg in range(n_segments):
        a0 = sign * length_rad * seg / n_segments
        a1 = sign * length_rad * (seg + 1) / n_segments
        loops.append(
            np.array(
                [
                    [inner * np.cos(a0), inner * np.sin(a0)],
                    [outer * np.cos(a0), outer * np.sin(a0)],
                    [outer * np.cos(a1), outer * np.sin(a1)],
                    [inner * np.cos(a1), inner * np.sin(a1)],
                ]
            )
        )
    # Arrow head at the far end of the arc, pointing along the sweep.
    tip_angle = sign * length_rad
    head_angle = sign * (length_rad + np.deg2rad(11.0))
    head_half = 2.2 * width
    loops.append(
        np.array(
            [
                [
                    (radius - head_half) * np.cos(tip_angle),
                    (radius - head_half) * np.sin(tip_angle),
                ],
                [
                    (radius + head_half) * np.cos(tip_angle),
                    (radius + head_half) * np.sin(tip_angle),
                ],
                [radius * np.cos(head_angle), radius * np.sin(head_angle)],
            ]
        )
    )
    return _polygon_mesh(loops, color)


def _rotation_z(angle_rad: float) -> np.ndarray:
    cosine = float(np.cos(angle_rad))
    sine = float(np.sin(angle_rad))
    return np.array(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def tool_frame_transform(
    pos: Any,
    quat_wxyz: Any,
    *,
    roll_offset_rad: float = 0.0,
    axis_offset_m: float = 0.0,
) -> np.ndarray:
    """4x4 tool transform, optionally spun about the tool Z and shifted along it."""
    import genesis.utils.geom as gu

    p = np.asarray(pos, dtype=np.float64).reshape(-1)[:3].copy()
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(-1)[:4]
    R = np.asarray(gu.quat_to_R(q), dtype=np.float64)
    if abs(float(roll_offset_rad)) > 1e-12:
        R = R @ _rotation_z(float(roll_offset_rad))
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = p + R[:, 2] * float(axis_offset_m)
    return T


class GenesisEERollRing:
    """Ring around the tool axis showing current jaw roll and the coming turn."""

    def __init__(
        self,
        scene: Any,
        *,
        radius: float = 0.055,
        thickness: float = 0.006,
        axis_offset_m: float = 0.012,
        min_delta_rad: float = float(np.deg2rad(2.0)),
    ) -> None:
        self._scene = scene
        self._inner = max(float(radius) - 0.5 * float(thickness), 1e-4)
        self._outer = float(radius) + 0.5 * float(thickness)
        self._radius = float(radius)
        self._axis_offset_m = float(axis_offset_m)
        self._min_delta_rad = float(min_delta_rad)
        self._nodes: list[Any] = []
        self._ok = scene is not None and hasattr(scene, "draw_debug_mesh")
        self._ring_mesh = None
        self._tick_mesh = None
        self._arrow_ccw = None
        self._arrow_cw = None
        if self._ok:
            try:
                self._ring_mesh = build_ring_mesh(
                    inner_radius=self._inner,
                    outer_radius=self._outer,
                )
                self._tick_mesh = build_jaw_tick_mesh(
                    inner_radius=max(self._inner - 0.010, 1e-4),
                    outer_radius=self._outer + 0.010,
                )
                self._arrow_ccw = build_direction_arrow_mesh(
                    radius=self._outer + 0.014,
                    counter_clockwise=True,
                )
                self._arrow_cw = build_direction_arrow_mesh(
                    radius=self._outer + 0.014,
                    counter_clockwise=False,
                )
            except Exception:
                self._ok = False

    @property
    def enabled(self) -> bool:
        return bool(self._ok)

    def clear(self) -> None:
        for node in self._nodes:
            genesis_clear_debug_object(self._scene, node)
        self._nodes = []

    def update(
        self,
        pos: Any,
        quat_wxyz: Any,
        *,
        current_angle_rad: float | None = None,
        target_angle_rad: float | None = None,
        active: bool = True,
    ) -> None:
        if not self._ok:
            return
        self.clear()
        if not active or pos is None or quat_wxyz is None:
            return

        base = tool_frame_transform(pos, quat_wxyz, axis_offset_m=self._axis_offset_m)
        self._nodes.append(genesis_draw_debug_mesh(self._scene, self._ring_mesh, T=base))
        self._nodes.append(genesis_draw_debug_mesh(self._scene, self._tick_mesh, T=base))

        if current_angle_rad is None or target_angle_rad is None:
            return
        delta = float(target_angle_rad) - float(current_angle_rad)
        if not np.isfinite(delta) or abs(delta) < self._min_delta_rad:
            return
        # Arrow starts on the jaw line and sweeps toward the commanded roll.
        arrow = self._arrow_ccw if delta > 0.0 else self._arrow_cw
        self._nodes.append(genesis_draw_debug_mesh(self._scene, arrow, T=base))
