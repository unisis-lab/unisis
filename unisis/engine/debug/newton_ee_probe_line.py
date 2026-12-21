"""Newton ViewerGL end-effector probe line + yellow aim rings (no physics).

Mirrors :class:`unisis.engine.debug.genesis_ee_probe_line.GenesisEEProbeLine` using
``ViewerGL.log_lines`` (red probe) and concentric yellow rings at the first
AABB surface hit along the tool axis.
"""

from __future__ import annotations

import logging
from typing import Any, Literal, Sequence, Tuple

import numpy as np

from unisis.engine.debug.genesis_ee_probe_line import first_surface_hit_along_ray

logger = logging.getLogger(__name__)

ProbeMode = Literal["tool_z", "world_down"]


def _quat_wxyz_to_R(q: Any) -> np.ndarray:
    w, x, y, z = [float(v) for v in np.asarray(q, dtype=np.float64).reshape(-1)[:4]]
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _basis_from_normal(normal: np.ndarray) -> np.ndarray:
    n = np.asarray(normal, dtype=np.float64).reshape(3)
    nn = float(np.linalg.norm(n))
    n = n / nn if nn > 1e-9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    helper = (
        np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(n[2])) < 0.9
        else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    )
    x_axis = np.cross(helper, n)
    x_axis /= max(float(np.linalg.norm(x_axis)), 1e-9)
    y_axis = np.cross(n, x_axis)
    return np.column_stack([x_axis, y_axis, n])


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
    p = np.asarray(pos, dtype=np.float64).reshape(-1)[:3].copy()
    R_q = _quat_wxyz_to_R(quat_wxyz)
    if mode == "tool_z":
        ax = np.array(local_axis, dtype=np.float64).reshape(3)
        n = float(np.linalg.norm(ax))
        ax = ax / n if n > 1e-9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        dir_w = R_q @ ax
        dn = float(np.linalg.norm(dir_w))
        dir_w = dir_w / dn if dn > 1e-9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        seg_len = float(max_length)
    elif mode == "world_down":
        dir_w = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        dz = float(p[2] - floor_z)
        seg_len = float(min_length) if dz <= 1e-6 else min(float(max_length), dz)
    else:
        raise ValueError(f"Unknown probe mode: {mode}")
    seg_len = max(seg_len, float(min_length))
    return p, p + dir_w * seg_len


class _EntityListScene:
    """Tiny stand-in so Genesis ray helpers can iterate Unisis entities."""

    def __init__(self, entities: Sequence[Any]) -> None:
        self.entities = list(entities)


class NewtonEEProbeLine:
    """Red tool-axis probe + concentric yellow aim rings on ViewerGL."""

    def __init__(
        self,
        scene: Any,
        robot: Any,
        ee_link_name: str,
        *,
        hit_entities: Sequence[Any] | None = None,
        mode: ProbeMode = "tool_z",
        max_length: float = 1.5,
        local_axis: Tuple[float, float, float] = (0.0, 0.0, 1.0),
        floor_z: float = 0.0,
        color: Tuple[float, float, float] = (1.0, 0.05, 0.05),
        show_surface_marker: bool = True,
        surface_marker_radius: float = 0.045,
        surface_marker_lift_m: float = 0.0015,
        hold_skip_distance_m: float = 0.05,
        ring_count: int = 8,
        ring_segments: int = 48,
        probe_name: str = "unisis/ee_probe",
        rings_name: str = "unisis/ee_aim_rings",
    ) -> None:
        self._scene = scene
        self._robot = robot
        self._ee_link_name = ee_link_name
        self._hit_entities = list(hit_entities or ())
        self._mode = mode
        self._max_length = float(max_length)
        self._local_axis = local_axis
        self._floor_z = float(floor_z)
        self._color = tuple(float(c) for c in color[:3])
        self._show_surface_marker = bool(show_surface_marker)
        self._surface_marker_radius = float(surface_marker_radius)
        self._surface_marker_lift_m = float(surface_marker_lift_m)
        self._hold_skip_distance_m = float(hold_skip_distance_m)
        self._hold_active = False
        self._excluded: tuple[Any, ...] = ()
        self._ring_count = max(1, int(ring_count))
        self._ring_segments = max(8, int(ring_segments))
        self._probe_name = str(probe_name)
        self._rings_name = str(rings_name)
        viewer = getattr(scene, "viewer", None) if scene is not None else None
        self._viewer = viewer if viewer is not None and hasattr(viewer, "log_lines") else None
        self._ok = self._viewer is not None

    @property
    def enabled(self) -> bool:
        return bool(self._ok)

    def set_hold_active(self, holding: bool) -> None:
        self._hold_active = bool(holding)

    def set_excluded_entities(self, entities: Sequence[Any]) -> None:
        self._excluded = tuple(e for e in entities if e is not None)

    def set_hit_entities(self, entities: Sequence[Any]) -> None:
        self._hit_entities = list(entities)

    def _log_empty(self, name: str) -> None:
        if self._viewer is None:
            return
        try:
            self._viewer.log_lines(name, None, None, None)
        except Exception as exc:
            logger.debug("Newton viewer log_lines clear skipped for %s: %s", name, exc)

    def _log_segments(
        self,
        name: str,
        starts: np.ndarray,
        ends: np.ndarray,
        colors: np.ndarray,
    ) -> None:
        import warp as wp

        if self._viewer is None or len(starts) == 0:
            self._log_empty(name)
            return
        device = getattr(self._viewer, "device", "cpu")
        self._viewer.log_lines(
            name,
            wp.array(starts.astype(np.float32), dtype=wp.vec3, device=device),
            wp.array(ends.astype(np.float32), dtype=wp.vec3, device=device),
            wp.array(colors.astype(np.float32), dtype=wp.vec3, device=device),
        )

    def update(self, pos: Any | None = None, quat_wxyz: Any | None = None) -> None:
        if not self._ok or self._viewer is None:
            return
        if pos is None or quat_wxyz is None:
            link = self._robot.get_link(self._ee_link_name)
            if link is None or not hasattr(link, "get_pos") or not hasattr(link, "get_quat"):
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

        self._log_segments(
            self._probe_name,
            start.reshape(1, 3),
            end.reshape(1, 3),
            np.asarray([self._color], dtype=np.float64),
        )

        if not self._show_surface_marker:
            self._log_empty(self._rings_name)
            return

        hit_ents = [e for e in self._hit_entities if e is not None and e is not self._robot]
        hit = first_surface_hit_along_ray(
            _EntityListScene(hit_ents),
            start,
            direction,
            exclude=(self._robot, *self._excluded),
            max_distance=max(seg_len, float(self._max_length)),
            min_distance=self._hold_skip_distance_m if self._hold_active else 0.0,
        )
        if hit is None:
            self._log_empty(self._rings_name)
            return

        point, normal, _t, _entity = hit
        center = np.asarray(point, dtype=np.float64).reshape(3) + (
            np.asarray(normal, dtype=np.float64).reshape(3)
            / max(float(np.linalg.norm(normal)), 1e-9)
            * self._surface_marker_lift_m
        )
        basis = _basis_from_normal(normal)
        x_axis = basis[:, 0]
        y_axis = basis[:, 1]

        starts: list[np.ndarray] = []
        ends: list[np.ndarray] = []
        colors: list[np.ndarray] = []
        for ring in range(1, self._ring_count + 1):
            frac = float(ring) / float(self._ring_count)
            radius = self._surface_marker_radius * frac
            # Bright yellow centre → dim rim (ViewerGL has no vertex alpha).
            brightness = (1.0 - frac) ** 1.15
            color = np.array(
                [1.0 * brightness, 0.92 * brightness, 0.15 * brightness],
                dtype=np.float64,
            )
            prev = None
            for seg in range(self._ring_segments + 1):
                ang = 2.0 * np.pi * seg / self._ring_segments
                pt = center + radius * (
                    float(np.cos(ang)) * x_axis + float(np.sin(ang)) * y_axis
                )
                if prev is not None:
                    starts.append(prev)
                    ends.append(pt)
                    colors.append(color)
                prev = pt

        if not starts:
            self._log_empty(self._rings_name)
            return
        self._log_segments(
            self._rings_name,
            np.stack(starts, axis=0),
            np.stack(ends, axis=0),
            np.stack(colors, axis=0),
        )
