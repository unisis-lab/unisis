"""Newton ViewerGL wrist-roll ring (lines), matching Genesis EE roll cues."""

from __future__ import annotations

import logging
from typing import Any, Tuple

import numpy as np

from unisis.engine.debug.newton_ee_probe_line import _quat_wxyz_to_R

logger = logging.getLogger(__name__)

RING_COLOR = (0.25, 0.80, 1.00)
JAW_TICK_COLOR = (0.20, 1.00, 0.35)
TARGET_ARROW_COLOR = (1.00, 0.55, 0.05)


def _tool_frame(
    pos: Any,
    quat_wxyz: Any,
    *,
    axis_offset_m: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    p = np.asarray(pos, dtype=np.float64).reshape(-1)[:3].copy()
    R = _quat_wxyz_to_R(quat_wxyz)
    origin = p + R[:, 2] * float(axis_offset_m)
    return origin, R


class NewtonEERollRing:
    """Cyan ring + green jaw ticks + orange turn arrow on ViewerGL."""

    def __init__(
        self,
        scene: Any,
        *,
        radius: float = 0.055,
        thickness: float = 0.006,
        axis_offset_m: float = 0.012,
        min_delta_rad: float = float(np.deg2rad(2.0)),
        ring_segments: int = 64,
        name: str = "unisis/ee_roll_ring",
    ) -> None:
        self._inner = max(float(radius) - 0.5 * float(thickness), 1e-4)
        self._outer = float(radius) + 0.5 * float(thickness)
        self._radius = float(radius)
        self._axis_offset_m = float(axis_offset_m)
        self._min_delta_rad = float(min_delta_rad)
        self._ring_segments = max(16, int(ring_segments))
        self._name = str(name)
        viewer = getattr(scene, "viewer", None) if scene is not None else None
        self._viewer = viewer if viewer is not None and hasattr(viewer, "log_lines") else None
        self._ok = self._viewer is not None

    @property
    def enabled(self) -> bool:
        return bool(self._ok)

    def clear(self) -> None:
        if self._viewer is None:
            return
        try:
            self._viewer.log_lines(self._name, None, None, None)
        except Exception as exc:
            logger.debug("Newton roll ring clear skipped: %s", exc)

    def _log_segments(
        self,
        starts: list[np.ndarray],
        ends: list[np.ndarray],
        colors: list[Tuple[float, float, float]],
    ) -> None:
        import warp as wp

        if self._viewer is None or not starts:
            self.clear()
            return
        device = getattr(self._viewer, "device", "cpu")
        self._viewer.log_lines(
            self._name,
            wp.array(np.stack(starts).astype(np.float32), dtype=wp.vec3, device=device),
            wp.array(np.stack(ends).astype(np.float32), dtype=wp.vec3, device=device),
            wp.array(np.asarray(colors, dtype=np.float32), dtype=wp.vec3, device=device),
        )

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
        if not active or pos is None or quat_wxyz is None:
            self.clear()
            return

        origin, R = _tool_frame(pos, quat_wxyz, axis_offset_m=self._axis_offset_m)
        x_axis = R[:, 0]
        y_axis = R[:, 1]

        starts: list[np.ndarray] = []
        ends: list[np.ndarray] = []
        colors: list[Tuple[float, float, float]] = []

        def _add_circle(radius: float, color: Tuple[float, float, float]) -> None:
            prev = None
            for seg in range(self._ring_segments + 1):
                ang = 2.0 * np.pi * seg / self._ring_segments
                pt = origin + radius * (
                    float(np.cos(ang)) * x_axis + float(np.sin(ang)) * y_axis
                )
                if prev is not None:
                    starts.append(prev)
                    ends.append(pt)
                    colors.append(color)
                prev = pt

        _add_circle(self._inner, RING_COLOR)
        _add_circle(self._outer, RING_COLOR)

        # Jaw ticks on ± tool X.
        tick_inner = max(self._inner - 0.010, 1e-4)
        tick_outer = self._outer + 0.010
        for sign in (-1.0, 1.0):
            starts.append(origin + tick_inner * sign * x_axis)
            ends.append(origin + tick_outer * sign * x_axis)
            colors.append(JAW_TICK_COLOR)

        if current_angle_rad is not None and target_angle_rad is not None:
            delta = float(target_angle_rad) - float(current_angle_rad)
            if np.isfinite(delta) and abs(delta) >= self._min_delta_rad:
                sign = 1.0 if delta > 0.0 else -1.0
                sweep = min(abs(delta), float(np.deg2rad(40.0)))
                arrow_r = self._outer + 0.014
                n_seg = 12
                prev = None
                for seg in range(n_seg + 1):
                    ang = sign * sweep * seg / n_seg
                    pt = origin + arrow_r * (
                        float(np.cos(ang)) * x_axis + float(np.sin(ang)) * y_axis
                    )
                    if prev is not None:
                        starts.append(prev)
                        ends.append(pt)
                        colors.append(TARGET_ARROW_COLOR)
                    prev = pt
                tip_ang = sign * sweep
                head_ang = tip_ang + sign * float(np.deg2rad(11.0))
                head_half = 0.012
                tip = origin + arrow_r * (
                    float(np.cos(tip_ang)) * x_axis + float(np.sin(tip_ang)) * y_axis
                )
                head = origin + arrow_r * (
                    float(np.cos(head_ang)) * x_axis + float(np.sin(head_ang)) * y_axis
                )
                left = tip - head_half * (
                    float(np.cos(tip_ang)) * y_axis - float(np.sin(tip_ang)) * x_axis
                )
                right = tip + head_half * (
                    float(np.cos(tip_ang)) * y_axis - float(np.sin(tip_ang)) * x_axis
                )
                starts.extend([left, right])
                ends.extend([head, head])
                colors.extend([TARGET_ARROW_COLOR, TARGET_ARROW_COLOR])

        self._log_segments(starts, ends, colors)
