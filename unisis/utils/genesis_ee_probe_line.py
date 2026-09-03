"""
Genesis viewer-only end-effector probe line (no physics).

Draws a thin cylinder from the EE origin along either the tool +Z axis in world
frame (default) or along world -Z until the horizontal plane z=floor_z.
Uses pyrender marker meshes (is_marker=True), same as other Genesis debug draws.

Implementation uses ``draw_debug_line`` and replaces the previous line each frame so
it works with stock PyPI Genesis (``update_debug_objects`` does not support
``debug_mesh_`` there).
"""

from __future__ import annotations

from typing import Any, Literal, Tuple

import numpy as np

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


class GenesisEEProbeLine:
    """
    Thin red debug line from an end-effector link, updated each simulation step.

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
        self._node = None
        self._ok = scene is not None and hasattr(scene, "draw_debug_line")

    @property
    def enabled(self) -> bool:
        return bool(self._ok)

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

        if self._node is not None:
            if hasattr(self._scene, "clear_debug_object"):
                self._scene.clear_debug_object(self._node)
            else:
                ctx = getattr(self._scene.visualizer, "context", None)
                if ctx is not None and hasattr(ctx, "clear_debug_object"):
                    ctx.clear_debug_object(self._node)
            self._node = None

        self._node = self._scene.draw_debug_line(
            start,
            end,
            radius=self._radius,
            color=self._color,
        )
