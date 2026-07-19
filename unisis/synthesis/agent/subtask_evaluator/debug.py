from __future__ import annotations

from typing import Any

import numpy as np

from unisis.synthesis.utils.engines.grasp.geometry import quat_to_rotmat_wxyz

_HIDDEN_TRANSLATION = np.array([1.0e6, 1.0e6, 1.0e6], dtype=np.float64)
_PASS_COLOR = (0.1, 0.85, 0.35, 0.28)
_FAIL_COLOR = (1.0, 0.16, 0.12, 0.3)
_REGION_CENTER_COLOR = np.array([1.0, 0.1, 0.9], dtype=np.float64)
_OBJECT_CENTER_COLOR = np.array([1.0, 0.85, 0.0], dtype=np.float64)


def draw_subtask_region_check(
    env: Any,
    *,
    object_pos: Any,
    center: Any,
    quat_wxyz: Any,
    half_size: Any,
    lower_margin: Any,
    upper_margin: Any,
    success: bool,
) -> None:
    """Draw the effective oriented volume used by the final subtask check."""
    try:
        scene = _debug_scene(env)
        context = _debug_context(scene)
        if scene is None or context is None:
            return

        region_nodes = _ensure_region_nodes(env, scene)
        point_nodes = _ensure_point_nodes(env, scene)
        if region_nodes is None or point_nodes is None:
            return

        region_transform = _effective_region_transform(
            center=center,
            quat_wxyz=quat_wxyz,
            half_size=half_size,
            lower_margin=lower_margin,
            upper_margin=upper_margin,
        )
        region_center_transform = _point_transform(center)
        object_center_transform = _point_transform(object_pos)
        if (
            region_transform is None
            or region_center_transform is None
            or object_center_transform is None
        ):
            return

        active_key = "pass" if success else "fail"
        inactive_key = "fail" if success else "pass"
        context.update_debug_objects(
            (
                region_nodes[active_key],
                region_nodes[inactive_key],
                point_nodes["region_center"],
                point_nodes["object_center"],
            ),
            (
                region_transform,
                _hidden_transform(),
                region_center_transform,
                object_center_transform,
            ),
        )
    except Exception:
        # Debug drawing must never change the checker result or interrupt execution.
        return


def _ensure_region_nodes(env: Any, scene: Any) -> dict[str, Any] | None:
    nodes = getattr(env, "_subtask_check_debug_region_nodes", None)
    if isinstance(nodes, dict):
        return nodes
    if not hasattr(scene, "draw_debug_mesh"):
        return None

    nodes = {
        "pass": scene.draw_debug_mesh(
            _make_box_mesh(_PASS_COLOR),
            T=_hidden_transform(),
        ),
        "fail": scene.draw_debug_mesh(
            _make_box_mesh(_FAIL_COLOR),
            T=_hidden_transform(),
        ),
    }
    setattr(env, "_subtask_check_debug_region_nodes", nodes)
    return nodes


def _ensure_point_nodes(env: Any, scene: Any) -> dict[str, Any] | None:
    nodes = getattr(env, "_subtask_check_debug_point_nodes", None)
    if isinstance(nodes, dict):
        return nodes
    if not hasattr(scene, "draw_debug_frame"):
        return None

    nodes = {
        "region_center": scene.draw_debug_frame(
            T=_hidden_transform(),
            axis_length=0.065,
            origin_size=0.009,
            axis_radius=0.003,
            color=_REGION_CENTER_COLOR,
        ),
        "object_center": scene.draw_debug_frame(
            T=_hidden_transform(),
            axis_length=0.05,
            origin_size=0.008,
            axis_radius=0.003,
            color=_OBJECT_CENTER_COLOR,
        ),
    }
    setattr(env, "_subtask_check_debug_point_nodes", nodes)
    return nodes


def _make_box_mesh(color: tuple[float, float, float, float]) -> Any:
    import trimesh

    mesh = trimesh.creation.box(extents=(2.0, 2.0, 2.0))
    color_u8 = np.clip(np.asarray(color, dtype=np.float64), 0.0, 1.0) * 255.0
    mesh.visual.face_colors = np.tile(
        color_u8.astype(np.uint8),
        (len(mesh.faces), 1),
    )
    return mesh


def _effective_region_transform(
    *,
    center: Any,
    quat_wxyz: Any,
    half_size: Any,
    lower_margin: Any,
    upper_margin: Any,
) -> np.ndarray | None:
    center_arr = np.asarray(center, dtype=np.float64).reshape(-1)
    quat_arr = np.asarray(quat_wxyz, dtype=np.float64).reshape(-1)
    half_arr = np.asarray(half_size, dtype=np.float64).reshape(-1)
    lower_arr = np.asarray(lower_margin, dtype=np.float64).reshape(-1)
    upper_arr = np.asarray(upper_margin, dtype=np.float64).reshape(-1)
    if any(
        value.shape != expected
        for value, expected in (
            (center_arr, (3,)),
            (quat_arr, (4,)),
            (half_arr, (3,)),
            (lower_arr, (3,)),
            (upper_arr, (3,)),
        )
    ):
        return None

    rot = quat_to_rotmat_wxyz(quat_arr)
    local_lower = -half_arr - lower_arr
    local_upper = half_arr + upper_arr
    effective_local_center = 0.5 * (local_lower + local_upper)
    effective_half_size = np.maximum(
        0.5 * (local_upper - local_lower),
        1.0e-5,
    )

    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rot @ np.diag(effective_half_size)
    transform[:3, 3] = center_arr + rot @ effective_local_center
    if not np.all(np.isfinite(transform)):
        return None
    return transform


def _point_transform(position: Any) -> np.ndarray | None:
    pos = np.asarray(position, dtype=np.float64).reshape(-1)
    if pos.shape != (3,) or not np.all(np.isfinite(pos)):
        return None
    transform = np.eye(4, dtype=np.float64)
    transform[:3, 3] = pos
    return transform


def _hidden_transform() -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, 3] = _HIDDEN_TRANSLATION.copy()
    return transform


def _debug_scene(env: Any) -> Any | None:
    sim = getattr(env, "sim", None)
    if sim is not None and hasattr(sim, "get_scene"):
        return sim.get_scene()
    if hasattr(env, "get_scene"):
        return env.get_scene()
    return None


def _debug_context(scene: Any | None) -> Any | None:
    if scene is None:
        return None
    visualizer = getattr(scene, "visualizer", None)
    context = getattr(visualizer, "context", None)
    if context is None or not hasattr(context, "update_debug_objects"):
        return None
    return context
