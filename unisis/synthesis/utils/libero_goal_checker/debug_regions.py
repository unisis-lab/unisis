from __future__ import annotations

from typing import Any

import numpy as np

from .object_states import LiberoDebugRegion

_HIDDEN_TRANSLATION = np.array([1.0e6, 1.0e6, 1.0e6], dtype=np.float64)
_IN_COLOR = (0.1, 0.85, 0.35, 0.28)
_ON_COLOR = (1.0, 0.62, 0.12, 0.32)


def begin_libero_debug_region_update(env: Any) -> None:
    setattr(env, "_libero_goal_debug_active_region_keys", [])


def draw_libero_debug_region(
    env: Any,
    *,
    key: str,
    region: LiberoDebugRegion | None,
) -> None:
    if region is None:
        return
    try:
        scene = _debug_scene(env)
        context = _debug_context(scene)
        if scene is None or context is None:
            return

        node = _ensure_debug_region_node(env, scene, key, region.relation)
        if node is None:
            return

        transform = _region_transform(region)
        if transform is None:
            return

        active_keys = getattr(env, "_libero_goal_debug_active_region_keys", None)
        if isinstance(active_keys, list):
            active_keys.append(key)
        context.update_debug_objects((node,), (transform,))
    except Exception:
        return


def end_libero_debug_region_update(env: Any) -> None:
    try:
        scene = _debug_scene(env)
        context = _debug_context(scene)
        if context is None:
            return
        nodes = getattr(env, "_libero_goal_debug_region_nodes", None)
        if not isinstance(nodes, dict):
            return
        active = set(getattr(env, "_libero_goal_debug_active_region_keys", ()) or ())
        stale_nodes = [node for key, node in nodes.items() if key not in active]
        if stale_nodes:
            hidden = hidden_transform()
            context.update_debug_objects(
                tuple(stale_nodes),
                tuple(hidden for _ in stale_nodes),
            )
    except Exception:
        return


def hidden_transform() -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, 3] = _HIDDEN_TRANSLATION.copy()
    return transform


def _ensure_debug_region_node(
    env: Any,
    scene: Any,
    key: str,
    relation: str,
) -> Any | None:
    nodes = getattr(env, "_libero_goal_debug_region_nodes", None)
    if nodes is None:
        nodes = {}
        setattr(env, "_libero_goal_debug_region_nodes", nodes)
    node = nodes.get(key)
    if node is not None:
        return node
    if not hasattr(scene, "draw_debug_mesh"):
        return None

    mesh = _make_box_mesh(_debug_region_color(relation))
    node = scene.draw_debug_mesh(mesh, T=hidden_transform())
    nodes[key] = node
    return node


def _make_box_mesh(color: tuple[float, float, float, float]) -> Any:
    import trimesh

    mesh = trimesh.creation.box(extents=(2.0, 2.0, 2.0))
    color_u8 = np.clip(np.asarray(color, dtype=np.float64), 0.0, 1.0) * 255.0
    mesh.visual.face_colors = np.tile(
        color_u8.astype(np.uint8),
        (len(mesh.faces), 1),
    )
    return mesh


def _debug_region_color(relation: str) -> tuple[float, float, float, float]:
    if relation.lower() == "on":
        return _ON_COLOR
    return _IN_COLOR


def _region_transform(region: LiberoDebugRegion) -> np.ndarray | None:
    center = np.asarray(region.center, dtype=np.float64).reshape(-1)
    rotmat = np.asarray(region.rotmat, dtype=np.float64).reshape(3, 3)
    half_size = np.asarray(region.half_size, dtype=np.float64).reshape(-1)
    if center.shape != (3,) or half_size.shape != (3,):
        return None
    half_size = np.maximum(half_size, 1.0e-5)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotmat @ np.diag(half_size)
    transform[:3, 3] = center
    if not np.all(np.isfinite(transform)):
        return None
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
