"""Safe Genesis viewer debug draws (recover from stale node names)."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def genesis_clear_debug_object(scene: Any, node: Any) -> None:
    """Remove one debug node if the scene/context supports it."""
    if scene is None or node is None:
        return
    if hasattr(scene, "clear_debug_object"):
        scene.clear_debug_object(node)
        return
    ctx = getattr(getattr(scene, "visualizer", None), "context", None)
    if ctx is not None and hasattr(ctx, "clear_debug_object"):
        ctx.clear_debug_object(node)


def genesis_draw_debug_line(
    scene: Any,
    start: Any,
    end: Any,
    *,
    radius: float = 0.002,
    color: tuple[float, float, float, float] | tuple[float, float, float] = (1.0, 0.0, 0.0, 0.5),
) -> Any:
    """Draw a debug line; if Genesis still has a stale node, clear and retry once."""
    try:
        return scene.draw_debug_line(start, end, radius=radius, color=color)
    except Exception as exc:
        if "already exists" not in str(exc):
            raise
        if hasattr(scene, "clear_debug_objects"):
            scene.clear_debug_objects()
        return scene.draw_debug_line(start, end, radius=radius, color=color)


def genesis_draw_debug_mesh(scene: Any, mesh: Any, *, T: Any = None, pos: Any = None) -> Any:
    """Draw a debug mesh; if Genesis still has a stale node, clear and retry once."""
    kwargs: dict[str, Any] = {}
    if T is not None:
        kwargs["T"] = T
    elif pos is not None:
        kwargs["pos"] = pos
    try:
        return scene.draw_debug_mesh(mesh, **kwargs)
    except Exception as exc:
        if "already exists" not in str(exc):
            raise
        if hasattr(scene, "clear_debug_objects"):
            scene.clear_debug_objects()
        return scene.draw_debug_mesh(mesh, **kwargs)


def _rasterizer_context(scene: Any) -> Any | None:
    return getattr(getattr(scene, "visualizer", None), "context", None)


def _backend_rigid_entity(entity: Any) -> Any:
    return getattr(entity, "_backend_entity", None) or getattr(entity, "backend_entity", None) or entity


class GenesisEntityVisualHide:
    """Toggle viewer-only visibility of one rigid entity (physics unchanged).

    Hides by making every pyrender material fully transparent and, while hidden,
    collapsing instance poses after each ``scene.step`` so textured meshes that
    ignore material alpha still vanish. Debug markers (probe line, aim disc,
    roll ring) stay visible because they live in ``external_nodes``.
    """

    def __init__(self, scene: Any, entity: Any) -> None:
        self._scene = scene
        self._entity = _backend_rigid_entity(entity)
        self._hidden = False
        self._saved: dict[str, dict[str, Any]] = {}

    @property
    def hidden(self) -> bool:
        return bool(self._hidden)

    def _iter_nodes(self) -> list[Any]:
        ctx = _rasterizer_context(self._scene)
        if ctx is None or not hasattr(ctx, "rigid_nodes"):
            return []
        nodes: list[Any] = []
        for geom in list(getattr(self._entity, "vgeoms", []) or []) + list(
            getattr(self._entity, "geoms", []) or []
        ):
            uid = getattr(geom, "uid", None)
            if uid is None:
                continue
            node = ctx.rigid_nodes.get(uid)
            if node is not None:
                nodes.append(node)
        return nodes

    def set_hidden(self, hidden: bool) -> bool:
        """Apply hide/show. Returns True if at least one mesh node was touched."""
        want = bool(hidden)
        nodes = self._iter_nodes()
        if not nodes:
            self._hidden = want
            return False
        touched = False
        for node in nodes:
            mesh = getattr(node, "mesh", None)
            if mesh is None:
                continue
            for index, prim in enumerate(getattr(mesh, "primitives", []) or []):
                key = f"{id(node)}:{index}"
                mat = getattr(prim, "material", None)
                if want:
                    if key not in self._saved:
                        color = None
                        mode = None
                        texture = None
                        if mat is not None:
                            color = getattr(mat, "baseColorFactor", None)
                            if color is not None:
                                color = list(color)
                            mode = getattr(mat, "alphaMode", None)
                            texture = getattr(mat, "baseColorTexture", None)
                        color0 = getattr(prim, "color_0", None)
                        self._saved[key] = {
                            "color": color,
                            "mode": mode,
                            "texture": texture,
                            "color_0": None if color0 is None else color0.copy(),
                        }
                    if mat is not None:
                        try:
                            mat.baseColorFactor = [0.0, 0.0, 0.0, 0.0]
                            mat.alphaMode = "BLEND"
                            if hasattr(mat, "baseColorTexture"):
                                mat.baseColorTexture = None
                        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                            logger.debug("Debug draw material hide skipped: %s", exc)
                    color0 = getattr(prim, "color_0", None)
                    if color0 is not None:
                        try:
                            color0 = color0.copy()
                            color0[..., 3] = 0
                            prim.color_0 = color0
                        except (AttributeError, IndexError, TypeError, ValueError) as exc:
                            logger.debug("Debug draw color_0 hide skipped: %s", exc)
                else:
                    saved = self._saved.pop(key, None)
                    if saved is None:
                        continue
                    if mat is not None:
                        try:
                            if saved["color"] is not None:
                                mat.baseColorFactor = saved["color"]
                            if saved["mode"] is not None:
                                mat.alphaMode = saved["mode"]
                            if hasattr(mat, "baseColorTexture"):
                                mat.baseColorTexture = saved["texture"]
                        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                            logger.debug("Debug draw material restore skipped: %s", exc)
                    if saved["color_0"] is not None and hasattr(prim, "color_0"):
                        try:
                            prim.color_0 = saved["color_0"]
                        except (AttributeError, TypeError, ValueError) as exc:
                            logger.debug("Debug draw color_0 restore skipped: %s", exc)
                touched = True
        self._hidden = want
        return touched

    def toggle(self) -> bool:
        """Flip visibility; returns the new hidden state."""
        self.set_hidden(not self._hidden)
        return self._hidden

    def collapse_poses_if_hidden(self) -> None:
        """Call after each ``sim.step`` while hidden so pose refresh cannot unhide."""
        if not self._hidden:
            return
        import numpy as np

        ctx = _rasterizer_context(self._scene)
        far = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, -1.0e3],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        for node in self._iter_nodes():
            mesh = getattr(node, "mesh", None)
            if mesh is None:
                continue
            for prim in getattr(mesh, "primitives", []) or []:
                poses = getattr(prim, "poses", None)
                if poses is None:
                    continue
                try:
                    if getattr(poses, "ndim", 0) == 3:
                        n = int(poses.shape[0])
                        prim.poses = np.tile(far[None, :, :], (n, 1, 1))
                    else:
                        prim.poses = far.copy()
                    if ctx is not None and hasattr(ctx, "jit") and hasattr(ctx, "_scene"):
                        buf = ctx._scene.get_buffer_id(node, "model")
                        model = np.asarray(prim.poses, dtype=np.float32)
                        if model.ndim == 2:
                            model = model[None, ...]
                        ctx.jit.update_buffer(buf, model.transpose((0, 2, 1)))
                except Exception:
                    continue
