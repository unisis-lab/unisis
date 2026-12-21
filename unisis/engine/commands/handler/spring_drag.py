"""
Spring mouse-drag command handler (Genesis backend).

Unity sends pick / control-point updates; forces are applied each simulation step.
"""

from __future__ import annotations

import logging
from typing import Any, Dict

import numpy as np

from unisis.engine.commands.handler.handler import Handler
from unisis.engine.interaction.spring_drag import (
    SpringDragSession,
    _is_genesis_rigid_scene,
    _resolve_link,
    apply_spring_drag_force,
    begin_spring_drag_session,
)

logger = logging.getLogger(__name__)


class SpringDragHandler(Handler):
    """Mirrors Genesis MouseInteractionPlugin over Unity TCP commands."""

    def __init__(self) -> None:
        self._session: SpringDragSession | None = None
        self._link: Any | None = None
        self._log_counter: int = 0

    @property
    def priority(self) -> int:
        return 8

    @property
    def command_type(self) -> str:
        return "spring_drag"

    def can_handle(self, cmd: dict) -> bool:
        return cmd.get("command_type") == "spring_drag"

    def handle(self, cmd: dict, context: Dict[str, Any]) -> bool:
        scene = context.get("scene")
        if not _is_genesis_rigid_scene(scene):
            return True

        phase = cmd.get("phase", "")
        if phase == "end":
            self._clear()
            return True

        entity_map = context.get("entity_map", {})
        entity_idx = int(cmd.get("entity_idx", -1))
        if entity_idx not in entity_map:
            return False

        entity = entity_map[entity_idx]

        if phase == "start":
            hit = cmd.get("hit_point")
            normal = cmd.get("surface_normal")
            if hit is None or normal is None or len(hit) < 3 or len(normal) < 3:
                return False

            logger.info(f"[SpringDrag] start entity={entity_idx} link={cmd.get('link_idx_local', 0)} "
                f"hit={hit[:3]}")

            link_idx_local = int(cmd.get("link_idx_local", 0))
            spring_const = float(cmd.get("spring_const", 1000.0))
            session = begin_spring_drag_session(
                entity,
                scene,
                link_idx_local=link_idx_local,
                hit_point_genesis=np.asarray(hit, dtype=np.float64),
                surface_normal_genesis=np.asarray(normal, dtype=np.float64),
                spring_const=spring_const,
            )
            if session is None:
                self._clear()
                return False

            session.control_point_genesis = np.asarray(hit, dtype=np.float64).reshape(3)
            self._session = session
            self._link = _resolve_link(entity, link_idx_local)
            return True

        if phase == "rotate_plane":
            if self._session is None:
                return True
            delta = float(cmd.get("plane_rotation_delta", 0.0))
            self._session.plane_rotation_angle += delta
            return True

        if phase == "update":
            control = cmd.get("control_point")
            if control is None or len(control) < 3:
                return False
            if self._session is None or self._link is None:
                return False

            control_arr = np.asarray(control, dtype=np.float64).reshape(3)
            if not np.isfinite(control_arr).all():
                return True
            self._session.control_point_genesis = control_arr
            self._log_counter += 1
            if self._log_counter % 60 == 1:
                logger.info(f"[SpringDrag] update entity={entity_idx} control={control[:3]}")
            return True

        return False

    def apply_active_forces(self, scene: Any) -> None:
        """Re-apply last control point when no new Unity packet arrived this step."""
        if (
            self._session is None
            or self._link is None
            or self._session.control_point_genesis is None
        ):
            return
        if not _is_genesis_rigid_scene(scene):
            return
        dt = float(getattr(scene.sim, "dt", 0.01))
        ok = apply_spring_drag_force(
            self._link,
            self._session,
            self._session.control_point_genesis,
            dt,
        )
        if not ok:
            logger.warning("[SpringDrag] aborted active session (invalid state or force clamp)")
            self._clear()

    def _clear(self) -> None:
        self._session = None
        self._link = None
