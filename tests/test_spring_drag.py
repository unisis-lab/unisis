"""Tests for Genesis spring-drag interaction port."""

import numpy as np

import numpy as np

from unisis.engine.commands.handler.spring_drag import SpringDragHandler
from unisis.engine.interaction.spring_drag import (
    SpringDragSession,
    _clamp_control_point_step,
    _clamp_pos_error,
)


def test_spring_drag_handler_routes_command_type():
    h = SpringDragHandler()
    assert h.can_handle({"command_type": "spring_drag", "phase": "end"})
    assert not h.can_handle({"command_type": "drag_entity"})


def test_clamp_control_point_step_limits_mouse_teleport():
    session = SpringDragSession(
        entity_idx=0,
        link_idx_local=0,
        held_point_local=np.zeros(3),
        surface_normal=np.array([0.0, 0.0, 1.0]),
        control_point_genesis=np.zeros(3),
    )
    jumped = np.array([5.0, 0.0, 0.0])
    out = _clamp_control_point_step(session, jumped)
    assert np.linalg.norm(out - session.control_point_genesis) <= 0.25 + 1e-9


def test_clamp_pos_error_limits_spring_extension():
    err = np.array([2.0, 0.0, 0.0])
    out = _clamp_pos_error(err)
    assert np.linalg.norm(out) <= 0.35 + 1e-9


def test_session_dataclass_fields():
    s = SpringDragSession(
        entity_idx=1,
        link_idx_local=0,
        held_point_local=np.zeros(3),
        surface_normal=np.array([0.0, 0.0, 1.0]),
    )
    s.clear()
    assert s.control_point_genesis is None
