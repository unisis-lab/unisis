"""Finite action set shared by decision backends and the teleop executor."""

from __future__ import annotations

from examples.teleop.agentic.teleop import TeleopAction

TRANSLATION_STEP_M = 0.005

_STEP_MM = f"{TRANSLATION_STEP_M * 1000:g} mm"

# These strings are the option text Laya scores against the state, not console copy. Each one
# states the world axis it moves along and the sign of the offset that axis closes, which is the
# signal a per-option scorer can match; a "use the offsets" directive in the instruction is not
# policy. Keep them short: the whole question head is capped at `head_max_len` tokens (256 for
# the current checkpoint) and, when the options overflow it, the instruction is what gets cut.
# Axis convention: forward=+X, left=+Y, up=+Z (see _DIRECTIONS below).
ACTION_DESCRIPTIONS: dict[str, str] = {
    "forward": f"Translate {_STEP_MM} along world +X, closing a positive X offset.",
    "back": f"Translate {_STEP_MM} along world -X, closing a negative X offset.",
    "left": f"Translate {_STEP_MM} along world +Y, closing a positive Y offset.",
    "right": f"Translate {_STEP_MM} along world -Y, closing a negative Y offset.",
    "up": f"Translate {_STEP_MM} along world +Z, closing a positive Z offset.",
    "down": f"Translate {_STEP_MM} along world -Z, closing a negative Z offset.",
    "open": "Open the gripper fingers without translating.",
    "close": "Close the gripper fingers without translating.",
    "hold": "Keep the current targets; no move closes a gap.",
}

_DIRECTIONS: dict[str, tuple[float, float, float]] = {
    "forward": (TRANSLATION_STEP_M, 0.0, 0.0),
    "back": (-TRANSLATION_STEP_M, 0.0, 0.0),
    "left": (0.0, TRANSLATION_STEP_M, 0.0),
    "right": (0.0, -TRANSLATION_STEP_M, 0.0),
    "up": (0.0, 0.0, TRANSLATION_STEP_M),
    "down": (0.0, 0.0, -TRANSLATION_STEP_M),
}


def to_teleop_action(action_id: str) -> TeleopAction:
    """Map a validated discrete action to the existing controller interface."""
    if action_id in _DIRECTIONS:
        return TeleopAction(delta_xyz=_DIRECTIONS[action_id])
    if action_id in ("open", "close"):
        return TeleopAction(gripper=action_id)
    if action_id == "hold":
        return TeleopAction()
    raise ValueError(f"Unknown teleop action: {action_id!r}")
