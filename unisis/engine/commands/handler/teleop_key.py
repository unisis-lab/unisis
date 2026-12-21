"""Unity → Unisis keyboard teleop bridge (focus can stay on Unity Game view)."""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Optional

from unisis.engine.commands.handler.handler import Handler

logger = logging.getLogger(__name__)

TeleopKeyCallback = Callable[[dict], None]


class TeleopKeyHandler(Handler):
    """Handles ``{"command_type":"teleop_key","key":"i","phase":"hold|press|release"}``."""

    def __init__(self, on_teleop_key: Optional[TeleopKeyCallback] = None) -> None:
        self._on_teleop_key = on_teleop_key

    def set_callback(self, on_teleop_key: Optional[TeleopKeyCallback]) -> None:
        self._on_teleop_key = on_teleop_key

    def can_handle(self, cmd: dict) -> bool:
        if not isinstance(cmd, dict):
            return False
        kind = cmd.get("command_type") or cmd.get("type")
        return kind == "teleop_key"

    def handle(self, cmd: dict, context: Dict[str, Any]) -> bool:
        cb = self._on_teleop_key
        if cb is None:
            callbacks = context.get("callbacks") if isinstance(context, dict) else None
            if isinstance(callbacks, dict):
                cb = callbacks.get("on_teleop_key")
        if not callable(cb):
            return False
        try:
            cb(cmd)
            return True
        except Exception as exc:
            logger.warning(f"[TeleopKeyHandler] callback failed: {exc}")
            return False

    @property
    def priority(self) -> int:
        return 8

    @property
    def command_type(self) -> str:
        return "teleop_key"
