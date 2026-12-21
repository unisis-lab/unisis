"""Reset scene command from Unity → Unisis.reset_scene()."""
import logging
from typing import Any, Dict

from unisis.engine.commands.handler.handler import Handler

logger = logging.getLogger(__name__)


class ResetSceneHandler(Handler):
    def can_handle(self, cmd: dict) -> bool:
        return cmd.get("command_type") == "reset_scene"

    def handle(self, cmd: dict, context: Dict[str, Any]) -> bool:
        unisis = context.get("unisis")
        if unisis is not None and hasattr(unisis, "reset_scene"):
            reset_step = cmd.get("reset_step_count", True)
            if isinstance(reset_step, str):
                reset_step = reset_step.lower() not in ("0", "false", "no")
            unisis.reset_scene(reset_step_count=bool(reset_step))
            logger.info("[ResetSceneHandler] reset_scene completed (Unity button)")
            return True

        callbacks = context.get("callbacks") or {}
        cb = callbacks.get("on_reset_scene")
        if cb is not None:
            cb(cmd)
            logger.info("[ResetSceneHandler] reset_scene via on_reset_scene callback")
            return True

        logger.warning("[ResetSceneHandler] reset_scene ignored: no unisis instance in context")
        return False

    @property
    def priority(self) -> int:
        return 12

    @property
    def command_type(self) -> str:
        return "reset_scene"
