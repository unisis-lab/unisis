"""Apply Unity-edited camera sensor poses into Unisis in-memory configs."""

from __future__ import annotations

from typing import Any, Dict

from unisis.engine.commands.handler.handler import Handler


class CameraSensorPoseHandler(Handler):
    """Handles ``{"type":"camera_sensor_pose", ...}`` from Unity."""

    def can_handle(self, cmd: dict) -> bool:
        return isinstance(cmd, dict) and cmd.get("type") == "camera_sensor_pose"

    def handle(self, cmd: dict, context: Dict[str, Any]) -> bool:
        unisis = context.get("unisis")
        if unisis is None:
            return False
        apply_fn = getattr(unisis, "apply_unity_camera_sensor_pose", None)
        if not callable(apply_fn):
            return False
        return bool(apply_fn(cmd))

    @property
    def priority(self) -> int:
        return 5

    @property
    def command_type(self) -> str:
        return "camera_sensor_pose"
