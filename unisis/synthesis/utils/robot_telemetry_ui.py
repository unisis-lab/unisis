from __future__ import annotations

import time
from datetime import datetime
from typing import Any, Callable

from .api.robot_state import describe_robot_telemetry, get_robot_telemetry


class RobotTelemetryUiLogger:
    """Unity ui_log (text) + timeline chart (structured sync messages)."""

    def __init__(
        self,
        sim: Any,
        adapters: dict[str, Any],
        *,
        enabled: bool = True,
        log_interval_s: float = 5.0,
        timeline_interval_s: float = 0.2,
        color: str = "cyan",
        unity_wait_s: float = 15.0,
    ) -> None:
        self._sim = sim
        self._adapters = adapters
        self._enabled = bool(enabled and adapters)
        self._log_interval_s = float(log_interval_s)
        self._timeline_interval_s = float(timeline_interval_s)
        self._color = color
        self._unity_wait_s = unity_wait_s
        self._next_log_at: float | None = None
        self._next_timeline_at: float | None = None
        self._timeline_schema_sent: set[str] = set()
        self._original_step: Callable[..., Any] | None = None

    @property
    def enabled(self) -> bool:
        return self._enabled

    def _unity_is_connected(self) -> bool:
        plugin = getattr(self._sim, "_unity_plugin", None)
        return bool(
            plugin
            and getattr(plugin, "server", None)
            and plugin.server.transport.is_connected()
        )

    def _ui_log(self, text: str) -> None:
        if not self._enabled:
            return
        self._sim.send_ui_log(
            text,
            time=datetime.now().strftime("%H:%M:%S"),
            color=self._color,
        )

    def wait_until_unity_ready(self) -> None:
        if not self._enabled:
            return
        deadline = time.monotonic() + self._unity_wait_s
        while time.monotonic() < deadline and not self._unity_is_connected():
            time.sleep(0.2)

    def publish_schema(self) -> None:
        if not self._enabled:
            return
        schema = describe_robot_telemetry(adapters=self._adapters)
        if not schema:
            self._ui_log("telemetry.schema: no robots")
            return
        for entry in schema:
            robot = entry.get("robot", "?")
            ee = entry.get("end_effector", "?")
            prefix = f"telemetry.schema {robot}.{ee}"
            self._ui_log(f"{prefix} begin")
            dimensions = entry.get("dimensions") or {}
            for name in sorted(dimensions.keys()):
                meta = dimensions[name] or {}
                kind = meta.get("kind", "")
                unit = meta.get("unit", "")
                frame = meta.get("frame", "")
                self._ui_log(f"{prefix} {name} kind={kind} unit={unit} frame={frame}")
            self._ui_log(f"{prefix} end")
        border = time.monotonic()
        self._next_log_at = border + self._log_interval_s
        self._next_timeline_at = border + self._timeline_interval_s
        self._publish_timeline_schema(schema)

    def _publish_timeline_schema(
        self, schema: list[dict[str, Any]] | None = None
    ) -> None:
        if not self._enabled or not self._unity_is_connected():
            return
        if schema is None:
            schema = describe_robot_telemetry(adapters=self._adapters)
        for entry in schema:
            robot = str(entry.get("robot", ""))
            if not robot or robot in self._timeline_schema_sent:
                continue
            ee = str(entry.get("end_effector", ""))
            dimensions = sorted((entry.get("dimensions") or {}).keys())
            if not dimensions:
                continue
            if self._sim.send_ui_robot_telemetry_schema(robot, ee, dimensions):
                self._timeline_schema_sent.add(robot)

    def maybe_publish_log_values(self) -> None:
        if not self._enabled or self._next_log_at is None:
            return
        if time.monotonic() < self._next_log_at:
            return
        samples = get_robot_telemetry(adapters=self._adapters)
        for entry in samples:
            robot = entry.get("robot", "?")
            ee = entry.get("end_effector", "?")
            prefix = f"telemetry {robot}.{ee}"
            self._ui_log(f"{prefix} begin")
            values = entry.get("values") or {}
            for name in sorted(values.keys()):
                value = values[name]
                text = f"{value:.4f}" if isinstance(value, float) else str(value)
                self._ui_log(f"{prefix} {name}={text}")
            self._ui_log(f"{prefix} end")
        self._next_log_at = time.monotonic() + self._log_interval_s

    def maybe_publish_timeline(self) -> None:
        if not self._enabled or self._next_timeline_at is None:
            return
        if time.monotonic() < self._next_timeline_at:
            return
        self._publish_timeline_schema()
        samples = get_robot_telemetry(adapters=self._adapters)
        for entry in samples:
            robot = str(entry.get("robot", ""))
            values_map = entry.get("values") or {}
            if not robot or not values_map:
                continue
            dimensions = sorted(values_map.keys())
            ordered = [float(values_map[name]) for name in dimensions]
            self._sim.send_ui_robot_telemetry(robot, ordered, dimensions=dimensions)
        self._next_timeline_at = time.monotonic() + self._timeline_interval_s

    def maybe_publish_values(self) -> None:
        """Backward-compatible alias for step hook."""
        self.maybe_publish_log_values()
        self.maybe_publish_timeline()

    def install_step_hook(self) -> None:
        if not self._enabled or self._original_step is not None:
            return
        original_step = self._sim.step

        def step_with_telemetry(*args, **kwargs):
            self.maybe_publish_values()
            return original_step(*args, **kwargs)

        self._original_step = original_step
        self._sim.step = step_with_telemetry  # type: ignore[method-assign]


def install_unity_robot_telemetry(
    env: Any,
    *,
    log_prefix: str = "demo",
) -> RobotTelemetryUiLogger | None:
    """Push end-effector curves to UnisisRobotTimelineUi and ui_log over Unity TCP."""
    enable_unity = bool(
        getattr(getattr(env, "config", None), "enable_unity_sync", True)
    )
    if not enable_unity:
        return None
    adapters = dict(getattr(env, "robot_adapters_by_name", {}) or {})
    if not adapters:
        entities = list(getattr(env, "entities_by_name", {}).keys())
        print(
            f"[{log_prefix}] robot telemetry skipped: no robot adapters on env "
            f"(entities={entities})"
        )
        return None
    telemetry = RobotTelemetryUiLogger(env.sim, adapters, enabled=True)
    telemetry.wait_until_unity_ready()
    telemetry.publish_schema()
    telemetry.install_step_hook()
    print(f"[{log_prefix}] robot telemetry adapters: {sorted(adapters.keys())}")
    return telemetry
