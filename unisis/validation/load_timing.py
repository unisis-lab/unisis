"""
Terminal timing logs for scene YAML load (green highlight when supported).

Acceptance metric (e.g. <=5s): parse file into SceneSpec / TaskSpec in Python only.
Does NOT include sim.initialize(), materialize_scene(), or build_scene().
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

_GREEN = "\033[32m"
_BOLD = "\033[1m"
_RESET = "\033[0m"


def terminal_supports_color() -> bool:
    return hasattr(sys.stderr, "isatty") and sys.stderr.isatty()


def format_green(message: str) -> str:
    if not terminal_supports_color():
        return message
    return f"{_GREEN}{_BOLD}{message}{_RESET}"


def log_scene_load(message: str, *, file=None) -> None:
    """Print one green-highlighted scene-load timing line to stderr (keeps stdout clean for JSON)."""
    stream = file if file is not None else sys.stderr
    print(format_green(message), file=stream, flush=True)


def emit_parse_acceptance(
    yaml_path: str | Path,
    total_s: float,
    *,
    yaml_read_s: float | None = None,
    spec_build_s: float | None = None,
    entity_count: int | None = None,
    has_task: bool = False,
) -> None:
    """Green summary: YAML -> SceneSpec/TaskSpec only (no simulation engine build)."""
    path = Path(yaml_path)
    log_scene_load(f"[scene-load] YAML: {path.resolve()}")
    if yaml_read_s is not None:
        log_scene_load(f"[scene-load]   read + yaml.safe_load : {yaml_read_s:.3f} s")
    if spec_build_s is not None:
        log_scene_load(
            f"[scene-load]   SceneSpec/TaskSpec/DSL : {spec_build_s:.3f} s"
        )
    if entity_count is not None:
        log_scene_load(f"[scene-load]   scene entities      : {entity_count}")
    if has_task:
        log_scene_load("[scene-load]   task block parsed   : yes")
    log_scene_load(
        "[scene-load] >>> ACCEPTANCE (parse to code only, no engine build)"
        f": {total_s:.3f} s <<<"
    )


@dataclass
class SceneLoadTimingReport:
    """Collected durations in seconds."""

    yaml_path: str = ""
    yaml_parse_s: float = 0.0
    entity_count: int = 0
    sensor_count: int = 0
    add_entities_s: float = 0.0
    create_scene_s: float = 0.0
    add_sensors_s: float = 0.0
    build_scene_s: float = 0.0
    materialize_total_s: float = 0.0
    engine_initialize_s: Optional[float] = None
    grand_total_s: Optional[float] = None
    extras: dict[str, float] = field(default_factory=dict)

    def emit_summary(self) -> None:
        if self.yaml_path:
            log_scene_load(f"[scene-load] materialize phases ({self.yaml_path})")
        if self.yaml_parse_s > 0.0:
            log_scene_load(
                f"[scene-load]   parse YAML          : {self.yaml_parse_s:.3f} s"
            )
        if self.engine_initialize_s is not None:
            log_scene_load(
                f"[scene-load]   engine initialize : {self.engine_initialize_s:.3f} s"
            )
        log_scene_load(
            f"[scene-load]   add entities ({self.entity_count})"
            f"     : {self.add_entities_s:.3f} s"
        )
        log_scene_load(
            f"[scene-load]   create_scene        : {self.create_scene_s:.3f} s"
        )
        log_scene_load(
            f"[scene-load]   add sensors ({self.sensor_count})"
            f"      : {self.add_sensors_s:.3f} s"
        )
        log_scene_load(
            f"[scene-load]   build_scene         : {self.build_scene_s:.3f} s"
        )
        log_scene_load(
            f"[scene-load]   materialize TOTAL : {self.materialize_total_s:.3f} s"
        )
        log_scene_load(
            "[scene-load] (engine build — not part of parse-only ACCEPTANCE metric)"
        )
        for name, sec in self.extras.items():
            log_scene_load(f"[scene-load]   {name}: {sec:.3f} s")


class PhaseTimer:
    """Simple perf_counter accumulator."""

    def __init__(self) -> None:
        self._t0 = time.perf_counter()

    def elapsed(self) -> float:
        return time.perf_counter() - self._t0

    def split(self) -> float:
        dt = self.elapsed()
        self._t0 = time.perf_counter()
        return dt
