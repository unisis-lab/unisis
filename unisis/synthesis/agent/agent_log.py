"""Colored terminal logging for the task agent (LLM I/O, tools, evaluation)."""

from __future__ import annotations

import json
import os
import shutil
import sys
import textwrap
from typing import Any

# ANSI colors (disabled when stdout is not a TTY or UNISIS_AGENT_LOG_NO_COLOR=1).
_RESET = "\033[0m"
_BOLD = "\033[1m"
_DIM = "\033[2m"
_CYAN = "\033[36m"
_BLUE = "\033[34m"
_MAGENTA = "\033[35m"
_GREEN = "\033[32m"
_YELLOW = "\033[33m"
_RED = "\033[31m"
_WHITE = "\033[37m"

_LOG_LEVELS = {
    "debug": 10,
    "info": 20,
}


def color_enabled() -> bool:
    import os

    if os.environ.get("UNISIS_AGENT_LOG_NO_COLOR", "").strip() in ("1", "true", "yes"):
        return False
    return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


def _c(text: str, *codes: str) -> str:
    if not color_enabled():
        return text
    prefix = "".join(codes)
    return f"{prefix}{text}{_RESET}"


def normalize_log_level(level: str | None = None) -> str:
    raw = (level or os.environ.get("UNISIS_AGENT_LOG_LEVEL", "info")).strip().lower()
    if raw not in _LOG_LEVELS:
        allowed = ", ".join(sorted(_LOG_LEVELS))
        raise ValueError(
            f"Unsupported agent log level {raw!r}; expected one of: {allowed}"
        )
    return raw


def is_level_enabled(configured_level: str, event_level: str) -> bool:
    configured = _LOG_LEVELS[normalize_log_level(configured_level)]
    event = _LOG_LEVELS[normalize_log_level(event_level)]
    return event >= configured


def _layer_name(scope: str = "") -> str:
    scope = str(scope or "").strip()
    return scope if scope else "Task"


def _prefix(tag: str, color: str, *, scope: str = "") -> str:
    return _c(f"[{_layer_name(scope)}:{tag}]", _BOLD, color)


def _phase_scope(phase: str) -> str:
    phase = str(phase or "")
    if phase.startswith("primitive_") or phase in {"revise_primitive"}:
        return "Primitive"
    if phase.startswith("subtask_") or phase in {"resolve_and_plan"}:
        return "Subtask"
    return "Task"


def _log_width() -> int | None:
    raw = os.environ.get("UNISIS_AGENT_LOG_WIDTH", "120").strip()
    try:
        configured = int(raw)
    except ValueError:
        configured = 120
    if configured <= 0:
        return None
    terminal_width = shutil.get_terminal_size((configured, 20)).columns
    return max(60, min(configured, terminal_width))


def _print_wrapped(
    text: str,
    *,
    prefix: str = "",
    color: str = "",
    subsequent_indent: str = "  ",
) -> None:
    width = _log_width()
    if width is None:
        print(f"{prefix}{_c(text, color) if color else text}", flush=True)
        return

    first_prefix = prefix
    next_prefix = " " * len(prefix) + subsequent_indent
    for raw_line in str(text).splitlines() or [""]:
        if not raw_line:
            print(first_prefix, flush=True)
            first_prefix = next_prefix
            continue
        line_width = max(20, width - len(first_prefix))
        wrapped = textwrap.wrap(
            raw_line,
            width=line_width,
            break_long_words=False,
            break_on_hyphens=False,
        ) or [raw_line]
        for part in wrapped:
            body = _c(part, color) if color else part
            print(f"{first_prefix}{body}", flush=True)
            first_prefix = next_prefix


def _pretty_json(data: Any, *, max_chars: int = 12000) -> str:
    try:
        text = json.dumps(data, indent=2, ensure_ascii=False)
    except TypeError:
        text = str(data)
    if len(text) > max_chars:
        text = text[:max_chars] + f"\n... ({len(text) - max_chars} chars truncated)"
    return text


def log_header(msg: str, *, scope: str = "") -> None:
    line = "═" * min(72, max(40, len(msg) + 4))
    print(_c(line, _DIM), flush=True)
    print(f"{_prefix('RUN', _CYAN, scope=scope)} {_c(msg, _BOLD, _WHITE)}", flush=True)
    print(_c(line, _DIM), flush=True)
    _log_gap()


def _log_gap() -> None:
    print(flush=True)


def log_info(msg: str, *, scope: str = "") -> None:
    _print_wrapped(
        str(msg),
        prefix=f"{_prefix('INFO', _CYAN, scope=scope)} ",
    )
    _log_gap()


def log_debug(msg: str, *, scope: str = "") -> None:
    _print_wrapped(
        str(msg),
        prefix=f"{_prefix('DEBUG', _DIM, scope=scope)} ",
        color=_DIM,
    )
    _log_gap()


def log_scene_context(scene: dict[str, Any]) -> None:
    print(
        f"{_prefix('SCENE', _BLUE, scope='Task')} task={scene.get('task_text')!r}",
        flush=True,
    )
    print(
        f"{_prefix('SCENE', _BLUE, scope='Task')} objects={scene.get('manipulable_objects')}",
        flush=True,
    )
    positions = scene.get("object_positions") or {}
    if positions:
        rounded_positions: dict[str, Any] = {}
        for name, value in positions.items():
            if isinstance(value, (list, tuple)):
                rounded_positions[str(name)] = [
                    round(float(item), 4) if isinstance(item, (int, float)) else item
                    for item in value
                ]
            else:
                rounded_positions[str(name)] = value
        positions_text = json.dumps(
            rounded_positions,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        _print_wrapped(
            f"positions={positions_text}",
            prefix=f"{_prefix('SCENE', _BLUE, scope='Task')} ",
            color=_DIM,
        )
    _log_gap()


def log_llm_request(
    phase: str,
    *,
    system: str,
    user: str,
    history: list[dict[str, str]] | None = None,
) -> None:
    scope = _phase_scope(phase)
    print(f"{_prefix('LLM→IN', _MAGENTA, scope=scope)} phase={phase}", flush=True)
    print(_c("--- system ---", _BOLD, _MAGENTA), flush=True)
    _print_wrapped(system.strip(), color=_DIM)
    if history:
        print(
            _c(f"--- history ({len(history)} messages) ---", _BOLD, _MAGENTA),
            flush=True,
        )
        for index, message in enumerate(history):
            role = str(message.get("role", "?"))
            content = str(message.get("content", "")).strip()
            color = _WHITE if role == "user" else _GREEN
            print(_c(f"[{index}] {role}:", _BOLD, _DIM), flush=True)
            _print_wrapped(content, color=color)
    print(_c("--- user (current) ---", _BOLD, _MAGENTA), flush=True)
    _print_wrapped(user.strip(), color=_WHITE)
    _log_gap()


def log_llm_stream_start(phase: str) -> None:
    print(
        f"{_prefix('LLM←OUT', _GREEN, scope=_phase_scope(phase))} "
        f"phase={phase} streaming:",
        flush=True,
    )
    _log_gap()


def log_llm_stream_token(token: str) -> None:
    sys.stdout.write(_c(token, _GREEN))
    sys.stdout.flush()


def log_llm_stream_end() -> None:
    print(flush=True)
    _log_gap()


def log_llm_response(phase: str, raw_text: str) -> None:
    """Pretty-print full response (non-streaming callers only)."""
    print(
        f"{_prefix('LLM←OUT', _GREEN, scope=_phase_scope(phase))} phase={phase}",
        flush=True,
    )
    body = raw_text.strip()
    try:
        parsed = json.loads(body)
        body = json.dumps(parsed, indent=2, ensure_ascii=False)
    except json.JSONDecodeError:
        pass
    _print_wrapped(body, color=_GREEN)
    _log_gap()


def _format_summary_text(text: str) -> str:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return text
    return json.dumps(parsed, indent=2, ensure_ascii=False)


def log_adjustment(text: str, *, scope: str = "") -> None:
    t = str(text or "").strip()
    if not t:
        return
    print(f"{_prefix('Reasoning', _CYAN, scope=scope)}", flush=True)
    _print_wrapped(_format_summary_text(t), color=_WHITE)
    _log_gap()


def log_revise_analysis(label: str, text: str, *, scope: str = "") -> None:
    t = str(text or "").strip()
    if not t:
        return
    print(
        f"{_prefix(label, _CYAN, scope=scope)}",
        flush=True,
    )
    _print_wrapped(t, color=_WHITE)
    _log_gap()


def log_plan_summary(
    summary: str,
    primitives: list[dict[str, Any]],
    *,
    scope: str = "",
) -> None:
    print(f"{_prefix('PLAN', _CYAN, scope=scope)}", flush=True)
    _print_wrapped(_format_summary_text(str(summary)), color=_WHITE)
    for i, primitive in enumerate(primitives):
        tool = primitive.get("tool", "?")
        params = primitive.get("params", {})
        note = primitive.get("note", "")
        line = f"{i + 1}. {tool} params={params}"
        if note:
            line += f"  {note}"
        _print_wrapped(
            line,
            prefix=f"{_prefix('PLAN', _CYAN, scope=scope)}   ",
            color=_YELLOW,
        )
    _log_gap()


def log_tool_start(
    index: int,
    total: int,
    tool: str,
    note: str,
    *,
    scope: str = "",
) -> None:
    print(
        f"{_prefix('EXEC', _YELLOW, scope=scope)} primitive {index}/{total}: "
        f"{_c(tool, _BOLD, _YELLOW)} ({note})",
        flush=True,
    )
    _log_gap()


def log_tool_ok(elapsed_s: float, *, scope: str = "") -> None:
    print(
        f"{_prefix('EXEC', _GREEN, scope=scope)} ok ({elapsed_s}s)",
        flush=True,
    )
    _log_gap()


def log_tool_fail(
    error: str,
    *,
    scope: str = "",
    traceback_text: str | None = None,
) -> None:
    _print_wrapped(
        f"FAILED: {error}",
        prefix=f"{_prefix('EXEC', _RED, scope=scope)} ",
        color=_RED,
    )
    if traceback_text:
        print(f"{_prefix('TRACE', _RED, scope=scope)}", flush=True)
        _print_wrapped(traceback_text.rstrip("\n"), color=_RED)
    _log_gap()


def log_primitive_pass(
    primitive_index: int,
    tool: str,
    evaluation: dict[str, Any],
    *,
    event: str = "check",
    scope: str = "",
) -> None:
    reason = str(evaluation.get("reason", "OK"))
    tag = {"check": "CHECK", "recheck": "RECHECK", "recheck_skip": "RECHECK"}.get(
        event, "CHECK"
    )
    extra = ""
    if event == "recheck" and "recheck_delay_s" in evaluation:
        extra = f" after {evaluation['recheck_delay_s']}s"
    if event == "recheck_skip":
        extra = " (superseded by later primitive)"
    metrics = " ".join(_failure_metrics_lines(evaluation))
    line = (
        f"{_prefix(tag, _GREEN, scope=scope)} primitive {primitive_index + 1} {tool} "
        f"{_c('PASS', _BOLD, _GREEN)} reason={reason}{extra}"
    )
    if metrics:
        line += f" {metrics}"
    print(_c("─" * 48, _GREEN), flush=True)
    _print_wrapped(line)
    print(_c("─" * 48, _GREEN), flush=True)
    _log_gap()


def log_primitive_recheck(
    primitive_index: int,
    tool: str,
    evaluation: dict[str, Any],
    *,
    scope: str = "",
) -> None:
    if evaluation.get("success"):
        log_primitive_pass(
            primitive_index, tool, evaluation, event="recheck", scope=scope
        )
        return
    _emit_primitive_failure(
        event="recheck",
        primitive_index=primitive_index,
        tool=tool,
        primitive_check=evaluation,
        scope=scope,
    )


def _failure_metrics_lines(primitive_check: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    for key in (
        "message",
        "ee_object_xy_distance_m",
        "ee_object_distance_m",
        "lift_delta_m",
        "object_z_m",
        "baseline_z_m",
        "xy_distance_m",
        "z_relative_m",
    ):
        if key in primitive_check and primitive_check[key] is not None:
            lines.append(f"{key}={primitive_check[key]}")
    return lines


def _emit_primitive_failure(
    *,
    event: str,
    primitive_index: int,
    tool: str,
    primitive_check: dict[str, Any],
    primitive_params: dict[str, Any] | None = None,
    scope: str = "",
) -> None:
    reason = str(primitive_check.get("reason", "?"))
    sep = _c("!" * 64, _BOLD, _RED)
    print(sep, flush=True)
    print(
        f"{_prefix('Check failed', _RED, scope=scope)} {_c(event, _BOLD, _RED)} "
        f"primitive {primitive_index + 1} tool={tool}",
        flush=True,
    )
    print(
        f"{_prefix('Check failed', _RED, scope=scope)} reason={_c(reason, _BOLD, _RED)}",
        flush=True,
    )
    for line in _failure_metrics_lines(primitive_check):
        _print_wrapped(
            line,
            prefix=f"{_prefix('Check failed', _RED, scope=scope)}   ",
        )
    if primitive_params:
        _print_wrapped(
            f"params={primitive_params}",
            prefix=f"{_prefix('Check failed', _RED, scope=scope)}   ",
        )
    geom = primitive_check.get("geometry") or {}
    for hint in geom.get("hints_zh") or geom.get("hints") or []:
        _print_wrapped(
            str(hint),
            prefix=f"{_prefix('Check failed', _RED, scope=scope)}   ",
            color=_YELLOW,
        )
    print(sep, flush=True)
    _log_gap()


def log_primitive_failure(
    *,
    event: str,
    primitive_index: int,
    tool: str,
    primitive_check: dict[str, Any],
    primitive_params: dict[str, Any] | None = None,
    scope: str = "",
) -> None:
    """Prominent red banner when a primitive-level check fails."""
    _emit_primitive_failure(
        event=event,
        primitive_index=primitive_index,
        tool=tool,
        primitive_check=primitive_check,
        primitive_params=primitive_params,
        scope=scope,
    )


def log_recheck_scheduled(
    primitive_index: int,
    tool: str,
    delay_s: float,
    *,
    scope: str = "",
) -> None:
    print(
        f"{_prefix('RECHECK', _CYAN, scope=scope)} "
        f"primitive {primitive_index + 1} {tool}: "
        f"wait {delay_s}s then re-check (sim keeps running)",
        flush=True,
    )
    _log_gap()


def log_revise_start(
    primitive_index: int,
    tool: str,
    fail_index: int | None = None,
    *,
    scope: str = "",
) -> None:
    loc = f"primitive {primitive_index + 1}"
    if fail_index is not None and fail_index != primitive_index:
        loc = f"primitive {primitive_index + 1} (failed at {fail_index + 1})"
    print(
        f"{_prefix('Revision', _YELLOW, scope=scope)} "
        f"{_c(f'LLM revising {loc} ({tool})...', _BOLD, _YELLOW)}",
        flush=True,
    )
    _log_gap()


def log_primitive_check(
    primitive_index: int,
    tool: str,
    evaluation: dict[str, Any],
    *,
    scope: str = "",
) -> None:
    if evaluation.get("success"):
        log_primitive_pass(
            primitive_index, tool, evaluation, event="check", scope=scope
        )
        return
    _emit_primitive_failure(
        event="immediate",
        primitive_index=primitive_index,
        tool=tool,
        primitive_check=evaluation,
        scope=scope,
    )


def log_evaluation(evaluation: dict[str, Any], *, scope: str = "Subtask") -> None:
    metrics = " ".join(_failure_metrics_lines(evaluation))
    if evaluation.get("success"):
        print(_c("─" * 48, _GREEN), flush=True)
        _print_wrapped(
            f"PASS reason={evaluation.get('reason')} "
            f"xy={evaluation.get('xy_distance_m')} "
            f"z_rel={evaluation.get('z_relative_m')}",
            prefix=f"{_prefix('EVAL', _GREEN, scope=scope)} ",
            color=_GREEN,
        )
        print(_c("─" * 48, _GREEN), flush=True)
        _log_gap()
        return
    line = f"FAIL reason={evaluation.get('reason')}"
    if metrics:
        line += f" {metrics}"
    print(_c("─" * 48, _RED), flush=True)
    _print_wrapped(
        line,
        prefix=f"{_prefix('EVAL', _RED, scope=scope)} ",
        color=_RED,
    )
    print(_c("─" * 48, _RED), flush=True)
    _log_gap()
