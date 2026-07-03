"""Colored terminal logging for the task agent (LLM I/O, tools, evaluation)."""

from __future__ import annotations

import json
import sys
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


def _prefix(tag: str, color: str) -> str:
    return _c(f"[TaskAgent:{tag}]", _BOLD, color)


def _pretty_json(data: Any, *, max_chars: int = 12000) -> str:
    try:
        text = json.dumps(data, indent=2, ensure_ascii=False)
    except TypeError:
        text = str(data)
    if len(text) > max_chars:
        text = text[:max_chars] + f"\n... ({len(text) - max_chars} chars truncated)"
    return text


def log_header(msg: str) -> None:
    line = "═" * min(72, max(40, len(msg) + 4))
    print(_c(line, _DIM), flush=True)
    print(f"{_prefix('RUN', _CYAN)} {_c(msg, _BOLD, _WHITE)}", flush=True)
    print(_c(line, _DIM), flush=True)
    _log_gap()


def _scope_text(scope: str = "") -> str:
    scope = str(scope or "").strip()
    return f"[{scope}] " if scope else ""


def _log_gap() -> None:
    print(flush=True)


def log_info(msg: str, *, scope: str = "") -> None:
    print(f"{_prefix('INFO', _CYAN)} {_scope_text(scope)}{msg}", flush=True)
    _log_gap()


def log_scene_context(scene: dict[str, Any]) -> None:
    print(f"{_prefix('SCENE', _BLUE)} task={scene.get('task_text')!r}", flush=True)
    print(
        f"{_prefix('SCENE', _BLUE)} objects={scene.get('manipulable_objects')}",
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
        print(
            f"{_prefix('SCENE', _BLUE)} positions={_c(positions_text, _DIM)}",
            flush=True,
        )
    _log_gap()


def log_llm_request(
    phase: str,
    *,
    system: str,
    user: str,
    history: list[dict[str, str]] | None = None,
) -> None:
    print(f"{_prefix('LLM→IN', _MAGENTA)} phase={phase}", flush=True)
    print(_c("--- system ---", _BOLD, _MAGENTA), flush=True)
    print(_c(system.strip(), _DIM), flush=True)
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
            print(_c(content, color), flush=True)
    print(_c("--- user (current) ---", _BOLD, _MAGENTA), flush=True)
    print(_c(user.strip(), _WHITE), flush=True)
    _log_gap()


def log_llm_stream_start(phase: str) -> None:
    print(f"{_prefix('LLM←OUT', _GREEN)} phase={phase} streaming:", flush=True)
    _log_gap()


def log_llm_stream_token(token: str) -> None:
    sys.stdout.write(_c(token, _GREEN))
    sys.stdout.flush()


def log_llm_stream_end() -> None:
    print(flush=True)
    _log_gap()


def log_llm_response(phase: str, raw_text: str) -> None:
    """Pretty-print full response (non-streaming callers only)."""
    print(f"{_prefix('LLM←OUT', _GREEN)} phase={phase}", flush=True)
    body = raw_text.strip()
    try:
        parsed = json.loads(body)
        body = json.dumps(parsed, indent=2, ensure_ascii=False)
    except json.JSONDecodeError:
        pass
    print(_c(body, _GREEN), flush=True)
    _log_gap()


def _format_summary_text(text: str) -> str:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return text
    return json.dumps(parsed, indent=2, ensure_ascii=False)


def log_adjustment_zh(text: str, *, scope: str = "") -> None:
    t = str(text or "").strip()
    if not t:
        return
    print(f"{_prefix('思路', _CYAN)} {_scope_text(scope)}".rstrip(), flush=True)
    print(_c(_format_summary_text(t), _WHITE), flush=True)
    _log_gap()


def log_revise_analysis(label: str, text: str, *, scope: str = "") -> None:
    t = str(text or "").strip()
    if not t:
        return
    print(
        f"{_prefix(label, _CYAN)} {_scope_text(scope)}".rstrip(),
        flush=True,
    )
    print(_c(t, _WHITE), flush=True)
    _log_gap()


def log_plan_summary(summary: str, primitives: list[dict[str, Any]]) -> None:
    print(f"{_prefix('PLAN', _CYAN)}", flush=True)
    print(_c(_format_summary_text(str(summary)), _WHITE), flush=True)
    for i, primitive in enumerate(primitives):
        tool = primitive.get("tool", "?")
        params = primitive.get("params", {})
        note = primitive.get("note", "")
        print(
            f"{_prefix('PLAN', _CYAN)}   {i + 1}. {_c(tool, _BOLD, _YELLOW)} "
            f"params={params}  {_c(note, _DIM)}",
            flush=True,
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
        f"{_prefix('EXEC', _YELLOW)} {_scope_text(scope)}primitive {index}/{total}: "
        f"{_c(tool, _BOLD, _YELLOW)} ({note})",
        flush=True,
    )
    _log_gap()


def log_tool_ok(elapsed_s: float, *, scope: str = "") -> None:
    print(
        f"{_prefix('EXEC', _GREEN)} {_scope_text(scope)}  ok ({elapsed_s}s)", flush=True
    )
    _log_gap()


def log_tool_fail(
    error: str,
    *,
    scope: str = "",
    traceback_text: str | None = None,
) -> None:
    print(f"{_prefix('EXEC', _RED)} {_scope_text(scope)}  FAILED: {error}", flush=True)
    if traceback_text:
        print(f"{_prefix('TRACE', _RED)} {_scope_text(scope)}", flush=True)
        print(
            traceback_text,
            end="" if traceback_text.endswith("\n") else "\n",
            flush=True,
        )
    _log_gap()


def log_primitive_pass(
    primitive_index: int,
    tool: str,
    evaluation: dict[str, Any],
    *,
    event: str = "check",
    scope: str = "",
) -> None:
    check = str(evaluation.get("check", "?"))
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
        f"{_prefix(tag, _GREEN)} {_scope_text(scope)}primitive {primitive_index + 1} {tool} "
        f"{_c('PASS', _BOLD, _GREEN)} check={check} reason={reason}{extra}"
    )
    if metrics:
        line += f" {metrics}"
    print(_c("─" * 48, _GREEN), flush=True)
    print(line, flush=True)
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
    check = str(primitive_check.get("check", "?"))
    sep = _c("!" * 64, _BOLD, _RED)
    print(sep, flush=True)
    print(
        f"{_prefix('判定失败', _RED)} {_scope_text(scope)}{_c(event, _BOLD, _RED)} "
        f"primitive {primitive_index + 1} tool={tool}",
        flush=True,
    )
    print(
        f"{_prefix('判定失败', _RED)} check={check} reason={_c(reason, _BOLD, _RED)}",
        flush=True,
    )
    for line in _failure_metrics_lines(primitive_check):
        print(f"{_prefix('判定失败', _RED)}   {line}", flush=True)
    if primitive_params:
        print(
            f"{_prefix('判定失败', _RED)}   params={primitive_params}",
            flush=True,
        )
    geom = primitive_check.get("geometry") or {}
    for hint in geom.get("hints_zh") or geom.get("hints") or []:
        print(f"{_prefix('判定失败', _RED)}   {_c(str(hint), _YELLOW)}", flush=True)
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
        f"{_prefix('RECHECK', _CYAN)} {_scope_text(scope)}"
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
        f"{_prefix('修订', _YELLOW)} {_scope_text(scope)}"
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


def log_evaluation(evaluation: dict[str, Any]) -> None:
    if evaluation.get("success"):
        print(_c("─" * 48, _GREEN), flush=True)
        print(
            f"{_prefix('EVAL', _GREEN)} {_c('PASS', _BOLD, _GREEN)} "
            f"reason={evaluation.get('reason')} "
            f"xy={evaluation.get('xy_distance_m')} "
            f"z_rel={evaluation.get('z_relative_m')}",
            flush=True,
        )
        print(_c("─" * 48, _GREEN), flush=True)
        _log_gap()
        return
    _emit_primitive_failure(
        event="final",
        primitive_index=-1,
        tool="settle",
        primitive_check=evaluation,
    )
