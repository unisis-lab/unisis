"""LLM prompt facade: unified builders and shared language helpers."""

from __future__ import annotations

from unisis.synthesis.agent.prompt.common import slim_tunable_params
from unisis.synthesis.agent.prompt.primitive_revise import (
    RevisePrimitivePrompt,
    build_revise_primitive_prompt,
    system_revise_primitive,
)
from unisis.synthesis.agent.prompt.subtask_plan import (
    SubtaskPlanPrompt,
    build_subtask_plan_prompt,
)

DEFAULT_LLM_OUTPUT_LANGUAGE = "en"

_PLANNING_PHASES = frozenset({"resolve_and_plan"})
_REVISE_PHASES = frozenset({"revise_primitive", "primitive_revise"})


def normalize_llm_output_language(language: str | None) -> str:
    """Map aliases to ``en`` or ``zh``."""
    if not language:
        return "en"
    lang = str(language).strip().lower().replace("_", "-")
    if lang in {"zh", "zh-cn", "chinese", "cn"}:
        return "zh"
    return "en"


def llm_output_language_instruction(
    language: str | None,
    *,
    phase: str | None = None,
) -> str:
    """Return a system-prompt suffix for the requested output language."""
    if normalize_llm_output_language(language) != "zh":
        return ""
    phase_key = str(phase or "").strip().lower()
    if phase_key in _PLANNING_PHASES:
        return ""
    if phase_key in _REVISE_PHASES:
        return (
            "Output language: write scene_analysis, failure_analysis, and any other "
            "natural-language string values in Simplified Chinese (简体中文). "
            "Keep JSON keys, tool names, entity ids, and numeric param values unchanged."
        )
    return ""


def append_llm_output_language(
    system: str,
    language: str | None = None,
    *,
    phase: str | None = None,
) -> str:
    instruction = llm_output_language_instruction(language, phase=phase)
    if not instruction:
        return system
    return f"{system.rstrip()}\n\n{instruction}"


__all__ = [
    "DEFAULT_LLM_OUTPUT_LANGUAGE",
    "RevisePrimitivePrompt",
    "SubtaskPlanPrompt",
    "append_llm_output_language",
    "build_revise_primitive_prompt",
    "build_subtask_plan_prompt",
    "llm_output_language_instruction",
    "normalize_llm_output_language",
    "slim_tunable_params",
    "system_revise_primitive",
]
