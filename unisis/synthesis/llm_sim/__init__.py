"""Deprecated LLM-driven synthesis pipeline for scenes, tasks, and subtasks.

This package is kept only for historical reference and compatibility with older
experiments. New work should not depend on it.
"""

from __future__ import annotations

import warnings

warnings.warn(
    "`unisis.synthesis.llm_sim` is deprecated and kept only for historical "
    "reference. New synthesis work should use the maintained primitives under "
    "`unisis.synthesis.utils` instead.",
    DeprecationWarning,
    stacklevel=2,
)

from .config import LLMSimConfig
from .generator import (
    GenerationTrace,
    generate_bundle,
    generate_scene,
    generate_subtask_api_code,
    generate_subtasks,
    generate_task,
)
from .query import OpenAIClient
from .schema import SceneSpec, SubtaskCodeSpec, SubtaskSpec, TaskSpec
from .verifier import ValidationResult, verify_generation_bundle

__all__ = [
    "LLMSimConfig",
    "GenerationTrace",
    "generate_bundle",
    "generate_scene",
    "generate_subtask_api_code",
    "generate_subtasks",
    "generate_task",
    "OpenAIClient",
    "SceneSpec",
    "SubtaskCodeSpec",
    "SubtaskSpec",
    "TaskSpec",
    "ValidationResult",
    "verify_generation_bundle",
]
