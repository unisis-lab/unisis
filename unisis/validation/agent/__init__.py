"""LLM-assisted validation scenario generation (draft YAML under human review)."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from unisis.validation.agent.pipeline import ValidationScenarioAgent

__all__ = ["ValidationScenarioAgent"]


def __getattr__(name: str):
    if name == "ValidationScenarioAgent":
        value = getattr(import_module("unisis.validation.agent.pipeline"), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
