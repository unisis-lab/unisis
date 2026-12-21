"""Unified simulation platform with lazily loaded simulation APIs."""

from importlib import import_module

__all__ = ["Unisis", "PolicyStepSchedule", "simulation_substep"]


def __getattr__(name):
    modules = {
        "Unisis": "unisis.engine.unisis",
        "PolicyStepSchedule": "unisis.engine.policy_schedule",
        "simulation_substep": "unisis.engine.policy_schedule",
    }
    if name not in modules:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(modules[name]), name)
    globals()[name] = value
    return value
