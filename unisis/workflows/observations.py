"""Project task output onto the declared robot-facing policy observation contract."""

import numpy as np

from .errors import WorkflowError
from .tasks.base import TaskContract


def policy_observation(observation, contract: TaskContract):
    """Copy only declared sensor fields; simulator diagnostics never pass through by default."""
    result = {}
    state_names = contract.state_names
    if state_names:
        state = np.asarray(observation.get("observation.state"))
        if (
            state.shape != (len(state_names),)
            or state.dtype.kind not in "iuf"
            or not np.isfinite(state).all()
        ):
            raise WorkflowError(
                "invalid_observation", "Robot state violates declared contract"
            )
        result["observation.state"] = state.copy()
    for name, shape in contract.cameras.items():
        pixels = np.asarray(observation.get(name))
        if pixels.dtype != np.uint8 or pixels.shape != tuple(shape):
            raise WorkflowError(
                "invalid_observation", f"Robot camera violates contract: {name}"
            )
        result[name] = pixels.copy()
    task = observation.get("task")
    if contract.language_required and (not isinstance(task, str) or not task.strip()):
        raise WorkflowError(
            "invalid_observation", "Policy requires a language task instruction"
        )
    if isinstance(task, str):
        result["task"] = task
    return result
