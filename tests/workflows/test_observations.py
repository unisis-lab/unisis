import numpy as np
import pytest

from unisis.workflows.errors import WorkflowError
from unisis.workflows.observations import policy_observation
from unisis.workflows.tasks.base import TaskContract


def test_privileged_fields_are_not_exposed_to_policy_or_mutated():
    contract = TaskContract(
        robot="test",
        control_mode="joint",
        action_names=("joint",),
        action_units=("rad",),
        action_low=(-1,),
        action_high=(1,),
        control_hz=20,
        state_names=("joint",),
        cameras={},
        language_required=True,
    )
    observation = {
        "observation.state": np.array([1.0]),
        "task": "grasp",
        "privileged": {"object_pose": [0, 0, 0]},
        "success": True,
        "sim_state": np.ones(20),
        "observation.images.segmentation": np.zeros((3, 3)),
    }
    projected = policy_observation(observation, contract)
    assert set(projected) == {"observation.state", "task"}
    projected["observation.state"][0] = 9
    assert observation["observation.state"][0] == 1
    with pytest.raises(WorkflowError, match="state"):
        policy_observation({**observation, "observation.state": np.ones(2)}, contract)
    with pytest.raises(WorkflowError, match="instruction"):
        policy_observation({**observation, "task": ""}, contract)
