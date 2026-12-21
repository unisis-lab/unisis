"""Standard workflow policy adapters (``unisis.policy.v1`` typed gRPC + profile isolation).

Preserves native processors and requires explicit task semantics for
``unisis collect``, ``unisis train``, and ``unisis eval``. Do not mix endpoints
with :mod:`unisis.policies.json_rpc` (``unisis.json_policy``) or
:mod:`unisis.policies.lerobot_async` (legacy LeRobot 0.6.1).
"""

from ..errors import WorkflowError
from .config import PolicySpec
from .lerobot import LeRobotPolicy


def load_policy(spec: PolicySpec, task_contract, *, stopping=None):
    if spec.endpoint is not None:
        from .rpc import RemotePolicy

        return RemotePolicy(spec, task_contract, stopping=stopping)
    if spec.runtime is not None:
        from .rpc import SubprocessPolicy

        return SubprocessPolicy(spec, task_contract, stopping=stopping)
    if spec.provider != "lerobot":
        raise WorkflowError(
            "unsupported_adapter", f"Unsupported policy: {spec.provider}"
        )
    return make_lerobot_policy(spec, task_contract)


def make_lerobot_policy(spec: PolicySpec, task_contract):
    return LeRobotPolicy(
        path=spec.path,
        revision=spec.revision,
        device=spec.device,
        execution_horizon=spec.execution_horizon,
        contract=spec.contract,
        task_contract=task_contract,
        local_files_only=spec.local_files_only,
        options=spec.options,
    )


__all__ = ["LeRobotPolicy", "load_policy"]
