"""Policy adapters preserve native processors and require explicit task semantics."""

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
