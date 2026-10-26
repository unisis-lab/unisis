"""Stable machine-readable failures shared by local workflows and RPC boundaries."""

from copy import deepcopy
from typing import Literal

from pydantic import ValidationError

ErrorCategory = Literal[
    "configuration", "dependency", "compatibility", "transport", "execution", "storage"
]
CATEGORIES = frozenset(ErrorCategory.__args__)

# Codes remain the precise discriminator; categories group recovery decisions.
_GUIDANCE_GROUPS = (
    (
        "configuration",
        "Validate the configuration against the command schema and correct the reported fields.",
        "invalid_config invalid_input invalid_seed invalid_scene invalid_task "
        "invalid_initial_state "
        "invalid_runtime invalid_endpoint invalid_dataset unpinned_checkpoint unpinned_backbone "
        "unpinned_tokenizer duplicate_adapter",
    ),
    (
        "dependency",
        "Select a runtime profile providing the required dependency, then synchronize its lockfile "
        "with uv sync --locked --project <profile-directory>.",
        "dependency_unavailable runtime_unavailable runtime_unlocked checkpoint_unavailable "
        "processor_unavailable",
    ),
    (
        "compatibility",
        "Compare the declared capability and task/policy contracts; select a compatible adapter "
        "or explicitly correct the configuration.",
        "incompatible_policy incompatible_dataset unsupported_policy unsupported_trainer "
        "unsupported_capability unsupported_adapter unsupported_task_provider device_unavailable "
        "asset_mismatch invalid_checkpoint unsupported_device incompatible_protocol",
    ),
    (
        "transport",
        "Inspect the policy service and its logs. Create a fresh session and reset the episode "
        "before continuing; do not automatically replay an action request.",
        "policy_worker_failed policy_worker_closed policy_deadline_exceeded policy_session_failed "
        "invalid_session invalid_rpc_reply stale_policy_reply stale_policy_request rpc_bind_failed "
        "rpc_message_too_large policy_rpc_failed policy_connection_failed protocol_mismatch "
        "invalid_tensor already_initialized invalid_reset missing_observation "
        "policy_worker_timeout",
    ),
    (
        "execution",
        "Inspect the failing adapter and its run artifacts, correct the cause, and start a new "
        "run.",
        "execution_failed training_failed visualization_failed interrupted invalid_state "
        "reset_required invalid_action invalid_observation invalid_task_result missing_checkpoint "
        "invalid_video_frame missing_video_camera",
    ),
    (
        "storage",
        "Check the output path, permissions, and free space. Preserve existing run artifacts "
        "and use a fresh output directory before restarting.",
        "storage_failed output_exists invalid_snapshot",
    ),
)
ERROR_GUIDANCE = {
    code: (category, action)
    for category, action, codes in _GUIDANCE_GROUPS
    for code in codes.split()
}
_FALLBACK_ACTION = (
    "Inspect the failing operation and run artifacts before starting a new run."
)


class WorkflowError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        category: ErrorCategory | None = None,
        stage: str | None = None,
        details: dict | None = None,
        suggested_action: str | None = None,
    ):
        if not isinstance(code, str) or not code or not isinstance(message, str):
            raise ValueError("Error code must be nonempty and message must be a string")
        if not isinstance(retryable, bool):
            raise ValueError("Error retryable must be a boolean")
        default_category, default_action = ERROR_GUIDANCE.get(
            code, ("execution", _FALLBACK_ACTION)
        )
        category = default_category if category is None else category
        if not isinstance(category, str) or category not in CATEGORIES:
            raise ValueError(f"Unknown error category: {category}")
        if stage is not None and (not isinstance(stage, str) or not stage):
            raise ValueError("Error stage must be a nonempty string or null")
        if details is not None and not isinstance(details, dict):
            raise ValueError("Error details must be an object or null")
        if suggested_action is not None and not isinstance(suggested_action, str):
            raise ValueError("Error suggested_action must be a string or null")
        super().__init__(message)
        self.code = code
        self.retryable = retryable
        self.category = category
        self.stage = stage
        self.details = deepcopy(details)
        self.suggested_action = (
            default_action if suggested_action is None else suggested_action
        )

    def as_dict(self):
        return {
            "code": self.code,
            "message": str(self),
            "retryable": self.retryable,
            "category": self.category,
            "stage": self.stage,
            "details": deepcopy(self.details),
            "suggested_action": self.suggested_action,
        }

    @classmethod
    def from_dict(cls, error: dict):
        """Reconstruct the complete error envelope used by current producers."""
        fields = {
            "code",
            "message",
            "retryable",
            "category",
            "stage",
            "details",
            "suggested_action",
        }
        if not isinstance(error, dict) or error.keys() != fields:
            raise ValueError(
                "Malformed error payload: expected the complete error envelope"
            )
        return cls(**error)


class RunCancelled(WorkflowError):
    """Cooperative cancellation, handled separately from execution failures."""

    def __init__(self, stage):
        super().__init__(
            "interrupted",
            "Run stop requested",
            stage=stage,
            suggested_action="Inspect the cancelled run; use a fresh directory to restart.",
        )


def at_stage(
    exc: Exception, stage: str, *, details: dict | None = None
) -> WorkflowError:
    """Attach boundary context without overwriting a more specific inner failure stage."""
    if isinstance(exc, WorkflowError):
        payload = exc.as_dict()
        payload["stage"] = exc.stage or stage
        if details is not None:
            payload["details"] = {**details, **(exc.details or {})}
        result = WorkflowError.from_dict(payload)
    elif isinstance(exc, ValidationError):
        result = WorkflowError(
            "invalid_config",
            "Adapter configuration validation failed",
            stage=stage,
            details={
                **(details or {}),
                "errors": [
                    {
                        "loc": list(error["loc"]),
                        "type": error["type"],
                        "msg": error["msg"],
                    }
                    for error in exc.errors(include_url=False, include_input=False)
                ],
            },
        )
    elif isinstance(exc, ImportError):
        result = dependency_error(exc)
        result.stage = stage
        result.details = {**(details or {}), **result.details}
    else:
        result = WorkflowError(
            "storage_failed" if isinstance(exc, OSError) else "execution_failed",
            str(exc),
            stage=stage,
            details={**(details or {}), "exception_type": type(exc).__name__},
        )
    result.__cause__ = exc
    return result


def dependency_error(exc: ImportError) -> WorkflowError:
    """Classify imports deferred until a third-party adapter constructs its model."""
    details = {"exception_type": type(exc).__name__}
    if exc.name:
        details["module"] = exc.name
    return WorkflowError("dependency_unavailable", str(exc), details=details)


def require(module: str, extra: str):
    import importlib
    import importlib.metadata

    try:
        return importlib.import_module(module)
    except ImportError as exc:
        try:
            extras = (
                importlib.metadata.metadata("unisis").get_all("Provides-Extra") or []
            )
        except importlib.metadata.PackageNotFoundError:
            extras = []
        action = (
            f"Install this project's declared dependency group with `uv sync --extra {extra}` "
            "in the intended environment. Use an isolated runtime profile if its versions conflict."
            if extra in extras
            else f"Select a runtime profile providing {module}, then run "
            "`uv sync --locked --project <profile-directory>` and execute inside that profile."
        )
        raise WorkflowError(
            "dependency_unavailable",
            f"Cannot import {module}: {exc}",
            details={
                "module": module,
                "dependency_group": extra,
                "exception_type": type(exc).__name__,
            },
            suggested_action=action,
        ) from exc
