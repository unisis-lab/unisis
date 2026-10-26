import importlib
import importlib.metadata
from email.message import Message

import pytest

from unisis.workflows.errors import WorkflowError, at_stage, require


def test_error_round_trip_preserves_machine_context():
    source = WorkflowError(
        "incompatible_policy",
        "Controller differs",
        stage="policy.initialize",
        details={"expected": "delta", "actual": "absolute"},
        suggested_action="Select the matching controller.",
    )
    restored = WorkflowError.from_dict(source.as_dict())
    assert restored.as_dict() == source.as_dict()
    assert restored.category == "compatibility"
    assert restored.retryable is False
    restored.details["expected"] = "changed"
    assert source.details["expected"] == "delta"


def test_rpc_timeout_and_action_errors_are_not_automatically_retryable():
    for code in ("policy_deadline_exceeded", "stale_policy_reply", "invalid_action"):
        error = WorkflowError(code, "operation failed")
        assert error.retryable is False
        assert WorkflowError.from_dict(error.as_dict()).retryable is False
    assert (
        "do not automatically replay"
        in WorkflowError("policy_deadline_exceeded", "timeout").suggested_action
    )


def test_unknown_plugin_error_gets_conservative_defaults():
    error = WorkflowError("plugin_specific_failure", "detail")
    assert error.category == "execution"
    assert not error.retryable
    assert error.stage is None and error.details is None
    assert error.suggested_action


def test_error_round_trip_preserves_explicit_retryability():
    error = WorkflowError(
        "metadata_fetch_failed", "read-only fetch failed", retryable=True
    )
    assert WorkflowError.from_dict(error.as_dict()).retryable is True


@pytest.mark.parametrize(
    "payload",
    [
        {"code": "x", "message": "y", "retryable": "false"},
        {"code": "x", "message": "y", "category": "made_up"},
        {"code": "x", "message": "y", "details": []},
    ],
)
def test_malformed_error_payload_is_rejected(payload):
    with pytest.raises(ValueError):
        WorkflowError.from_dict({**WorkflowError("x", "y").as_dict(), **payload})


def test_context_preserves_specific_failure_and_does_not_mutate():
    original = WorkflowError(
        "invalid_action", "bad action", stage="policy.act", details={"timestep": 3}
    )
    wrapped = at_stage(original, "evaluation", details={"episode": 2, "timestep": 9})
    assert wrapped.code == original.code and str(wrapped) == str(original)
    assert wrapped.stage == "policy.act"
    assert wrapped.details == {"episode": 2, "timestep": 3}
    assert original.details == {"timestep": 3}
    assert wrapped.__cause__ is original
    assert (
        at_stage(WorkflowError("invalid_config", "x"), "validate").stage == "validate"
    )


def test_unknown_exception_retains_message_and_type():
    wrapped = at_stage(ValueError("broken native output"), "task.step")
    assert wrapped.code == "execution_failed"
    assert str(wrapped) == "broken native output"
    assert wrapped.details == {"exception_type": "ValueError"}
    assert wrapped.stage == "task.step"
    assert at_stage(OSError("disk full"), "artifact.write").category == "storage"


def test_validation_details_are_json_shaped():
    details = {
        "errors": [
            {"loc": ["task", "task_id"], "type": "int_parsing", "msg": "invalid"}
        ]
    }
    error = WorkflowError(
        "invalid_config", "Validation failed", stage="config.validate", details=details
    )
    assert WorkflowError.from_dict(error.as_dict()).details == details
    assert error.category == "configuration"


def test_dependency_hints_only_recommend_declared_extras(monkeypatch):
    def missing(module):
        raise ModuleNotFoundError(f"No module named {module}")

    monkeypatch.setattr(importlib, "import_module", missing)
    metadata = Message()
    metadata["Provides-Extra"] = "dataset"
    monkeypatch.setattr(importlib.metadata, "metadata", lambda name: metadata)
    with pytest.raises(WorkflowError) as caught:
        require("missing.reader", "dataset")
    error = caught.value
    assert "uv sync --extra dataset" in error.suggested_action
    assert error.details["module"] == "missing.reader"
    assert error.category == "dependency"
    with pytest.raises(WorkflowError) as caught:
        require("missing.policy", "undeclared")
    assert "--extra undeclared" not in caught.value.suggested_action
    assert "--project <profile-directory>" in caught.value.suggested_action


@pytest.mark.parametrize(
    "code,category",
    [
        ("policy_worker_timeout", "transport"),
        ("incompatible_protocol", "compatibility"),
        ("unsupported_device", "compatibility"),
        ("duplicate_adapter", "configuration"),
    ],
)
def test_adapter_and_rpc_error_categories(code, category):
    error = WorkflowError(code, "failure")
    assert error.category == category
    assert error.retryable is False


def test_cli_parse_failure_is_actionable_json(monkeypatch, capsys):
    import json
    import sys

    from unisis.cli import main

    monkeypatch.setattr(sys, "argv", ["unisis", "collect", "--unknown"])
    assert main() == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["stage"] == "cli.parse"
    assert error["category"] == "configuration"
    assert error["code"] == "invalid_input"
    assert "--help" in error["suggested_action"]


def test_cli_validation_error_reports_field_locations(tmp_path, monkeypatch, capsys):
    import json
    import sys

    from unisis.cli import main

    config = tmp_path / "train.json"
    config.write_text(json.dumps({"trainer": "external", "options": "not-an-object"}))
    monkeypatch.setattr(
        sys, "argv", ["unisis", "validate", "--kind", "train", "--config", str(config)]
    )
    assert main() == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["stage"] == "config.validate"
    assert error["code"] == "invalid_config"
    issues = error["details"]["errors"]
    assert any(issue["loc"] == ["checkpoint"] for issue in issues)
    assert all({"loc", "type", "msg"} <= issue.keys() for issue in issues)


def test_cli_runtime_start_failure_returns_json(tmp_path, monkeypatch, capsys):
    import json
    import subprocess
    import sys

    from unisis import cli
    from unisis.workflows import runtimes

    monkeypatch.setattr(cli, "load_config", lambda *args, **kwargs: None)
    monkeypatch.setattr(runtimes, "profile_path", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr(runtimes.shutil, "which", lambda name: "/test/uv")
    monkeypatch.setattr(
        runtimes.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args=[], returncode=1, stdout=""
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "unisis",
            "eval",
            "--runtime",
            "custom",
            "--config",
            str(tmp_path / "config.json"),
            "--run-dir",
            str(tmp_path / "run"),
        ],
    )
    assert cli.main() == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["code"] == "runtime_start_failed"
    assert error["stage"] == "runtime.launch"
    assert error["details"] == {"profile": "custom", "exit_code": 1}
    assert error["category"] == "dependency"


@pytest.mark.parametrize("field", tuple(WorkflowError("x", "y").as_dict()))
def test_incomplete_error_envelope_is_rejected(field):
    payload = WorkflowError("x", "y").as_dict()
    del payload[field]
    with pytest.raises(ValueError, match="complete error envelope"):
        WorkflowError.from_dict(payload)


def test_legacy_and_unknown_error_envelopes_are_rejected():
    for payload in (
        {"code": "x", "message": "y"},
        {**WorkflowError("x", "y").as_dict(), "legacy_alias": "x"},
    ):
        with pytest.raises(ValueError, match="complete error envelope"):
            WorkflowError.from_dict(payload)


def test_adapter_validation_failure_has_structured_locations():
    from pydantic import ValidationError

    from unisis.workflows.tasks.libero import make_libero_task

    with pytest.raises(ValidationError) as caught:
        make_libero_task(horizon=0)
    error = at_stage(caught.value, "task.load", details={"provider": "libero"})
    assert error.code == "invalid_config"
    assert error.category == "configuration"
    assert error.stage == "task.load"
    assert error.details["provider"] == "libero"
    assert error.details["errors"] == [
        {
            "loc": ["horizon"],
            "type": "greater_than_equal",
            "msg": "Input should be greater than or equal to 1",
        }
    ]
    assert "input" not in error.details["errors"][0]


@pytest.mark.parametrize(
    "exception",
    [
        ImportError("optional model component unavailable"),
        ModuleNotFoundError("missing codec", name="optional_codec"),
    ],
)
def test_deferred_import_failure_is_a_dependency_error(exception):
    error = at_stage(exception, "policy.load", details={"provider": "external"})
    assert error.code == "dependency_unavailable"
    assert error.category == "dependency"
    assert error.stage == "policy.load"
    assert error.details["provider"] == "external"
    assert error.details.get("module") == exception.name
    assert "uv sync --locked --project" in error.suggested_action
    assert "pip install" not in error.suggested_action
    assert not error.retryable
