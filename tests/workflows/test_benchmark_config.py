import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from unisis.cli import load_config
from unisis.workflows.evaluation.config import BenchmarkEvaluationConfig, Trial
from unisis.workflows.runtimes import launch_run

EXAMPLE = (
    Path(__file__).resolve().parents[2] / "examples/workflows/eval-libero-smolvla.json"
)


def test_provider_reset_options_are_generic_and_part_of_trial_identity():
    native = load_config("eval", str(EXAMPLE)).model_dump()
    trials = [
        {"seed": 1, "reset_options": {"layout": "a", "variation": [2, True]}},
        {"seed": 1, "reset_options": {"layout": "b", "variation": [2, True]}},
        {"seed": 1},
    ]
    config = BenchmarkEvaluationConfig.model_validate({**native, "trials": trials})
    assert config.trials[2].reset_options == {}
    reordered = {"seed": 1, "reset_options": {"variation": [2, True], "layout": "a"}}
    with pytest.raises(ValidationError, match="unique"):
        BenchmarkEvaluationConfig.model_validate(
            {**native, "trials": [trials[0], reordered]}
        )


@pytest.mark.parametrize(
    "options",
    [{"seed": 2}, {"nested": [float("nan")]}, {"nested": {"x": float("inf")}}],
)
def test_reset_options_reject_conflicting_seed_and_nonfinite_values(options):
    with pytest.raises(ValidationError):
        Trial(seed=1, reset_options=options)


def test_native_eval_rejects_removed_xy_config(tmp_path):
    native = load_config("eval", str(EXAMPLE))
    assert isinstance(native, BenchmarkEvaluationConfig)
    assert native.policy.runtime == "smolvla"
    old = tmp_path / "old.json"
    old.write_text('{"env":{"backend":"mujoco"},"policy":"expert"}')
    from unisis.workflows.errors import WorkflowError

    with pytest.raises(WorkflowError, match="command schema"):
        load_config("eval", str(old))
    with pytest.raises(ValidationError, match="unique"):
        BenchmarkEvaluationConfig.model_validate(
            {**native.model_dump(), "trials": [native.trials[0], native.trials[0]]}
        )


def test_runtime_launch_preserves_arguments_and_exit_status(tmp_path, monkeypatch):
    seen = {}

    def child(command, env, **kwargs):
        seen.update(command=command, env=env)
        return SimpleNamespace(returncode=17, stdout='{"error":{"code":"test"}}')

    monkeypatch.setenv("VIRTUAL_ENV", "/different/environment")
    monkeypatch.setattr("unisis.workflows.runtimes.shutil.which", lambda _: "/bin/uv")
    monkeypatch.setattr("unisis.workflows.runtimes.subprocess.run", child)
    output = tmp_path / "run with spaces"
    assert launch_run("libero", "eval", EXAMPLE, output) == 17
    assert seen["command"][-1] == str(output)
    assert "--runtime" not in seen["command"]
    assert "VIRTUAL_ENV" not in seen["env"]
    assert Path(seen["env"]["UNISIS_RUNTIME_PROFILE"]).name == "libero"


def test_eval_cli_validates_without_importing_optional_runtime():
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "unisis.cli",
            "validate",
            "--kind",
            "eval",
            "--config",
            str(EXAMPLE),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout)["valid"]


def test_launcher_does_not_resolve_plugins_from_the_host_environment(
    tmp_path, monkeypatch
):
    from unisis.cli import main

    configuration = tmp_path / "config.json"
    config = json.loads(EXAMPLE.read_text())
    configuration.write_text(json.dumps(config))
    monkeypatch.setattr(
        "unisis.workflows.tasks.make_task",
        lambda **kwargs: pytest.fail("Imported host adapter"),
    )
    monkeypatch.setattr("unisis.workflows.runtimes.launch_run", lambda *args: 0)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "unisis",
            "eval",
            "--runtime",
            "external-runtime",
            "--config",
            str(configuration),
            "--run-dir",
            str(tmp_path / "run"),
        ],
    )
    assert main() == 0


def test_uv_startup_failure_has_actionable_machine_error(tmp_path, monkeypatch):
    from unisis.workflows.errors import WorkflowError

    monkeypatch.setattr("unisis.workflows.runtimes.shutil.which", lambda _: "/bin/uv")
    monkeypatch.setattr(
        "unisis.workflows.runtimes.subprocess.run",
        lambda *args, **kwargs: SimpleNamespace(returncode=1, stdout=""),
    )
    with pytest.raises(WorkflowError) as failure:
        launch_run("libero", "eval", EXAMPLE, tmp_path / "run")
    payload = failure.value.as_dict()
    assert payload["stage"] == "runtime.launch"
    assert payload["details"]["exit_code"] == 1
    assert not payload["retryable"] and "uv sync" in payload["suggested_action"]
