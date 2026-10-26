import json
import subprocess
import sys

import pytest

from unisis.cli import SCHEMAS, capabilities, load_config, parser
from unisis.workflows.config import Config
from unisis.workflows.errors import WorkflowError
from unisis.workflows.runs import Run


def test_public_commands_have_no_xy_default_or_scene_generation():
    available = capabilities()
    assert set(SCHEMAS) == {"collect", "train", "eval"}
    assert "backends" not in available and "legacy_task_scope" not in available
    assert "scene_generation" in available["builtin_unsupported"]
    assert "online_training" in available["builtin_unsupported"]
    assert available["recording"] == ["lerobot"]
    assert available["trainer_adapters"] == ["lerobot-finetune"]
    with pytest.raises(WorkflowError, match="invalid choice"):
        parser().parse_args(["scene"])


@pytest.mark.parametrize(
    "kind,payload",
    [
        ("collect", {"env": {"backend": "mujoco"}, "source": "expert"}),
        ("eval", {"env": {"backend": "genesis"}, "policy": "expert"}),
        ("train", {"mode": "online", "trainer": "skrl"}),
        ("train", {"mode": "offline", "dataset": "demo"}),
        ("collect", {}),
        ("eval", {}),
        ("train", {}),
    ],
)
def test_removed_presets_and_empty_configs_fail_with_field_errors(
    tmp_path, kind, payload
):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(WorkflowError) as caught:
        load_config(kind, str(path))
    error = caught.value
    assert error.code == "invalid_config" and error.stage == "config.validate"
    assert error.details["kind"] == kind
    assert all(
        {"loc", "type", "msg"} <= issue.keys() for issue in error.details["errors"]
    )


def test_cli_machine_output_and_invalid_input(tmp_path):
    cli = [sys.executable, "-m", "unisis.cli"]
    capabilities = subprocess.run(
        [*cli, "capabilities"], capture_output=True, text=True, check=True
    )
    assert json.loads(capabilities.stdout)["batch_size"] == 1
    schema = subprocess.run(
        [*cli, "schema", "train"], capture_output=True, text=True, check=True
    )
    training = json.loads(schema.stdout)
    assert set(training["required"]) == {"dataset", "checkpoint"}
    assert "mode" not in training["properties"]
    bad = tmp_path / "bad.json"
    bad.write_text('{"mode":"hybrid"}')
    validation = subprocess.run(
        [*cli, "validate", "--kind", "train", "--config", str(bad)],
        capture_output=True,
        text=True,
    )
    assert validation.returncode != 0
    assert "error" in json.loads(validation.stdout)


def test_base_import_does_not_load_optional_engines():
    code = (
        "import sys; import unisis.cli; "
        "assert not ({'torch','genesis','newton','lerobot','skrl'} & sys.modules.keys())"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_killed_run_is_recovered_as_interrupted(tmp_path):
    from unisis.workflows.runs import inspect_run

    root = tmp_path / "killed"
    code = (
        "import os,sys; from pathlib import Path; "
        "from unisis.workflows.runs import Run; "
        "from unisis.workflows.config import Config; "
        "run=Run(Path(sys.argv[1]),'collect',Config()); os._exit(9)"
    )
    result = subprocess.run([sys.executable, "-c", code, str(root)])
    assert result.returncode == 9
    assert inspect_run(root)["status"] == "interrupted"
    with Run(tmp_path / "alive", "collect", Config()) as run:
        assert inspect_run(run.path)["status"] == "running"
    assert inspect_run(run.path)["status"] == "completed"
