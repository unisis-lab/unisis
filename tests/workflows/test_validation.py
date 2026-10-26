"""Concrete configs reject mistakes before starting runtimes or opening assets."""

import json
from pathlib import Path

import pytest

from unisis.cli import load_config, parser, validate_config
from unisis.workflows.errors import WorkflowError


@pytest.mark.parametrize("kind", ["eval", "collect", "train"])
def test_examples_validate_without_optional_dependencies(kind):
    filename = {
        "eval": "eval-libero-smolvla",
        "collect": "collect-native-policy",
        "train": "train-native-finetune",
    }[kind]
    config = load_config(kind, f"examples/workflows/{filename}.json")
    result = validate_config(kind, config)
    assert result["checked"] == ["configuration"]
    assert "semantic_compatibility" in result["unchecked"]


@pytest.mark.parametrize(
    "field,value", [("provider", "missing"), ("options", {"horizon": 0})]
)
def test_task_config_rejected_before_runtime(tmp_path, field, value):
    data = json.loads(Path("examples/workflows/eval-libero-smolvla.json").read_text())
    data["task"][field] = value
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(data))
    with pytest.raises(WorkflowError) as caught:
        load_config("eval", path)
    assert caught.value.code == "invalid_config"
    assert caught.value.details["errors"][0]["loc"][:2] == ("task", field)


def test_training_rejects_invalid_steps_before_opening_dataset(tmp_path):
    data = json.loads(Path("examples/workflows/train-native-finetune.json").read_text())
    data["steps"] = 0
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(data))
    with pytest.raises(WorkflowError) as caught:
        load_config("train", path)
    assert caught.value.details["errors"][0]["loc"] == ("steps",)


def test_resume_is_not_advertised_or_accepted():
    with pytest.raises(WorkflowError, match="unrecognized arguments"):
        parser().parse_args(
            ["train", "--config", "x", "--run-dir", "y", "--resume", "old"]
        )


@pytest.mark.parametrize("change", [{"provider": "unknown"}, {"path": None}])
def test_policy_config_rejected_before_worker_start(tmp_path, change):
    data = json.loads(Path("examples/workflows/eval-libero-smolvla.json").read_text())
    data["policy"].update(change)
    path = tmp_path / "bad-policy.json"
    path.write_text(json.dumps(data))
    with pytest.raises(WorkflowError) as caught:
        load_config("eval", path)
    assert caught.value.details["errors"][0]["loc"][0] == "policy"
