from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from unisis.workflows.errors import WorkflowError
from unisis.workflows.storage import write_json
from unisis.workflows.tasks.base import TaskContract
from unisis.workflows.training.finetune import (
    FineTuneConfig,
    changed_tensor,
    prepare_checkpoint,
    train_finetune,
    training_command,
    validate_dataset,
)


def contract():
    return TaskContract(
        robot="test",
        control_mode="joint_position",
        action_names=("a",),
        action_units=("rad",),
        action_low=(-1,),
        action_high=(1,),
        control_hz=20,
        state_names=("a",),
        cameras={},
        language_required=True,
    )


def options(tmp_path):
    return {
        "dataset": str(tmp_path),
        "checkpoint": {
            "provider": "lerobot",
            "path": "model",
            "contract": contract().model_dump(mode="json"),
        },
    }


def dataset(tmp_path):
    write_json(
        tmp_path / "meta/harness.json",
        {
            "contract": contract().model_dump(mode="json"),
            "dataset": {"repo_id": "custom/recorded"},
        },
    )
    write_json(
        tmp_path / "meta/info.json",
        {
            "fps": 20,
            "total_frames": 3,
            "features": {
                key: {"shape": [1], "names": ["a"], "dtype": "float32"}
                for key in ("observation.state", "action")
            },
        },
    )


def test_contract_error_precedes_heavy_import(tmp_path, monkeypatch):
    dataset(tmp_path)
    data = options(tmp_path)
    data["checkpoint"]["contract"]["control_mode"] = "velocity"
    monkeypatch.setattr(
        "unisis.workflows.training.finetune.require",
        lambda *a: pytest.fail("heavy import before validation"),
    )
    with pytest.raises(WorkflowError, match="control_mode"):
        train_finetune(data, SimpleNamespace())


def test_missing_manifest_is_agent_readable(tmp_path):
    with pytest.raises(WorkflowError) as exc:
        validate_dataset(tmp_path, contract())
    assert exc.value.code == "invalid_dataset"
    assert exc.value.stage == "training.preflight"


def test_dataset_rate_and_dimensions(tmp_path):
    dataset(tmp_path)
    validate_dataset(tmp_path, contract())
    with pytest.raises(WorkflowError, match="contract"):
        validate_dataset(tmp_path, contract().model_copy(update={"control_hz": 30}))
    info = {
        "fps": 20,
        "total_frames": 3,
        "features": {"observation.state": {"shape": [1]}, "action": {"shape": [2]}},
    }
    write_json(tmp_path / "meta/info.json", info)
    with pytest.raises(WorkflowError, match="action"):
        validate_dataset(tmp_path, contract())


def test_remote_inference_location_rejected(tmp_path):
    data = options(tmp_path)
    data["checkpoint"]["endpoint"] = "localhost:5000"
    with pytest.raises(ValidationError, match="training runtime"):
        FineTuneConfig.model_validate(data)


def test_native_command_constant_nonzero_lr(tmp_path):
    config = FineTuneConfig.model_validate(options(tmp_path))
    command = training_command(
        config, Path("prepared"), Path("output"), "cpu", "custom/recorded"
    )
    assert "--dataset.repo_id=custom/recorded" in command
    assert "--policy.scheduler_warmup_steps=0" in command
    assert "--policy.optimizer_lr=1e-05" in command
    assert "--policy.scheduler_decay_lr=1e-05" in command
    assert "--policy.load_vlm_weights=false" in command
    assert "--dataset.video_backend=pyav" in command


def test_parameter_update_evidence(tmp_path):
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    before, after = tmp_path / "before", tmp_path / "after"
    safetensors.save_file({"frozen": torch.zeros(2), "updated": torch.ones(2)}, before)
    safetensors.save_file(
        {"frozen": torch.zeros(2), "updated": torch.ones(2) * 2}, after
    )
    assert changed_tensor(before, after) == {
        "name": "updated",
        "maximum_absolute_change": 1.0,
    }
    with pytest.raises(WorkflowError, match="no changed"):
        changed_tensor(before, before)


@pytest.mark.parametrize(
    "field,value", [("names", ["different_joint"]), ("dtype", "string")]
)
def test_feature_semantics_rejected(tmp_path, field, value):
    from unisis.workflows.storage import read_json

    dataset(tmp_path)
    info = read_json(tmp_path / "meta/info.json")
    info["features"]["action"][field] = value
    write_json(tmp_path / "meta/info.json", info)
    with pytest.raises(WorkflowError) as exc:
        validate_dataset(tmp_path, contract())
    assert exc.value.code == "incompatible_dataset"


def test_training_config_error_machine_readable(tmp_path):
    data = options(tmp_path)
    data["steps"] = 0
    with pytest.raises(WorkflowError) as exc:
        train_finetune(data, SimpleNamespace())
    assert exc.value.code == "invalid_config"
    assert exc.value.stage == "training.config"
    assert exc.value.details["errors"][0]["loc"] == ["steps"]


def test_vision_only_dataset_valid_but_stateful_model_rejected(tmp_path):
    from unisis.workflows.storage import read_json

    dataset(tmp_path)
    spec = contract().model_copy(update={"state_names": ()})
    manifest = read_json(tmp_path / "meta/harness.json")
    manifest["contract"] = spec.model_dump(mode="json")
    write_json(tmp_path / "meta/harness.json", manifest)
    info = read_json(tmp_path / "meta/info.json")
    del info["features"]["observation.state"]
    write_json(tmp_path / "meta/info.json", info)
    validate_dataset(tmp_path, spec)
    source = tmp_path / "checkpoint"
    write_json(source / "config.json", {"type": "smolvla"})
    data = options(tmp_path)
    data["checkpoint"].update(path=str(source), contract=spec.model_dump(mode="json"))
    checkpoint = FineTuneConfig.model_validate(data).checkpoint
    with pytest.raises(WorkflowError, match="robot state") as exc:
        prepare_checkpoint(checkpoint, tmp_path / "prepared")
    assert exc.value.code == "incompatible_policy"


def test_prepared_snapshot_preserves_source_and_pins_tokenizer(tmp_path, monkeypatch):
    from unisis.workflows.storage import read_json

    source = tmp_path / "source"
    config = {
        "type": "smolvla",
        "vlm_model_name": "org/backbone",
        "input_features": {"observation.state": {"type": "STATE", "shape": [1]}},
        "output_features": {"action": {"type": "ACTION", "shape": [1]}},
    }
    write_json(source / "config.json", config)
    write_json(
        source / "policy_preprocessor.json",
        {
            "steps": [
                {
                    "registry_name": "tokenizer_processor",
                    "config": {"tokenizer_name": "org/backbone"},
                },
                {
                    "registry_name": "normalizer_processor",
                    "state_file": "policy_stats.safetensors",
                },
            ]
        },
    )
    write_json(
        source / "policy_postprocessor.json",
        {
            "steps": [
                {
                    "registry_name": "unnormalizer_processor",
                    "state_file": "policy_stats.safetensors",
                }
            ]
        },
    )
    (source / "policy_stats.safetensors").write_bytes(b"stats")
    (source / "model.safetensors").write_bytes(b"weights")
    data = options(tmp_path)
    data["checkpoint"]["path"] = str(source)
    spec = FineTuneConfig.model_validate(data).checkpoint
    monkeypatch.setattr(
        "unisis.workflows.training.finetune._smolvla_backbone",
        lambda *a: (Path("/cache/pinned"), {"revision": "a" * 40}),
    )
    prepared = tmp_path / "prepared"
    _, portable, metadata = prepare_checkpoint(spec, prepared)
    assert portable == config
    assert read_json(source / "config.json") == config
    assert read_json(prepared / "config.json")["vlm_model_name"] == "/cache/pinned"
    steps = read_json(prepared / "policy_preprocessor.json")["steps"]
    assert steps[0]["config"]["tokenizer_name"] == "/cache/pinned"
    assert (prepared / "model.safetensors").read_bytes() == b"weights"
    assert len(metadata["weight_sha256"]) == 64


def test_current_manifest_takes_precedence_over_legacy(tmp_path):
    dataset(tmp_path)
    # An invalid current manifest cannot silently fall back to legacy provenance.
    write_json(tmp_path / "meta/workflows.json", {"contract": {}})
    with pytest.raises(WorkflowError, match="Dataset needs"):
        validate_dataset(tmp_path, contract())
    (tmp_path / "meta/workflows.json").write_bytes(
        (tmp_path / "meta/harness.json").read_bytes()
    )
    manifest, _ = validate_dataset(tmp_path, contract())
    assert manifest["dataset"]["repo_id"] == "custom/recorded"
