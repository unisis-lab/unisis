"""Bounded checkpoint fine-tuning through LeRobot's native training entry point."""

import gc
import shutil
import subprocess
import sys
from pathlib import Path

from pydantic import Field, ValidationError, model_validator

from ..config import Config
from ..errors import WorkflowError, require
from ..policies.config import PolicySpec
from ..policies.lerobot import (
    LeRobotPolicy,
    _checkpoint_directory,
    _saved_tokenizer_repo,
    _sha256,
    _smolvla_backbone,
    _validate_processors,
    validate_contract,
    validate_features,
)
from ..processes import ManagedProcess
from ..storage import dataset_manifest_path, read_json, write_json
from ..tasks.base import TaskContract
from .devices import resolve_device


class FineTuneConfig(Config):
    dataset: Path
    checkpoint: PolicySpec
    steps: int = Field(default=10, ge=1)
    batch_size: int = Field(default=2, ge=1)
    seed: int = Field(default=0, ge=0)
    learning_rate: float = Field(default=1e-5, gt=0, le=1)

    @model_validator(mode="after")
    def local_training(self):
        if self.checkpoint.provider != "lerobot" or not self.checkpoint.path:
            raise ValueError("Fine-tuning requires a LeRobot checkpoint path")
        if self.checkpoint.runtime or self.checkpoint.endpoint:
            raise ValueError(
                "Select the training runtime on the train command, not the checkpoint"
            )
        if set(self.checkpoint.options) - {"backbone"}:
            raise ValueError("Supported fine-tuning checkpoint options: backbone")
        return self


def validate_dataset(root, contract):
    """Require explicit semantic provenance, not merely compatible tensor dimensions."""
    try:
        manifest = read_json(dataset_manifest_path(root))
        info = read_json(root / "meta/info.json")
        actual = TaskContract.model_validate(manifest["contract"])
        repo_id = manifest["dataset"]["repo_id"]
        if not isinstance(repo_id, str) or not repo_id.strip():
            raise ValueError("dataset.repo_id must be nonempty")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise WorkflowError(
            "invalid_dataset",
            "Dataset needs valid meta/workflows.json (or legacy meta/harness.json) contract and meta/info.json",
            stage="training.preflight",
        ) from exc
    validate_contract(contract, actual)
    expected = {
        "action": [len(contract.action_names)],
        **{key: list(shape) for key, shape in contract.cameras.items()},
    }
    if contract.state_names:
        expected["observation.state"] = [len(contract.state_names)]
    for key, shape in expected.items():
        if info.get("features", {}).get(key, {}).get("shape") != shape:
            raise WorkflowError(
                "incompatible_dataset", f"Dataset feature shape differs: {key}"
            )
    for key, names in (
        ("observation.state", contract.state_names),
        ("action", contract.action_names),
    ):
        if key == "observation.state" and not names:
            continue
        feature = info["features"][key]
        if feature.get("names") != list(names):
            raise WorkflowError(
                "incompatible_dataset", f"Dataset feature names/order differ: {key}"
            )
        if feature.get("dtype") not in {"float32", "float64"}:
            raise WorkflowError(
                "incompatible_dataset",
                f"Expected floating-point dataset feature: {key}",
            )
    for key in contract.cameras:
        feature = info["features"][key]
        if feature.get("dtype") not in {"video", "image"}:
            raise WorkflowError(
                "incompatible_dataset", f"Expected image/video dataset feature: {key}"
            )
        if feature.get("names") != ["height", "width", "channels"]:
            raise WorkflowError(
                "incompatible_dataset", f"Expected HWC camera axes: {key}"
            )
    if info.get("fps") != contract.control_hz or info.get("total_frames", 0) < 1:
        raise WorkflowError(
            "incompatible_dataset", "Dataset requires frames at contract control_hz"
        )
    return manifest, info


def prepare_checkpoint(spec, destination):
    directory, revision = _checkpoint_directory(
        spec.path, spec.revision, spec.local_files_only
    )
    config = read_json(directory / "config.json")
    if config.get("type") != "smolvla":
        raise WorkflowError(
            "unsupported_policy", "This fine-tuning adapter supports SmolVLA"
        )
    if not spec.contract.state_names:
        raise WorkflowError(
            "incompatible_policy", "SmolVLA fine-tuning requires a robot state feature"
        )
    validate_features(config, spec.contract)
    _validate_processors(directory)
    if _saved_tokenizer_repo(directory) != config["vlm_model_name"]:
        raise WorkflowError(
            "invalid_checkpoint", "Checkpoint tokenizer and backbone differ"
        )
    backbone, pin = _smolvla_backbone(
        config["vlm_model_name"], spec.options.get("backbone"), spec.local_files_only
    )
    weights = directory / "model.safetensors"
    if revision:
        hub = require("huggingface_hub", "smolvla")
        weights = Path(
            hub.hf_hub_download(
                spec.path,
                "model.safetensors",
                revision=revision,
                local_files_only=spec.local_files_only,
            )
        )
    if not weights.is_file():
        raise WorkflowError("invalid_checkpoint", "Missing model.safetensors")
    destination.mkdir()
    for path in directory.glob("policy_*"):
        if path.is_file():
            shutil.copyfile(path, destination / path.name)
    portable_config = dict(config)
    config.update(vlm_model_name=str(backbone), load_vlm_weights=False)
    write_json(destination / "config.json", config)
    processor = read_json(destination / "policy_preprocessor.json")
    for step in processor["steps"]:
        if step.get("registry_name") == "tokenizer_processor":
            step["config"]["tokenizer_name"] = str(backbone)
    write_json(destination / "policy_preprocessor.json", processor)
    (destination / "model.safetensors").symlink_to(weights.resolve())
    return (
        weights,
        portable_config,
        {
            "path": spec.path,
            "revision": revision,
            "weight_sha256": _sha256(weights),
            "backbone": pin,
        },
    )


def training_command(config, prepared, output, device, repo_id):
    return [
        sys.executable,
        "-m",
        "lerobot.scripts.lerobot_train",
        f"--dataset.repo_id={repo_id}",
        f"--dataset.root={config.dataset.resolve()}",
        "--dataset.video_backend=pyav",
        f"--policy.path={prepared}",
        f"--policy.device={device}",
        "--policy.push_to_hub=false",
        "--policy.load_vlm_weights=false",
        f"--policy.optimizer_lr={config.learning_rate}",
        "--policy.scheduler_warmup_steps=0",
        f"--policy.scheduler_decay_steps={config.steps}",
        f"--policy.scheduler_decay_lr={config.learning_rate}",
        f"--output_dir={output}",
        f"--steps={config.steps}",
        f"--batch_size={config.batch_size}",
        "--num_workers=0",
        f"--seed={config.seed}",
        "--env_eval_freq=0",
        f"--save_freq={config.steps}",
        "--wandb.enable=false",
        "--log_freq=1",
    ]


def changed_tensor(before, after):
    safetensors = require("safetensors", "lerobot")
    torch = require("torch", "lerobot")
    with (
        safetensors.safe_open(str(before), framework="pt") as first,
        safetensors.safe_open(str(after), framework="pt") as second,
    ):
        if set(first.keys()) != set(second.keys()):
            raise WorkflowError(
                "invalid_checkpoint", "Fine-tuned checkpoint tensor keys changed"
            )
        changed = None
        for name in first.keys():
            left, right = first.get_tensor(name), second.get_tensor(name)
            if not torch.isfinite(right).all():
                raise WorkflowError(
                    "training_failed", f"Non-finite checkpoint tensor: {name}"
                )
            if changed is None and not torch.equal(left, right):
                changed = {
                    "name": name,
                    "maximum_absolute_change": float(
                        (left.float() - right.float()).abs().max()
                    ),
                }
    if changed is None:
        raise WorkflowError(
            "training_failed", "Training produced no changed model parameters"
        )
    return changed


def train_finetune(options: FineTuneConfig | dict, run):
    try:
        config = FineTuneConfig.model_validate(options)
    except ValidationError as exc:
        raise WorkflowError(
            "invalid_config",
            "Invalid fine-tuning configuration",
            stage="training.config",
            details={
                "errors": [
                    {
                        "loc": list(error["loc"]),
                        "type": error["type"],
                        "msg": error["msg"],
                    }
                    for error in exc.errors()
                ]
            },
        ) from exc
    manifest, _ = validate_dataset(config.dataset.resolve(), config.checkpoint.contract)
    require("lerobot", "lerobot")
    device = resolve_device(config.checkpoint.device, "lerobot")
    run.update(resolved_devices={"trainer": device})
    weights, portable, base = prepare_checkpoint(
        config.checkpoint, run.path / "base_checkpoint"
    )
    # LeRobot's training factory defaults to strict=False. Validate the full checkpoint
    # with the existing fail-closed adapter before delegating to the native trainer.
    policy = LeRobotPolicy(
        path=config.checkpoint.path,
        revision=config.checkpoint.revision,
        device="cpu",
        execution_horizon=None,
        contract=config.checkpoint.contract,
        task_contract=config.checkpoint.contract,
        local_files_only=config.checkpoint.local_files_only,
        options=config.checkpoint.options,
    )
    policy.close()
    del policy
    gc.collect()
    output = run.path / "training"
    command = training_command(
        config,
        run.path / "base_checkpoint",
        output,
        device,
        manifest["dataset"]["repo_id"],
    )
    write_json(run.path / "command.json", command)
    log_path = run.path / "trainer.log"
    with log_path.open("w") as log:
        process = ManagedProcess(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            while True:
                try:
                    code = process.wait(timeout=0.5)
                    break
                except subprocess.TimeoutExpired:
                    if run.stopping:
                        return run.manifest
        finally:
            process.close()
    if code:
        raise WorkflowError(
            "training_failed",
            f"LeRobot exited with {code}; see {log_path}",
            stage="training.native",
            details={"exit_code": code, "log": str(log_path)},
        )
    checkpoint = output / "checkpoints/last/pretrained_model"
    if not (checkpoint / "model.safetensors").is_file():
        raise WorkflowError(
            "missing_checkpoint", "Native trainer did not save expected checkpoint"
        )
    change = changed_tensor(weights, checkpoint / "model.safetensors")
    saved = read_json(checkpoint / "config.json")
    saved["vlm_model_name"] = portable["vlm_model_name"]
    saved["pretrained_path"] = None
    write_json(checkpoint / "config.json", saved)
    processor = read_json(checkpoint / "policy_preprocessor.json")
    for step in processor["steps"]:
        if step.get("registry_name") == "tokenizer_processor":
            step["config"]["tokenizer_name"] = portable["vlm_model_name"]
    write_json(checkpoint / "policy_preprocessor.json", processor)
    artifact = {
        "schema_version": 1,
        "trainer": "lerobot-finetune",
        "algorithm": "smolvla",
        "checkpoint": str(checkpoint.relative_to(run.path)),
        "base_checkpoint": base,
        "dataset": str(config.dataset.resolve()),
        "dataset_manifest": manifest,
        "dataset_manifest_sha256": _sha256(dataset_manifest_path(config.dataset)),
        "contract": config.checkpoint.contract.model_dump(mode="json"),
        "steps": config.steps,
        "learning_rate": config.learning_rate,
        "scheduler": "constant_without_warmup",
        "parameter_update": change,
        "weight_sha256": _sha256(checkpoint / "model.safetensors"),
        "run_id": run.manifest["run_id"],
    }
    write_json(run.path / "policy.json", artifact)
    policy_spec = config.checkpoint.model_dump(mode="json")
    policy_spec.update(path=str(checkpoint.resolve()), revision=None)
    write_json(run.path / "policy-spec.json", policy_spec)
    run.update(
        artifacts={
            "policy": str(run.path / "policy.json"),
            "policy_spec": str(run.path / "policy-spec.json"),
        }
    )
    return run.manifest
