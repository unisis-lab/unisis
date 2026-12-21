"""Fail-closed VLA inference using LeRobot models and checkpoint processors."""

import errno
import hashlib
import random
import re
from pathlib import Path

import numpy as np

from unisis.policies.output import policy_action

from ..errors import WorkflowError, dependency_error, require
from ..storage import read_json
from ..training.devices import resolve_device


def _load_error(code, message, exc):
    """Preserve actionable causes hidden by Hub/processor loading wrappers."""
    cause = exc
    seen = set()
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        if isinstance(cause, ImportError):
            return dependency_error(cause)
        if isinstance(cause, OSError) and cause.errno in {errno.EACCES, errno.EPERM}:
            details = {
                "exception_type": type(cause).__name__,
                "reason": "permission_denied",
            }
            if cause.filename is not None:
                details["path"] = str(cause.filename)
            return WorkflowError(
                code,
                f"{message}: {cause}",
                category="storage",
                details=details,
                suggested_action="Check permissions on the reported path. If it is a Hugging Face "
                "cache path, set HF_HOME or HF_HUB_CACHE to a writable directory before starting "
                "the runtime (and allow downloads if that cache is empty). "
                "Preserve existing caches.",
            )
        cause = cause.__cause__ or (
            None if cause.__suppress_context__ else cause.__context__
        )
    return WorkflowError(
        code,
        f"{message}: {exc}",
        details={"exception_type": type(exc).__name__},
        suggested_action=(
            "Check the checkpoint repository/revision, access credentials, and network. "
            "For local_files_only, ensure the selected Hugging Face cache "
            "contains the pinned files."
            if code in {"checkpoint_unavailable", "processor_unavailable"}
            else None
        ),
    )


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_contract(declared, actual):
    """Dimensions alone cannot establish controller or coordinate compatibility."""
    expected = declared.model_dump(mode="json")
    received = actual.model_dump(mode="json")
    differences = sorted(key for key in expected if expected[key] != received.get(key))
    if differences:
        raise WorkflowError(
            "incompatible_policy", f"Task contract differs: {differences}"
        )


def validate_features(config, contract):
    model_type = config.get("type")
    if model_type not in {"pi05", "smolvla", "xvla"}:
        raise WorkflowError(
            "unsupported_policy",
            "This adapter supports LeRobot pi05/smolvla/xvla checkpoints",
        )
    features = config.get("input_features", {})
    state = features.get("observation.state", {})
    action = config.get("output_features", {}).get("action", {})
    if (
        model_type == "xvla"
        and len(contract.state_names) == 8
        and len(contract.action_names) == 7
    ):
        if state.get("shape") != [9]:
            raise WorkflowError(
                "incompatible_policy",
                "Checkpoint state shape differs from LIBERO contract (expected [9])",
            )
        if action.get("shape") != [20]:
            raise WorkflowError(
                "incompatible_policy",
                "Checkpoint action shape differs from LIBERO contract (expected [20])",
            )
    else:
        if state.get("shape") != [len(contract.state_names)]:
            raise WorkflowError(
                "incompatible_policy",
                "Checkpoint state shape differs from task contract",
            )
        if action.get("shape") != [len(contract.action_names)]:
            raise WorkflowError(
                "incompatible_policy",
                "Checkpoint action shape differs from task contract",
            )
    empty_keys = {
        f"observation.images.empty_camera_{i}"
        for i in range(config.get("empty_cameras", 0))
    }
    cameras = {
        key: value for key, value in features.items() if value.get("type") == "VISUAL"
    }
    cameras = {key: value for key, value in cameras.items() if key not in empty_keys}
    if set(cameras) != set(contract.cameras):
        raise WorkflowError(
            "incompatible_policy", "Checkpoint camera names differ from task contract"
        )
    for name, feature in cameras.items():
        height, width, channels = contract.cameras[name]
        if feature["shape"] != [channels, height, width]:
            raise WorkflowError("incompatible_policy", f"Camera shape mismatch: {name}")
    allowed = {"observation.state", *cameras, *empty_keys}
    if set(features) - allowed:
        raise WorkflowError(
            "incompatible_policy", "Unsupported checkpoint observation features"
        )


def _checkpoint_directory(path, revision, local_files_only):
    local = Path(path).expanduser()
    if local.is_dir():
        return local.resolve(), None
    if not revision or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise WorkflowError(
            "unpinned_checkpoint",
            "Hub checkpoints require a full 40-character revision",
        )
    hub = require("huggingface_hub", "smolvla")
    try:
        directory = hub.snapshot_download(
            path,
            revision=revision,
            allow_patterns=["config.json", "policy_*.json", "policy_*.safetensors"],
            local_files_only=local_files_only,
        )
    except Exception as exc:
        raise _load_error(
            "checkpoint_unavailable", "Cannot resolve pinned checkpoint", exc
        ) from exc
    return Path(directory), revision


def _normalizer_requires_state(step):
    config = step.get("config", {})
    features = config.get("features", {})
    norm_map = config.get("norm_map", {})
    for feat_name, feat_info in features.items():
        feat_type = feat_info.get("type") if isinstance(feat_info, dict) else None
        norm_type = norm_map.get(feat_name) or norm_map.get(feat_type, "IDENTITY")
        if norm_type != "IDENTITY":
            return True
    return False


def _validate_processors(directory):
    """Missing saved normalization must never silently turn into identity transforms."""
    for filename, registry in (
        ("policy_preprocessor.json", "normalizer_processor"),
        ("policy_postprocessor.json", "unnormalizer_processor"),
    ):
        path = directory / filename
        if not path.is_file():
            raise WorkflowError(
                "invalid_checkpoint", f"Missing saved processor: {filename}"
            )
        steps = read_json(path).get("steps", [])
        normalizers = [step for step in steps if step.get("registry_name") == registry]
        if len(normalizers) != 1:
            raise WorkflowError(
                "invalid_checkpoint", f"Missing saved normalization in {filename}"
            )
        normalizer = normalizers[0]
        if _normalizer_requires_state(normalizer) and not normalizer.get("state_file"):
            raise WorkflowError(
                "invalid_checkpoint", f"Missing saved normalization in {filename}"
            )
        for step in steps:
            if step.get("state_file"):
                state_name = Path(step["state_file"])
                state_path = directory / state_name
                if state_name.name != str(state_name) or not state_path.is_file():
                    raise WorkflowError(
                        "invalid_checkpoint", f"Missing processor state in {filename}"
                    )


def _load_weights(model, checkpoint):
    """Use official PI05 key conversion while propagating strict-load failures."""
    safetensors = require("safetensors.torch", "pi")
    try:
        weights = safetensors.load_file(str(checkpoint))
        if getattr(getattr(model, "config", None), "use_proprioceptive_memory", False):
            # Upstream fills these from fresh initialization when converting a
            # base checkpoint for MEM training. Inference requires trained values.
            missing = [
                f"model.proprio_history_proj.{parameter}"
                for parameter in ("weight", "bias")
                if f"model.proprio_history_proj.{parameter}" not in weights
                and f"proprio_history_proj.{parameter}" not in weights
            ]
            if missing:
                raise ValueError(f"Missing trained PI05 memory weights: {missing}")
        weights = model._convert_openpi_state_dict(weights)
        model.load_state_dict(weights, strict=True)
    except Exception as exc:
        raise _load_error(
            "invalid_checkpoint", "PI05 weight loading failed", exc
        ) from exc


def _smolvla_backbone(repo_id, pin, local_files_only):
    if (
        not isinstance(pin, dict)
        or set(pin) != {"repo_id", "revision"}
        or pin["repo_id"] != repo_id
        or not isinstance(pin["revision"], str)
        or not re.fullmatch(r"[0-9a-f]{40}", pin["revision"])
    ):
        raise WorkflowError(
            "unpinned_backbone",
            "options.backbone must declare the checkpoint's vlm_model_name as repo_id "
            "and a full 40-character revision",
        )
    hub = require("huggingface_hub", "smolvla")
    try:
        directory = hub.snapshot_download(
            repo_id,
            revision=pin["revision"],
            allow_patterns=["*.json", "merges.txt"],
            local_files_only=local_files_only,
        )
    except Exception as exc:
        raise _load_error(
            "processor_unavailable", "Cannot obtain pinned backbone config", exc
        ) from exc
    return Path(directory), dict(pin)


def _saved_tokenizer_repo(directory):
    steps = read_json(directory / "policy_preprocessor.json").get("steps", [])
    tokenizers = [
        step for step in steps if step.get("registry_name") == "tokenizer_processor"
    ]
    if len(tokenizers) != 1:
        raise WorkflowError(
            "invalid_checkpoint", "Expected exactly one saved tokenizer processor"
        )
    repo_id = tokenizers[0].get("config", {}).get("tokenizer_name")
    if not isinstance(repo_id, str) or not repo_id:
        raise WorkflowError(
            "invalid_checkpoint", "Saved tokenizer has no tokenizer_name"
        )
    return repo_id


def _pi05_tokenizer(directory, pin, local_files_only):
    repo_id = _saved_tokenizer_repo(directory)
    if (
        not isinstance(pin, dict)
        or set(pin) != {"repo_id", "revision"}
        or pin["repo_id"] != repo_id
        or not isinstance(pin["revision"], str)
        or not re.fullmatch(r"[0-9a-f]{40}", pin["revision"])
    ):
        raise WorkflowError(
            "unpinned_tokenizer",
            "Experimental PI05 requires options.tokenizer matching the saved tokenizer repo_id "
            "and a full 40-character revision",
        )
    hub = require("huggingface_hub", "pi")
    try:
        snapshot = hub.snapshot_download(
            repo_id,
            revision=pin["revision"],
            allow_patterns=["*.json", "*.model", "*.txt"],
            local_files_only=local_files_only,
        )
    except Exception as exc:
        raise _load_error(
            "processor_unavailable", "Cannot obtain pinned PI05 tokenizer", exc
        ) from exc
    return Path(snapshot), dict(pin)


def _xvla_tokenizer(directory, pin, local_files_only):
    repo_id = _saved_tokenizer_repo(directory)
    if (
        not isinstance(pin, dict)
        or set(pin) != {"repo_id", "revision"}
        or pin["repo_id"] != repo_id
        or not isinstance(pin["revision"], str)
        or not re.fullmatch(r"[0-9a-f]{40}", pin["revision"])
    ):
        raise WorkflowError(
            "unpinned_tokenizer",
            "options.tokenizer must match the saved tokenizer repo_id "
            "and a full 40-character revision",
        )
    hub = require("huggingface_hub", "xvla")
    try:
        snapshot = hub.snapshot_download(
            repo_id,
            revision=pin["revision"],
            allow_patterns=["*.json", "*.model", "*.txt"],
            local_files_only=local_files_only,
        )
    except Exception as exc:
        raise _load_error(
            "processor_unavailable", "Cannot obtain pinned XVLA tokenizer", exc
        ) from exc
    return Path(snapshot), dict(pin)


class _ActionNoise:
    """Supply official policy optional noise without changing its action queue."""

    def __init__(self, torch, config, *, source, policy_device):
        self.torch = torch
        self.source = source
        self.device = "cpu" if source == "cpu" else policy_device
        action_dim = (
            getattr(config, "max_action_dim", None)
            or getattr(config, "dim_action", None)
            or 20
        )
        self.shape = (1, config.chunk_size, action_dim)
        self.n_action_steps = config.n_action_steps
        if not 1 <= self.n_action_steps <= config.chunk_size:
            raise WorkflowError("invalid_config", "Invalid policy action horizon")
        self.generator = None
        self.seed = None
        if source == "cpu":
            self.generator = torch.Generator(device="cpu")
            self.generator.seed()
        self.reset()

    def reset(self, seed=None):
        # A null reset_seed clears episode queues without rewinding the generator.
        self.reset_seed = seed
        if seed is not None:
            self.seed = seed
            if self.generator is not None:
                self.generator.manual_seed(seed)
        if self.generator is not None:
            self.seed = self.generator.initial_seed()
        self.actions_selected = 0
        self.chunk_sha256 = []

    def sample_kwargs(self):
        if self.generator is None or self.actions_selected % self.n_action_steps:
            return {}
        noise = self.torch.normal(
            mean=0.0,
            std=1.0,
            size=self.shape,
            generator=self.generator,
            device="cpu",
            dtype=self.torch.float32,
        )
        self.chunk_sha256.append(hashlib.sha256(noise.numpy().tobytes()).hexdigest())
        return {"noise": noise}

    def metadata(self):
        return {
            "source": self.source,
            "algorithm": "torch.normal",
            "distribution": "standard_normal",
            "device": self.device,
            "dtype": "float32",
            "shape": list(self.shape),
            "generator": "dedicated_cpu"
            if self.generator is not None
            else "policy_default",
            "seed": self.seed,
            "reset_seed": self.reset_seed,
            "n_action_steps": self.n_action_steps,
            "chunk_sha256": self.chunk_sha256.copy(),
        }


_PI05Noise = _ActionNoise


class LeRobotPolicy:
    env_pre = None
    env_post = None

    def __init__(
        self,
        *,
        path,
        revision,
        device,
        execution_horizon,
        contract,
        task_contract,
        local_files_only=False,
        options=None,
    ):
        validate_contract(contract, task_contract)
        options = options or {}
        if set(options) - {"backbone", "tokenizer", "noise_device"}:
            raise WorkflowError("invalid_config", "Unknown LeRobot adapter options")
        noise_device = options.get("noise_device", "policy")
        if noise_device not in ("cpu", "policy"):
            raise WorkflowError("invalid_config", "noise_device must be cpu or policy")
        if not contract.language_required:
            raise WorkflowError(
                "incompatible_policy", "VLA adapter requires a language task contract"
            )
        self.contract = contract
        self.model = None
        self.pre = self.post = None
        self.env_pre = self.env_post = None
        self._noise = None
        directory, resolved_revision = _checkpoint_directory(
            path, revision, local_files_only
        )
        try:
            raw_config = read_json(directory / "config.json")
        except (OSError, ValueError) as exc:
            raise WorkflowError(
                "invalid_checkpoint", "Cannot read checkpoint config.json"
            ) from exc
        validate_features(raw_config, contract)
        model_type = raw_config["type"]
        if (model_type in {"pi05", "xvla"} and "backbone" in options) or (
            model_type == "smolvla"
            and {"tokenizer", "noise_device"}.intersection(options)
        ):
            raise WorkflowError(
                "invalid_config", "Options do not match the selected model type"
            )
        _validate_processors(directory)
        tokenizer_metadata = None
        tokenizer_path = None
        extra = "pi" if model_type == "pi05" else ("xvla" if model_type == "xvla" else "smolvla")
        torch = require("torch", extra)
        self.torch = torch
        resolved_device = resolve_device(device, extra)
        configs = require(
            f"lerobot.policies.{model_type}.configuration_{model_type}", extra
        )
        factory = require("lerobot.policies.factory", extra)
        models = require(f"lerobot.policies.{model_type}.modeling_{model_type}", extra)
        if model_type == "xvla":
            require("lerobot.policies.xvla.processor_xvla", extra)
        if model_type == "pi05":
            config_class = configs.PI05Config
        elif model_type == "smolvla":
            config_class = configs.SmolVLAConfig
        else:
            config_class = configs.XVLAConfig
        config = config_class.from_pretrained(directory)
        config.device = resolved_device
        config.compile_model = False
        config.gradient_checkpointing = False
        if execution_horizon is not None:
            if not 1 <= execution_horizon <= config.chunk_size:
                raise WorkflowError(
                    "invalid_config", "execution_horizon must be within chunk_size"
                )
            config.n_action_steps = execution_horizon
        if model_type in {"pi05", "xvla"}:
            self._noise = _ActionNoise(
                torch, config, source=noise_device, policy_device=resolved_device
            )
        processor_overrides = {"device_processor": {"device": resolved_device}}
        backbone_metadata = None
        if model_type == "smolvla":
            if _saved_tokenizer_repo(directory) != config.vlm_model_name:
                raise WorkflowError(
                    "incompatible_policy",
                    "Saved SmolVLA tokenizer differs from checkpoint backbone",
                )
            backbone, backbone_metadata = _smolvla_backbone(
                config.vlm_model_name, options.get("backbone"), local_files_only
            )
            config.vlm_model_name = str(backbone)
            config.load_vlm_weights = (
                False  # Full policy checkpoint includes these weights.
            )
            processor_overrides["tokenizer_processor"] = {
                "tokenizer_name": str(backbone)
            }
            tokenizer_metadata = backbone_metadata
        elif model_type == "pi05":
            tokenizer_path, tokenizer_metadata = _pi05_tokenizer(
                directory, options.get("tokenizer"), local_files_only
            )
            config.text_tokenizer_name = str(tokenizer_path)
            processor_overrides["tokenizer_processor"] = {
                "tokenizer_name": str(tokenizer_path)
            }
        elif model_type == "xvla":
            steps = read_json(directory / "policy_preprocessor.json").get("steps", [])
            needs_pinned_tokenizer = any(
                step.get("registry_name") == "tokenizer_processor"
                and not (
                    isinstance(step.get("config", {}).get("tokenizer_name"), str)
                    and Path(step["config"]["tokenizer_name"]).exists()
                )
                for step in steps
            )
            if "tokenizer" in options or needs_pinned_tokenizer:
                tokenizer_path, tokenizer_metadata = _xvla_tokenizer(
                    directory, options.get("tokenizer"), local_files_only
                )
                processor_overrides["tokenizer_processor"] = {
                    "tokenizer_name": str(tokenizer_path)
                }
        try:
            self.pre, self.post = factory.make_pre_post_processors(
                config,
                pretrained_path=str(directory),
                preprocessor_overrides=processor_overrides,
            )
        except Exception as exc:
            raise _load_error(
                "processor_unavailable", "Cannot load saved processors/tokenizer", exc
            ) from exc
        checkpoint = directory / "model.safetensors"
        if resolved_revision:
            hub = require("huggingface_hub", extra)
            try:
                checkpoint = Path(
                    hub.hf_hub_download(
                        path,
                        "model.safetensors",
                        revision=resolved_revision,
                        local_files_only=local_files_only,
                    )
                )
            except Exception as exc:
                raise _load_error(
                    "checkpoint_unavailable", "Cannot obtain weights", exc
                ) from exc
        if not checkpoint.is_file():
            raise WorkflowError("invalid_checkpoint", "Missing model.safetensors")
        if model_type == "pi05":
            # PI05 reconstructs several transformer modules during construction.
            # All parameters come from the strict checkpoint load below, so avoid
            # initializing large random weights that are immediately discarded.
            initialization = require("transformers.initialization", "pi")
            with initialization.no_init_weights():
                self.model = models.PI05Policy(config)
            _load_weights(self.model, checkpoint)
        elif model_type == "smolvla":
            self.model = models.SmolVLAPolicy(config)
            try:
                models.SmolVLAPolicy._load_as_safetensor(
                    self.model, str(checkpoint), "cpu", strict=True
                )
            except Exception as exc:
                raise _load_error(
                    "invalid_checkpoint", "SmolVLA weight loading failed", exc
                ) from exc
        elif model_type == "xvla":
            try:
                self.model = models.XVLAPolicy.from_pretrained(
                    str(checkpoint.parent),
                    config=config,
                    local_files_only=True,
                    strict=True,
                )
            except Exception as exc:
                raise _load_error(
                    "invalid_checkpoint", "XVLA weight loading failed", exc
                ) from exc
        self.model.to(resolved_device).eval()
        if (
            model_type == "xvla"
            and len(contract.state_names) == 8
            and len(contract.action_names) == 7
        ):
            xvla_proc = require("lerobot.policies.xvla.processor_xvla", extra)
            self.env_pre, self.env_post = (
                xvla_proc.make_xvla_libero_pre_post_processors()
            )
        self._metadata = {
            "provider": "lerobot",
            "model_type": model_type,
            "path": str(path),
            "revision": resolved_revision,
            "resolved_device": resolved_device,
            "execution_horizon": config.n_action_steps,
            "dtype": str(next(self.model.parameters()).dtype),
            "backbone": backbone_metadata,
            "tokenizer": tokenizer_metadata,
            "experimental": model_type in {"pi05", "xvla"},
            "compile_model": False,
            "torch_version": str(torch.__version__),
            "weight_sha256": _sha256(checkpoint),
            "processor_sha256": {
                item.name: _sha256(item)
                for item in sorted(directory.glob("policy_*"))
                if item.is_file()
            },
            "config_sha256": _sha256(directory / "config.json"),
            "contract": contract.model_dump(mode="json"),
        }
        self.reset()

    def metadata(self):
        metadata = self._metadata.copy()
        if self._noise is not None:
            metadata["noise"] = self._noise.metadata()
        return metadata

    def reset(self, seed=None):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            self.torch.manual_seed(seed)
            if self.torch.cuda.is_available():
                self.torch.cuda.manual_seed_all(seed)
        for component in (
            self.model,
            self.pre,
            self.post,
            self.env_pre,
            self.env_post,
        ):
            if component is not None and hasattr(component, "reset"):
                component.reset()
        if self._noise is not None:
            self._noise.reset(seed)

    def act(self, observation):
        torch = self.torch
        state = np.asarray(observation.get("observation.state"))
        if (
            state.shape != (len(self.contract.state_names),)
            or not np.issubdtype(state.dtype, np.number)
            or not np.isfinite(state).all()
        ):
            raise WorkflowError(
                "invalid_observation", "Expected finite state with declared shape"
            )
        task = observation.get("task")
        if not isinstance(task, str) or not task.strip():
            raise WorkflowError(
                "invalid_observation", "VLA requires a nonempty task instruction"
            )
        batch = {
            "observation.state": torch.as_tensor(state, dtype=torch.float32),
            "task": task,
        }
        for key, shape in self.contract.cameras.items():
            value = np.asarray(observation.get(key))
            if value.dtype != np.uint8 or value.shape != tuple(shape):
                raise WorkflowError(
                    "invalid_observation", f"Expected uint8 HWC RGB: {key} {shape}"
                )
            batch[key] = (
                torch.from_numpy(np.ascontiguousarray(value)).permute(2, 0, 1).float()
                / 255
            )
        with torch.inference_mode():
            if self.env_pre is not None:
                env_batch = {
                    k: v.unsqueeze(0)
                    if isinstance(v, torch.Tensor) and v.ndim in (1, 3)
                    else v
                    for k, v in batch.items()
                }
                batch = self.env_pre(env_batch)
            processed = self.pre(batch)
            kwargs = self._noise.sample_kwargs() if self._noise is not None else {}
            output = self.model.select_action(processed, **kwargs)
            if self._noise is not None:
                self._noise.actions_selected += 1
            action = self.post(policy_action(output))
            if self.env_post is not None:
                action = self.env_post({"action": action})["action"]
        expected = (1, len(self.contract.action_names))
        if tuple(action.shape) != expected:
            raise WorkflowError(
                "invalid_action",
                f"Expected model action {expected}, got {action.shape}",
            )
        result = action[0].detach().cpu().float().numpy()
        if not np.isfinite(result).all():
            raise WorkflowError("invalid_action", "Model produced nonfinite action")
        return result

    def close(self):
        self.model = self.pre = self.post = None
        self.env_pre = self.env_post = None
        self._noise = None
