from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from unisis.workflows.errors import WorkflowError
from unisis.workflows.policies.lerobot import (
    LeRobotPolicy,
    _checkpoint_directory,
    _load_weights,
    _validate_processors,
    validate_contract,
    validate_features,
)
from unisis.workflows.storage import write_json
from unisis.workflows.tasks.base import TaskContract


def contract():
    return TaskContract(
        robot="franka_panda",
        control_mode="osc_pose_delta",
        action_names=("delta_x", "gripper"),
        action_units=("normalized",) * 2,
        action_low=(-1.0,) * 2,
        action_high=(1.0,) * 2,
        control_hz=20,
        state_names=("eef_x", "gripper_qpos"),
        cameras={"observation.images.image": (2, 3, 3)},
        language_required=True,
    )


def checkpoint_config():
    return {
        "type": "smolvla",
        "input_features": {
            "observation.state": {"type": "STATE", "shape": [2]},
            "observation.images.image": {"type": "VISUAL", "shape": [3, 2, 3]},
        },
        "output_features": {"action": {"type": "ACTION", "shape": [2]}},
    }


def test_semantic_mismatch_before_any_model_import(monkeypatch):
    monkeypatch.setattr(
        "unisis.workflows.policies.lerobot.require",
        lambda *args: pytest.fail("imported"),
    )
    other = contract().model_copy(update={"control_mode": "absolute_joint_position"})
    with pytest.raises(WorkflowError, match="control_mode"):
        LeRobotPolicy(
            path="missing",
            revision=None,
            device="auto",
            execution_horizon=None,
            contract=contract(),
            task_contract=other,
        )


def test_checkpoint_features_reject_equal_size_different_cameras():
    config = checkpoint_config()
    validate_features(config, contract())
    config["input_features"]["observation.images.wrist"] = config["input_features"].pop(
        "observation.images.image"
    )
    with pytest.raises(WorkflowError, match="camera names"):
        validate_features(config, contract())
    config = checkpoint_config()
    config["input_features"]["observation.state"]["shape"] = [3]
    with pytest.raises(WorkflowError, match="state shape"):
        validate_features(config, contract())


def test_contract_camera_orientation_and_units_are_not_inferred():
    with pytest.raises(WorkflowError, match="action_units"):
        validate_contract(
            contract(), contract().model_copy(update={"action_units": ("m", "m")})
        )
    with pytest.raises(WorkflowError, match="control_hz"):
        validate_contract(contract(), contract().model_copy(update={"control_hz": 30}))


def test_remote_checkpoint_must_be_pinned():
    with pytest.raises(WorkflowError, match="revision"):
        _checkpoint_directory("org/model", "main", False)


def test_missing_normalization_is_rejected(tmp_path):
    write_json(
        tmp_path / "policy_preprocessor.json",
        {"steps": [{"registry_name": "normalizer_processor", "config": {}}]},
    )
    with pytest.raises(WorkflowError, match="normalization"):
        _validate_processors(tmp_path)


def test_pi05_corrupt_weights_never_yield_random_model(monkeypatch):
    def broken(path):
        raise ValueError("corrupt weights")

    monkeypatch.setattr(
        "unisis.workflows.policies.lerobot.require",
        lambda *args: SimpleNamespace(load_file=broken),
    )
    with pytest.raises(WorkflowError, match="weight loading failed"):
        _load_weights(SimpleNamespace(), "bad.safetensors")


def test_chunk_ownership_processors_and_reset():
    torch = pytest.importorskip("torch")
    calls = []

    class Model:
        def __init__(self):
            self.queue = deque()
            self.predictions = 0

        def reset(self):
            self.queue.clear()

        def select_action(self, batch):
            if not self.queue:
                self.predictions += 1
                self.queue.extend(
                    [torch.tensor([[0.1, 0.2]]), torch.tensor([[0.3, 0.4]])]
                )
            return self.queue.popleft()

    class Processor:
        def __init__(self, kind):
            self.kind = kind
            self.resets = 0

        def reset(self):
            self.resets += 1

        def __call__(self, value):
            calls.append(self.kind)
            if self.kind == "pre":
                assert value["observation.images.image"].shape == (3, 2, 3)
                assert value["observation.images.image"].max() == 1
                assert value["task"] == "pick up object"
                return value
            return value * 2  # Native checkpoint unnormalization must run.

    policy = LeRobotPolicy.__new__(LeRobotPolicy)
    policy.torch = torch
    policy.contract = contract()
    policy.model = Model()
    policy.pre, policy.post = Processor("pre"), Processor("post")
    obs = {
        "observation.state": np.zeros(2),
        "observation.images.image": np.full((2, 3, 3), 255, dtype=np.uint8),
        "task": "pick up object",
    }
    assert np.allclose(policy.act(obs), [0.2, 0.4])
    assert np.allclose(policy.act(obs), [0.6, 0.8])
    assert policy.model.predictions == 1
    policy.reset()
    assert policy.pre.resets == policy.post.resets == 1
    assert np.allclose(policy.act(obs), [0.2, 0.4])
    assert policy.model.predictions == 2
    assert calls == ["pre", "post"] * 3
    with pytest.raises(WorkflowError, match="state"):
        policy.act({**obs, "observation.state": np.zeros(3)})
    with pytest.raises(WorkflowError, match="uint8"):
        policy.act({**obs, "observation.images.image": np.zeros((2, 3, 3))})
    policy.model.select_action = lambda batch: torch.zeros(1, 3)
    with pytest.raises(WorkflowError, match="Expected model action"):
        policy.act(obs)
    policy.model.select_action = lambda batch: torch.tensor([[float("nan"), 0]])
    with pytest.raises(WorkflowError, match="nonfinite"):
        policy.act(obs)


def test_episode_seed_controls_stochastic_sampling():
    torch = pytest.importorskip("torch")
    policy = LeRobotPolicy.__new__(LeRobotPolicy)
    policy.torch = torch
    policy.model = policy.pre = policy.post = None
    policy.reset(seed=17)
    first = torch.randn(4)
    policy.reset(seed=17)
    assert torch.equal(first, torch.randn(4))
    policy.reset(seed=18)
    assert not torch.equal(first, torch.randn(4))


def test_backbone_pin_is_explicit_and_matches_checkpoint(monkeypatch):
    from unisis.workflows.policies.lerobot import _smolvla_backbone

    monkeypatch.setattr(
        "unisis.workflows.policies.lerobot.require",
        lambda *args: pytest.fail("network"),
    )
    for pin in (
        None,
        {},
        {"repo_id": "wrong", "revision": "a" * 40},
        {"repo_id": "org/backbone", "revision": "main"},
    ):
        with pytest.raises(WorkflowError, match="options.backbone"):
            _smolvla_backbone("org/backbone", pin, True)


def test_pi05_tokenizer_requires_matching_pin_before_network(tmp_path, monkeypatch):
    from unisis.workflows.policies.lerobot import _pi05_tokenizer

    write_json(
        tmp_path / "policy_preprocessor.json",
        {
            "steps": [
                {
                    "registry_name": "tokenizer_processor",
                    "config": {"tokenizer_name": "google/paligemma-3b-pt-224"},
                }
            ]
        },
    )
    monkeypatch.setattr(
        "unisis.workflows.policies.lerobot.require",
        lambda *args: pytest.fail("network before pin validation"),
    )
    for pin in (
        None,
        {},
        {"repo_id": "wrong", "revision": "a" * 40},
        {"repo_id": "google/paligemma-3b-pt-224", "revision": "main"},
    ):
        with pytest.raises(WorkflowError, match="options.tokenizer"):
            _pi05_tokenizer(tmp_path, pin, True)


def test_pi05_tokenizer_snapshot_preserves_offline_and_revision(tmp_path, monkeypatch):
    from unisis.workflows.policies.lerobot import _pi05_tokenizer

    pin = {"repo_id": "google/paligemma-3b-pt-224", "revision": "b" * 40}
    write_json(
        tmp_path / "policy_preprocessor.json",
        {
            "steps": [
                {
                    "registry_name": "tokenizer_processor",
                    "config": {"tokenizer_name": pin["repo_id"]},
                }
            ]
        },
    )
    calls = []

    def snapshot(repo_id, **kwargs):
        calls.append((repo_id, kwargs))
        return str(tmp_path)

    monkeypatch.setattr(
        "unisis.workflows.policies.lerobot.require",
        lambda *args: SimpleNamespace(snapshot_download=snapshot),
    )
    path, metadata = _pi05_tokenizer(tmp_path, pin, True)
    assert path == tmp_path
    assert metadata == pin
    assert calls == [
        (
            pin["repo_id"],
            {
                "revision": pin["revision"],
                "allow_patterns": ["*.json", "*.model", "*.txt"],
                "local_files_only": True,
            },
        )
    ]

    def unavailable(*args, **kwargs):
        raise FileNotFoundError("not cached")

    monkeypatch.setattr(
        "unisis.workflows.policies.lerobot.require",
        lambda *args: SimpleNamespace(snapshot_download=unavailable),
    )
    with pytest.raises(WorkflowError, match="pinned PI05 tokenizer"):
        _pi05_tokenizer(tmp_path, pin, True)


def test_pi05_processor_uses_pinned_local_tokenizer(tmp_path, monkeypatch):
    import unisis.workflows.policies.lerobot as adapter

    config = checkpoint_config()
    config["type"] = "pi05"
    write_json(tmp_path / "config.json", config)
    write_json(
        tmp_path / "policy_preprocessor.json",
        {
            "steps": [
                {
                    "registry_name": "tokenizer_processor",
                    "config": {"tokenizer_name": "org/tokenizer"},
                }
            ]
        },
    )
    monkeypatch.setattr(
        adapter, "_checkpoint_directory", lambda *args: (tmp_path, None)
    )
    monkeypatch.setattr(adapter, "_validate_processors", lambda *args: None)
    monkeypatch.setattr(adapter, "resolve_device", lambda *args: "cpu")
    observed = {}

    def processors(*args, **kwargs):
        observed.update(kwargs)
        raise RuntimeError("stop before model allocation")

    modules = {
        "huggingface_hub": SimpleNamespace(
            snapshot_download=lambda *args, **kwargs: str(tmp_path)
        ),
        "torch": SimpleNamespace(),
        "lerobot.policies.pi05.configuration_pi05": SimpleNamespace(
            PI05Config=SimpleNamespace(
                from_pretrained=lambda *args: SimpleNamespace(chunk_size=50)
            )
        ),
        "lerobot.policies.factory": SimpleNamespace(
            make_pre_post_processors=processors
        ),
        "lerobot.policies.pi05.modeling_pi05": SimpleNamespace(),
    }
    monkeypatch.setattr(adapter, "require", lambda name, extra: modules[name])
    with pytest.raises(WorkflowError, match="stop before model allocation"):
        LeRobotPolicy(
            path=str(tmp_path),
            revision=None,
            device="cpu",
            execution_horizon=None,
            contract=contract(),
            task_contract=contract(),
            local_files_only=True,
            options={"tokenizer": {"repo_id": "org/tokenizer", "revision": "a" * 40}},
        )
    assert observed["preprocessor_overrides"]["tokenizer_processor"] == {
        "tokenizer_name": str(tmp_path)
    }


@pytest.mark.parametrize("wrapped", [False, True])
def test_checkpoint_cache_permission_has_storage_recovery(monkeypatch, wrapped):
    import errno

    import unisis.workflows.policies.lerobot as adapter

    def download(*args, **kwargs):
        try:
            raise PermissionError(
                errno.EACCES, "Permission denied", "/cache/hub/models/.lock"
            )
        except PermissionError as exc:
            if wrapped:
                raise RuntimeError("snapshot loading failed") from exc
            raise

    monkeypatch.setattr(
        adapter, "require", lambda *args: SimpleNamespace(snapshot_download=download)
    )
    with pytest.raises(WorkflowError) as caught:
        _checkpoint_directory("org/model", "a" * 40, False)
    error = caught.value
    assert error.code == "checkpoint_unavailable"
    assert error.category == "storage"
    assert error.details["path"] == "/cache/hub/models/.lock"
    assert error.details["reason"] == "permission_denied"
    assert (
        "HF_HOME" in error.suggested_action and "HF_HUB_CACHE" in error.suggested_action
    )
    assert "uv sync" not in error.suggested_action


def test_checkpoint_network_failure_is_not_a_permission_failure(monkeypatch):
    import unisis.workflows.policies.lerobot as adapter

    def download(*args, **kwargs):
        raise ConnectionError("cannot connect")

    monkeypatch.setattr(
        adapter, "require", lambda *args: SimpleNamespace(snapshot_download=download)
    )
    with pytest.raises(WorkflowError) as caught:
        _checkpoint_directory("org/model", "a" * 40, True)
    error = caught.value
    assert error.category == "dependency"
    assert error.details == {"exception_type": "ConnectionError"}
    assert "local_files_only" in error.suggested_action
    assert "permissions" not in error.suggested_action


def test_weight_loader_deferred_import_is_not_a_corrupt_checkpoint(monkeypatch):
    import unisis.workflows.policies.lerobot as adapter

    def load_file(*args):
        raise ModuleNotFoundError("missing optional codec", name="optional_codec")

    monkeypatch.setattr(
        adapter, "require", lambda *args: SimpleNamespace(load_file=load_file)
    )
    with pytest.raises(WorkflowError) as caught:
        _load_weights(SimpleNamespace(), "checkpoint.safetensors")
    assert caught.value.code == "dependency_unavailable"
    assert caught.value.details["module"] == "optional_codec"


@pytest.mark.parametrize("failure_point", ["processor", "constructor"])
def test_deferred_model_dependencies_survive_policy_boundary(
    tmp_path, monkeypatch, failure_point
):
    import unisis.workflows.policies.lerobot as adapter
    from unisis.workflows.errors import at_stage

    config = checkpoint_config()
    config["type"] = "pi05"
    write_json(tmp_path / "config.json", config)
    (tmp_path / "model.safetensors").touch()
    monkeypatch.setattr(
        adapter, "_checkpoint_directory", lambda *args: (tmp_path, None)
    )
    monkeypatch.setattr(adapter, "_validate_processors", lambda *args: None)
    monkeypatch.setattr(adapter, "_pi05_tokenizer", lambda *args: (tmp_path, {}))
    monkeypatch.setattr(adapter, "resolve_device", lambda *args: "cpu")

    def missing(*args, **kwargs):
        raise ModuleNotFoundError(
            "missing optional component", name="optional_component"
        )

    modules = {
        "torch": SimpleNamespace(),
        "lerobot.policies.pi05.configuration_pi05": SimpleNamespace(
            PI05Config=SimpleNamespace(
                from_pretrained=lambda *args: SimpleNamespace(chunk_size=50)
            )
        ),
        "lerobot.policies.factory": SimpleNamespace(
            make_pre_post_processors=missing
            if failure_point == "processor"
            else lambda *args, **kwargs: (None, None)
        ),
        "lerobot.policies.pi05.modeling_pi05": SimpleNamespace(PI05Policy=missing),
    }
    monkeypatch.setattr(adapter, "require", lambda name, extra: modules[name])
    with pytest.raises((WorkflowError, ImportError)) as caught:
        LeRobotPolicy(
            path=str(tmp_path),
            revision=None,
            device="cpu",
            execution_horizon=None,
            contract=contract(),
            task_contract=contract(),
            local_files_only=True,
        )
    error = at_stage(caught.value, "policy.load")
    assert error.code == "dependency_unavailable"
    assert error.category == "dependency"
    assert error.details["module"] == "optional_component"
    assert error.stage == "policy.load"
