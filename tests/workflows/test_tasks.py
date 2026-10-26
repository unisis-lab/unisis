"""Contract and boundary tests; native simulator integration is separately marked."""

from types import SimpleNamespace

import numpy as np
import pytest

from unisis.workflows.errors import WorkflowError
from unisis.workflows.tasks import make_task
from unisis.workflows.tasks.base import TaskContract
from unisis.workflows.tasks.libero import LiberoTask, LiberoTaskConfig, _hash_array


def test_contract_rejects_ambiguous_actions():
    with pytest.raises(ValueError, match="equal nonzero"):
        TaskContract(
            robot="panda",
            control_mode="delta",
            action_names=("x",),
            action_units=(),
            action_low=(-1,),
            action_high=(1,),
            control_hz=20,
            state_names=(),
            cameras={},
            language_required=True,
        )
    with pytest.raises(ValueError):
        LiberoTaskConfig(backend="genesis")
    with pytest.raises(WorkflowError, match="Unsupported task"):
        make_task(provider="missing")


def test_state_hash_includes_dtype_and_shape():
    a = np.array([1, 2], dtype=np.float64)
    assert _hash_array(a) == _hash_array(a.copy())
    assert _hash_array(a) != _hash_array(a.reshape(1, 2))
    assert _hash_array(a) != _hash_array(a.astype(np.float32))


def bare_task():
    task = LiberoTask.__new__(LiberoTask)
    task._ready = False
    task.steps = 0
    task.horizon = 2
    task._obs = None
    task._episode = {}
    state = np.array([0.0, 1.0])
    task.env = SimpleNamespace(
        _init_states=np.array([[0.0, 1.0], [1.0, 2.0]]),
        _env=SimpleNamespace(get_sim_state=lambda: state),
        init_state_id=0,
    )
    task._format = lambda raw: raw
    return task


def test_reset_selects_exact_initial_state_and_records_snapshot():
    task = bare_task()
    selected = []

    def reset(*, seed):
        selected.append((seed, task.env.init_state_id))
        task.env.init_state_id += 1
        return {"observation.state": np.zeros(8)}, {}

    task.env.reset = reset
    task.reset(seed=13, initial_state_index=1)
    task.reset(seed=13, initial_state_index=1)
    assert selected == [(13, 1), (13, 1)]
    assert task._episode["initial_state_index"] == 1
    assert task._episode["reset_state_sha256"] == _hash_array(
        task.snapshot()["sim_state"]
    )
    with pytest.raises(WorkflowError, match="initial_state_index"):
        task.reset(seed=13, initial_state_index=2)


def test_step_does_not_conflate_done_and_success_or_silently_clip():
    task = bare_task()
    task._ready = True
    task.env.step = lambda action: ({}, 0.0, True, False, {"is_success": False})
    with pytest.raises(WorkflowError, match="finite"):
        task.step(np.full(7, np.nan))
    _, _, terminated, truncated, info = task.step(np.full(7, 2.0))
    assert terminated and not truncated and not info["success"]
    assert info["action_clipped"]
    assert info["raw_action"] == [2.0] * 7
    assert info["applied_action"] == [1.0] * 7
    with pytest.raises(WorkflowError, match="Reset"):
        task.step(np.zeros(7))


def test_horizon_truncates_and_snapshot_does_not_alias():
    task = bare_task()
    task._ready = True
    task.env.step = lambda action: ({}, 0.0, False, False, {"is_success": False})
    assert not task.step(np.zeros(7))[3]
    assert task.step(np.zeros(7))[3]
    saved = task.snapshot()["sim_state"]
    saved[0] = 100
    assert task.snapshot()["sim_state"][0] == 0


@pytest.mark.integration
def test_libero_native_reset_step_render():
    pytest.importorskip("libero")
    task = make_task(provider="libero", image_size=64, horizon=2)
    try:
        observation = task.reset(seed=7, initial_state_index=0)
        assert observation["observation.state"].shape == (8,)
        assert task.render().shape == (64, 64, 3)
        assert task.render().dtype == np.uint8
        assert task.descriptor()["robot"] == "franka_panda"
        assert task.descriptor()["initial_state_index"] == 0
        assert task.snapshot()["sim_state"].size > 8
        truth = task.read_privileged()
        np.testing.assert_array_equal(truth["sim_state"], task.snapshot()["sim_state"])
        assert "sim_state" not in observation and "metadata" not in observation
        assert set(task.observe()) == set(observation)
        task.step(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]))
        _, _, terminated, truncated, info = task.step(np.zeros(7))
        assert terminated or truncated
        assert isinstance(info["success"], bool)
    finally:
        task.close()


@pytest.mark.integration
def test_official_libero_processing_rotates_once_without_changing_pixel_values():
    pytest.importorskip("lerobot.processor.env_processor")
    task = LiberoTask.__new__(LiberoTask)
    task.env = SimpleNamespace(task_description="pick")
    task.contract = SimpleNamespace(cameras={"observation.images.image": (4, 4, 3)})
    pixels = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
    observation = task._format(
        {
            "robot_state": {
                "eef": {
                    "pos": np.array([1.0, 2.0, 3.0]),
                    "quat": np.array([0.0, 0.0, 0.0, 1.0]),
                },
                "gripper": {"qpos": np.array([0.01, -0.01])},
            },
            "pixels": {"image": pixels},
        }
    )
    np.testing.assert_array_equal(
        observation["observation.images.image"], pixels[::-1, ::-1]
    )
    np.testing.assert_allclose(
        observation["observation.state"], [1, 2, 3, 0, 0, 0, 0.01, -0.01]
    )
    assert observation["observation.state"].dtype == np.float32
    assert observation["observation.images.image"].dtype == np.uint8


def test_native_config_is_noninteractive_and_preserves_existing(tmp_path, monkeypatch):
    import json

    from unisis.workflows.tasks import libero

    monkeypatch.setenv("LIBERO_CONFIG_PATH", str(tmp_path / "config"))
    monkeypatch.setattr(
        libero.importlib.util,
        "find_spec",
        lambda _: SimpleNamespace(
            submodule_search_locations=[str(tmp_path / "package")]
        ),
    )
    libero._prepare_native_config()
    path = tmp_path / "config" / "config.yaml"
    assert json.loads(path.read_text())["init_states"] == str(
        tmp_path / "package/libero/init_files"
    )
    path.write_text("custom: keep\n")
    libero._prepare_native_config()
    assert path.read_text() == "custom: keep\n"


def test_default_native_config_does_not_reuse_global_libero(tmp_path, monkeypatch):
    import json
    import os

    from unisis.workflows.tasks import libero

    monkeypatch.delenv("LIBERO_CONFIG_PATH", raising=False)
    monkeypatch.setattr(libero.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(
        libero.importlib.util,
        "find_spec",
        lambda _: SimpleNamespace(
            submodule_search_locations=[str(tmp_path / "package")]
        ),
    )
    global_config = tmp_path / ".libero/config.yaml"
    global_config.parent.mkdir()
    global_config.write_text("init_states: /another/project/stale\n")
    libero._prepare_native_config()
    selected = libero.Path(os.environ["LIBERO_CONFIG_PATH"]) / "config.yaml"
    assert selected != global_config
    assert json.loads(selected.read_text())["init_states"] == str(
        tmp_path / "package/libero/init_files"
    )
    assert global_config.read_text() == "init_states: /another/project/stale\n"


def test_robot_io_has_no_privileged_state_and_returns_copies():

    task = bare_task()
    sensors = {
        "observation.state": np.zeros(8),
        "observation.images.image": np.zeros((4, 4, 3), dtype=np.uint8),
        "task": "pick",
    }
    task.env.reset = lambda **kwargs: (sensors, {})
    task.env.step = lambda action: (sensors, 1.0, False, False, {"is_success": False})
    task.env.close = lambda: None
    with pytest.raises(WorkflowError, match="Reset"):
        task.observe()
    obs = task.reset(seed=0, initial_state_index=0)
    assert set(obs) == set(sensors)
    truth = task.read_privileged()
    assert "sim_state" in truth and "metadata" in truth
    assert "sim_state" not in obs and "metadata" not in obs
    obs["observation.state"][0] = 100
    assert task.observe()["observation.state"][0] == 0
    truth["sim_state"][0] = 100
    assert task.read_privileged()["sim_state"][0] == 0
    assert task.apply_action(np.zeros(7)) is None
    assert task.steps == 1
    assert set(task.observe()) == set(sensors)
    obs, _, _, _, info = task.step(np.zeros(7))
    assert "success" in info and "success" not in obs
    assert "sim_state" not in obs
    task.close()
    with pytest.raises(WorkflowError, match="Reset"):
        task.observe()


def test_native_numba_cache_failure_is_actionable(tmp_path, monkeypatch):
    from unisis.workflows.tasks import libero

    monkeypatch.setattr(libero, "_prepare_native_config", lambda: None)

    def fail(*args):
        raise RuntimeError(
            "cannot cache function 'mat2quat': no locator available for file '/readonly/transform_utils.py'"
        )

    monkeypatch.setattr(libero, "require", fail)
    with pytest.raises(WorkflowError) as caught:
        make_task(provider="libero")
    assert caught.value.code == "cache_unavailable"
    assert caught.value.category == "storage"
    assert caught.value.stage == "task.load"
    assert "NUMBA_CACHE_DIR" in caught.value.suggested_action


def test_unrelated_runtime_error_is_not_misclassified_as_cache(monkeypatch):
    from unisis.workflows.tasks import libero

    monkeypatch.setattr(libero, "_prepare_native_config", lambda: None)

    def fail(*args):
        raise RuntimeError("unrelated simulator failure")

    monkeypatch.setattr(libero, "require", fail)
    with pytest.raises(RuntimeError, match="unrelated simulator failure"):
        make_task(provider="libero")
