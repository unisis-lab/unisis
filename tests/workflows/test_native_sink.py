from types import SimpleNamespace

import numpy as np
import pytest

from unisis.workflows.collection.lerobot import NativeLeRobotSink
from unisis.workflows.errors import WorkflowError
from unisis.workflows.tasks.base import TaskContract


def contract(camera_count=3):
    return TaskContract(
        robot="test-arm",
        control_mode="joint-position",
        action_names=("joint",),
        action_units=("radian",),
        action_low=(-1,),
        action_high=(1,),
        control_hz=10,
        state_names=("position", "velocity", "torque"),
        language_required=True,
        cameras={
            f"observation.images.camera{i}": (32, 32, 3) for i in range(camera_count)
        },
    )


def observation(spec):
    return {
        "observation.state": np.array([0.1, 0.2, 0.3], dtype=np.float32),
        "task": "Lift the cube",
        **{
            key: np.full(shape, 70, dtype=np.uint8)
            for key, shape in spec.cameras.items()
        },
    }


class FakeDataset:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.pending = []
        self.saved = []
        self.finalized = 0

    def add_frame(self, frame):
        frame.pop("task")  # Native writer mutates its argument.
        self.pending.append(frame)

    def save_episode(self, **kwargs):
        self.saved.append(self.pending)
        self.pending = []

    def clear_episode_buffer(self):
        self.pending = []

    def finalize(self):
        self.finalized += 1


@pytest.fixture
def fake(monkeypatch):
    created = []

    def create(**kwargs):
        dataset = FakeDataset(**kwargs)
        created.append(dataset)
        return dataset

    monkeypatch.setattr(
        "unisis.workflows.collection.lerobot.require",
        lambda *args: SimpleNamespace(LeRobotDataset=SimpleNamespace(create=create)),
    )
    return created


def test_native_contract_mapping_and_source_filtering(tmp_path, fake):
    spec = contract()
    sink = NativeLeRobotSink(tmp_path / "data", spec)
    obs = observation(spec)
    sink.add(obs, np.array([0.5]))
    assert obs["task"] == "Lift the cube"
    obs["observation.state"][:] = 9
    assert fake[0].pending[0]["observation.state"][0] == pytest.approx(0.1)
    assert not sink.finish_episode({"index": 0, "status": "timeout"})
    sink.add(observation(spec), [0.25])
    assert sink.finish_episode({"index": 1, "status": "success"})
    assert sink.episodes == [
        {"episode_index": 0, "source_trial_index": 1, "frames": 1, "status": "success"}
    ]
    assert sink.frames == 1
    assert fake[0].kwargs["fps"] == 10
    assert fake[0].kwargs["features"]["action"]["shape"] == (1,)
    assert (
        len([key for key in sink.features if key.startswith("observation.images")]) == 3
    )


def test_vision_only_contract_omits_state(tmp_path, fake):
    spec = contract(1).model_copy(update={"state_names": ()})
    sink = NativeLeRobotSink(tmp_path / "data", spec)
    obs = observation(spec)
    del obs["observation.state"]
    sink.add(obs, [0.25])
    assert "observation.state" not in sink.features
    assert "observation.state" not in fake[0].pending[0]
    assert sink.finish_episode({"index": 0, "status": "success"})


@pytest.mark.parametrize(
    "status", ["cancelled", "execution_error", "failure", "timeout"]
)
def test_discard_partial_and_optionally_keep_completed(tmp_path, fake, status):
    spec = contract(0)
    sink = NativeLeRobotSink(tmp_path / "data", spec, success_only=False)
    sink.add(observation(spec), [0])
    assert sink.finish_episode({"index": 0, "status": status}) == (
        status in {"failure", "timeout"}
    )
    assert not fake[0].pending


@pytest.mark.parametrize("bad", ["state", "camera", "task", "action", "bounds"])
def test_invalid_frame_never_reaches_writer(tmp_path, fake, bad):
    spec = contract()
    sink = NativeLeRobotSink(tmp_path / "data", spec)
    obs = observation(spec)
    action = [0]
    if bad == "state":
        obs["observation.state"][0] = np.nan
    elif bad == "camera":
        obs["observation.images.camera0"] = np.zeros((3, 32, 32), dtype=np.uint8)
    elif bad == "task":
        del obs["task"]
    elif bad == "bounds":
        action = [2]
    else:
        action = [0, 0]
    with pytest.raises(WorkflowError, match="task|shape|bounds"):
        sink.add(obs, action)
    assert not fake[0].pending


def test_finalize_discards_partial_without_empty_dataset_error(tmp_path, fake):
    spec = contract()
    sink = NativeLeRobotSink(tmp_path / "data", spec)
    sink.add(observation(spec), [0])
    sink.finalize()
    sink.finalize()
    assert fake[0].finalized == 1
    assert not fake[0].pending
    assert sink.frames == 0


def test_finalization_preserves_first_cleanup_error(tmp_path, fake, monkeypatch):
    sink = NativeLeRobotSink(tmp_path / "data", contract())

    def clear():
        raise OSError("clear failed")

    def finalize():
        raise OSError("close failed")

    monkeypatch.setattr(fake[0], "clear_episode_buffer", clear)
    monkeypatch.setattr(fake[0], "finalize", finalize)
    with pytest.raises(WorkflowError, match="clear failed"):
        sink.finalize()


def test_bad_source_index_rejected_before_commit(tmp_path, fake):
    spec = contract(0)
    sink = NativeLeRobotSink(tmp_path / "data", spec)
    sink.add(observation(spec), [0])
    with pytest.raises(WorkflowError, match="trial index"):
        sink.finish_episode({"status": "success"})
    assert not fake[0].saved


@pytest.mark.integration
def test_native_lerobot_vision_only_readback(tmp_path):
    native = pytest.importorskip("lerobot.datasets.lerobot_dataset")
    spec = contract(1).model_copy(update={"state_names": ()})
    root = tmp_path / "dataset"
    sink = NativeLeRobotSink(root, spec)
    obs = observation(spec)
    del obs["observation.state"]
    for _ in range(2):
        sink.add(obs, [0.1])
    sink.finish_episode({"index": 0, "status": "success"})
    sink.finalize()
    loaded = native.LeRobotDataset("local/unisis", root=root, video_backend="pyav")
    assert len(loaded) == 2
    assert "observation.state" not in loaded.features
    assert "observation.state" not in loaded[0]


@pytest.mark.integration
def test_native_lerobot_three_camera_readback(tmp_path):
    pytest.importorskip("lerobot.datasets.lerobot_dataset")
    spec = contract()
    sink = NativeLeRobotSink(tmp_path / "dataset", spec)
    for source in (1, 3):
        for _ in range(2):
            sink.add(observation(spec), [0.1])
        assert sink.finish_episode({"index": source, "status": "success"})
    sink.add(observation(spec), [0.2])
    sink.finalize()
    sink.finalize()
    assert sink.frames == 4
    assert [episode["source_trial_index"] for episode in sink.episodes] == [1, 3]


@pytest.mark.parametrize(
    "failure,code,category",
    [
        (
            PermissionError(
                1, "Operation not permitted", "/readonly/hf-datasets/cache.lock"
            ),
            "storage_failed",
            "storage",
        ),
        (OSError(28, "No space left on device"), "storage_failed", "storage"),
        (
            ModuleNotFoundError("decoder unavailable"),
            "dependency_unavailable",
            "dependency",
        ),
        (ValueError("malformed dataset"), "invalid_dataset", "configuration"),
    ],
)
def test_readback_error_preserves_recovery_category(
    tmp_path, fake, failure, code, category
):
    spec = contract(camera_count=0)
    sink = NativeLeRobotSink(tmp_path / "dataset", spec)
    sink.add(observation(spec), [0.1])
    sink.finish_episode({"index": 0, "status": "success"})

    def fail_readback(*args, **kwargs):
        raise failure

    sink._module.LeRobotDataset = fail_readback
    with pytest.raises(WorkflowError) as caught:
        sink.finalize()
    error = caught.value
    assert error.code == code and error.category == category
    assert error.stage == "collection.dataset.verify"
    assert fake[0].finalized == 1
    if isinstance(failure, PermissionError):
        assert error.details["path"] == failure.filename
        assert "HF_DATASETS_CACHE" in error.suggested_action
