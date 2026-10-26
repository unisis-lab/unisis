import numpy as np
import pytest
from pydantic import BaseModel

from unisis.workflows.errors import WorkflowError
from unisis.workflows.evaluation.config import Trial
from unisis.workflows.evaluation.video import EpisodeVideo
from unisis.workflows.rollout import run_trials
from unisis.workflows.runs import Run, request_stop
from unisis.workflows.storage import read_json
from unisis.workflows.tasks.base import TaskContract


class Video(BaseModel):
    mode: str = "none"
    max_frames: int = 3
    camera: str | None = None


class Config(BaseModel):
    task: dict = {}
    policy: dict = {}
    trials: tuple[Trial, ...] = (Trial(seed=1), Trial(seed=2))
    video: Video = Video()


class Task:
    contract = TaskContract(
        robot="test",
        control_mode="joint",
        action_names=("joint",),
        action_units=("rad",),
        action_low=(-1,),
        action_high=(1,),
        control_hz=20,
        state_names=("s",),
        cameras={"observation.images.image": (16, 16, 3)},
        language_required=False,
    )
    horizon = 3

    def __init__(self, outcome="success", fail_on_seed=None):
        self.outcome = outcome
        self.fail_on_seed = fail_on_seed
        self.closed = False

    def descriptor(self):
        return {"provider": "unit-test", "revision": "fixed"}

    def reset(self, *, seed):
        self.seed = seed
        self.steps = 0
        return self.observation()

    def observation(self):
        return {
            "observation.state": np.array([self.steps]),
            "observation.images.image": np.full(
                (16, 16, 3), self.steps, dtype=np.uint8
            ),
        }

    def snapshot(self):
        return {"sim_state": np.array([self.seed, self.steps])}

    def step(self, action):
        if self.seed == self.fail_on_seed:
            raise RuntimeError("injected step failure")
        self.steps += 1
        return (
            self.observation(),
            1,
            self.outcome != "timeout",
            self.outcome == "timeout",
            {"success": self.outcome == "success"},
        )

    def close(self):
        self.closed = True


class Policy:
    def __init__(self, callback=None):
        self.resets = 0
        self.seeds = []
        self.closed = False
        self.callback = callback

    def metadata(self):
        return {"model_id": "unit-test", "revision": "fixed"}

    def reset(self, *, seed):
        self.seeds.append(seed)
        self.resets += 1

    def act(self, obs):
        if self.callback:
            self.callback()
        return [0]

    def close(self):
        self.closed = True


def execute(tmp_path, task, policy=None, config=None):
    config = config or Config()
    policy = policy or Policy()
    with Run(tmp_path / "eval", "benchmark", config) as run:
        run_trials(config, run, lambda _: task, lambda *_: policy)
    return read_json(run.path / "evaluation.json"), run


def test_seed_only_provider_needs_no_benchmark_specific_reset_argument(tmp_path):
    report, _ = execute(tmp_path, Task(), config=Config(trials=(Trial(seed=7),)))
    assert report["episodes"][0]["reset_options"] == {}
    assert report["episodes"][0]["status"] == "success"


def test_provider_options_reach_reset_and_report_unchanged(tmp_path):
    class LayoutTask(Task):
        def __init__(self):
            super().__init__()
            self.layouts = []

        def reset(self, *, seed, layout, difficulty):
            self.layouts.append((seed, layout, difficulty))
            return super().reset(seed=seed)

    options = [
        {"layout": "left", "difficulty": 2},
        {"layout": "right", "difficulty": 3},
    ]
    config = Config(
        trials=tuple(Trial(seed=4, reset_options=value) for value in options)
    )
    task = LayoutTask()
    report, _ = execute(tmp_path, task, config=config)
    assert task.layouts == [(4, "left", 2), (4, "right", 3)]
    assert [row["reset_options"] for row in report["episodes"]] == options


def test_recording_snapshots_pre_action_state_and_applied_action(tmp_path):
    class ReusedObservationTask(Task):
        def reset(self, **kwargs):
            super().reset(**kwargs)
            self.buffer = self.observation()
            self.buffer["privileged.object_pose"] = np.ones(7)
            return self.buffer

        def step(self, action):
            self.buffer["observation.state"][:] = 9
            self.buffer["observation.images.image"][:] = 9
            return (
                self.buffer,
                1.0,
                True,
                False,
                {
                    "success": True,
                    "applied_action": np.array([0.5]),
                    "action_clipped": True,
                },
            )

    class MutatingPolicy(Policy):
        def act(self, obs):
            assert "privileged.object_pose" not in obs
            obs["observation.state"][:] = 77
            return [7.0]

    class Recorder:
        def __init__(self):
            self.frames = []

        def add(self, observation, action):
            self.frames.append((observation, action.copy()))

        def finish_episode(self, row):
            return True

    recorder = Recorder()
    config = Config(trials=(Trial(seed=1),))
    with Run(tmp_path / "eval", "benchmark", config) as run:
        run_trials(
            config,
            run,
            lambda _: ReusedObservationTask(),
            lambda *_: MutatingPolicy(),
            lambda _: recorder,
        )
    observation, action = recorder.frames[0]
    np.testing.assert_array_equal(observation["observation.state"], [0])
    assert np.all(observation["observation.images.image"] == 0)
    assert "privileged.object_pose" not in observation
    np.testing.assert_array_equal(action, [0.5])


@pytest.mark.parametrize("outcome", ["success", "failure", "timeout"])
def test_explicit_task_success_and_trial_snapshots(tmp_path, outcome):
    task, policy = Task(outcome), Policy()
    report, _ = execute(tmp_path, task, policy)
    assert report["completed_episodes"] == 2
    assert report["success_rate"] == (1 if outcome == "success" else 0)
    assert [row["status"] for row in report["episodes"]] == [outcome] * 2
    assert policy.resets == 2 and policy.closed and task.closed
    assert policy.seeds == [1, 2]
    snapshot = report["episodes"][0]["initial_state"]
    with np.load(snapshot["path"], allow_pickle=False) as data:
        np.testing.assert_array_equal(data["sim_state"], [1, 0])
    assert len(snapshot["sha256"]) == len(report["protocol_sha256"]) == 64


def test_failure_preserves_previous_trials_and_closes_resources(tmp_path):
    task, policy = Task(fail_on_seed=2), Policy()
    with pytest.raises(WorkflowError, match="injected"):
        execute(tmp_path, task, policy)
    report = read_json(tmp_path / "eval/evaluation.json")
    assert [row["status"] for row in report["episodes"]] == [
        "success",
        "execution_error",
    ]
    assert report["completed_episodes"] == 1
    assert report["completion_rate"] == 0.5
    assert read_json(tmp_path / "eval/run.json")["status"] == "failed"
    error = report["episodes"][1]["error"]
    assert error["stage"] == "task.step" and error["details"]["trial_index"] == 1
    assert error == read_json(tmp_path / "eval/run.json")["error"]
    assert task.closed and policy.closed


def test_cancellation_preserves_partial_trial(tmp_path):
    task = Task()
    task.horizon = 3
    original_step = task.step

    def step(action):
        obs, reward, _, _, _ = original_step(action)
        return obs, reward, False, False, {"success": False}

    task.step = step
    config = Config()
    with Run(tmp_path / "eval", "benchmark", config) as run:
        policy = Policy(lambda: request_stop(run.path))
        run_trials(config, run, lambda _: task, lambda *_: policy)
    report = read_json(run.path / "evaluation.json")
    assert report["episodes"][0]["status"] == "cancelled"
    assert report["episodes"][0]["steps"] == 1
    assert report["completed_episodes"] == 0 and report["success_rate"] is None
    assert run.manifest["status"] == "cancelled"


def test_policy_failure_closes_task_and_writes_empty_report(tmp_path):
    config, task = Config(), Task()

    def fail(*args):
        raise RuntimeError("incompatible policy")

    with pytest.raises(WorkflowError, match="incompatible"):
        with Run(tmp_path / "eval", "benchmark", config) as run:
            run_trials(config, run, lambda _: task, fail)
    assert task.closed
    assert read_json(run.path / "evaluation.json")["attempted_episodes"] == 0


def test_streaming_video_truncation_terminal_and_failure_retention(
    tmp_path, monkeypatch
):
    import unisis.workflows.rollout as evaluation

    writers = []

    class Writer:
        def __init__(self, *args):
            self.frames = []
            writers.append(self)

        def append(self, rgb):
            self.frames.append(int(rgb[0, 0, 0]))

        def close(self, *, keep):
            self.keep = keep
            return {"path": "clip"} if keep else None

    monkeypatch.setattr(evaluation, "EpisodeVideo", Writer)
    report, _ = execute(tmp_path, Task(), config=Config(video=Video(mode="failures")))
    assert all(writer.frames == [0, 1] and not writer.keep for writer in writers)
    assert all(row["video"] is None for row in report["episodes"])


@pytest.mark.integration
def test_real_video_is_bounded_decodable_and_removed_on_success(tmp_path):
    av = pytest.importorskip("av")
    path = tmp_path / "clip.mp4"
    writer = EpisodeVideo(path, 20, 2)
    for value in range(5):
        writer.append(np.full((16, 16, 3), value, dtype=np.uint8))
    metadata = writer.close(keep=True)
    assert metadata["frames"] == 2 and metadata["truncated"]
    with av.open(str(path)) as stream:
        frames = list(stream.decode(video=0))
    assert len(frames) == 2
    assert float(frames[1].pts * frames[1].time_base) == pytest.approx(1 / 20)
    writer = EpisodeVideo(tmp_path / "success.mp4", 20, 2)
    writer.append(np.zeros((16, 16, 3), dtype=np.uint8))
    assert writer.close(keep=False) is None
    assert (
        not list(tmp_path.glob("*partial*")) and not (tmp_path / "success.mp4").exists()
    )


def test_missing_success_is_execution_error(tmp_path):
    task = Task()
    task.step = lambda action: (task.observation(), 1, True, False, {})
    with pytest.raises(Exception, match="explicit success"):
        execute(tmp_path, task)
    report = read_json(tmp_path / "eval/evaluation.json")
    assert report["episodes"][0]["status"] == "execution_error"
    assert report["completed_episodes"] == 0


def test_failure_video_retained_and_encoding_error_persisted(tmp_path, monkeypatch):
    import unisis.workflows.rollout as evaluation

    class Writer:
        def __init__(self, *args):
            pass

        def append(self, rgb):
            pass

        def close(self, *, keep):
            assert keep
            raise RuntimeError("codec failed")

    monkeypatch.setattr(evaluation, "EpisodeVideo", Writer)
    with pytest.raises(WorkflowError, match="codec failed"):
        execute(tmp_path, Task("failure"), config=Config(video=Video(mode="failures")))
    report = read_json(tmp_path / "eval/evaluation.json")
    assert report["episodes"][0]["status"] == "execution_error"
    assert report["episodes"][0]["video_error"]["message"] == "codec failed"
    assert report["completed_episodes"] == 0


def test_action_clipping_is_audited_per_episode(tmp_path):
    task = Task()

    def step(action):
        task.steps += 1
        return (
            task.observation(),
            0,
            task.steps == 3,
            False,
            {
                "success": task.steps == 3,
                "action_clipped": task.steps in (1, 3),
            },
        )

    task.step = step
    report, _ = execute(tmp_path, task)
    assert [row["action_clipped_steps"] for row in report["episodes"]] == [2, 2]
    assert all(row["steps"] == 3 for row in report["episodes"])


def test_trajectory_records_raw_applied_actions_and_terminal_state(tmp_path):
    task = Task()

    def step(action):
        task.steps += 1
        return (
            task.observation(),
            2.5,
            True,
            False,
            {
                "success": True,
                "raw_action": [1.5],
                "applied_action": [1.0],
                "action_clipped": True,
            },
        )

    task.step = step
    report, _ = execute(tmp_path, task)
    artifact = report["episodes"][0]["trajectory"]
    assert artifact["transitions"] == 1
    with np.load(artifact["path"], allow_pickle=False) as data:
        np.testing.assert_array_equal(data["raw_action"], [[1.5]])
        np.testing.assert_array_equal(data["applied_action"], [[1.0]])
        np.testing.assert_array_equal(data["reward"], [2.5])
        assert data["applied_action_reported"].tolist() == [True]
        assert data["terminated"].tolist() == [True]
        assert data["success"].tolist() == [True]
        assert data["final_observation_state"].tolist() == [1]


def test_requested_camera_is_used_and_recorded(tmp_path, monkeypatch):
    import unisis.workflows.rollout as evaluation

    pixels_seen = []

    class Writer:
        def __init__(self, *args):
            pass

        def append(self, rgb):
            pixels_seen.append(int(rgb[0, 0, 0]))

        def close(self, *, keep):
            return None

    monkeypatch.setattr(evaluation, "EpisodeVideo", Writer)
    task = Task()
    original_observation = task.observation

    def observation():
        return {
            **original_observation(),
            "observation.images.wrist": np.full((16, 16, 3), 99, dtype=np.uint8),
        }

    task.observation = observation
    report, _ = execute(
        tmp_path,
        task,
        config=Config(video=Video(mode="all", camera="observation.images.wrist")),
    )
    assert pixels_seen == [99] * 4
    assert all(
        row["video_camera"] == "observation.images.wrist" for row in report["episodes"]
    )


def test_trajectory_partial_survives_execution_failure(tmp_path):
    task = Task()

    def step(action):
        task.steps += 1
        if task.steps == 2:
            raise RuntimeError("step crashed")
        return task.observation(), 1, False, False, {"success": False}

    task.step = step
    with pytest.raises(WorkflowError, match="crashed"):
        execute(tmp_path, task)
    row = read_json(tmp_path / "eval/evaluation.json")["episodes"][0]
    assert row["status"] == "execution_error" and row["trajectory"]["transitions"] == 1
    with np.load(row["trajectory"]["path"], allow_pickle=False) as data:
        assert data["reward"].tolist() == [1]
        assert data["applied_action_reported"].tolist() == [False]
        assert data["final_observation_state"].tolist() == [1]


@pytest.mark.parametrize(
    "terminated,truncated,success",
    [
        (True, False, "false"),
        (1, False, True),
        (True, "false", True),
        (True, False, 1),
        (True, False, None),
    ],
)
def test_truthy_nonboolean_outcomes_never_count_as_success(
    tmp_path, terminated, truncated, success
):
    task = Task()
    task.step = lambda action: (
        task.observation(),
        1,
        terminated,
        truncated,
        {"success": success},
    )
    with pytest.raises(Exception, match="boolean"):
        execute(tmp_path, task)
    report = read_json(tmp_path / "eval/evaluation.json")
    assert report["episodes"][0]["status"] == "execution_error"
    assert report["success_rate"] is None and report["completed_episodes"] == 0


@pytest.mark.parametrize("phase", ["load", "act"])
def test_rpc_cancellation_is_cancelled_not_execution_error(tmp_path, phase):
    from unisis.workflows.errors import RunCancelled

    config, task = Config(), Task()
    with Run(tmp_path / "eval", "benchmark", config) as run:

        def stop():
            request_stop(run.path)
            raise RunCancelled(
                "policy.rpc.SendPolicyInstructions"
                if phase == "load"
                else "policy.rpc.GetActions"
            )

        def factory(*args):
            if phase == "load":
                stop()
            return Policy(stop)

        run_trials(config, run, lambda _: task, factory)
    report = read_json(run.path / "evaluation.json")
    assert task.closed
    assert run.manifest["status"] == "cancelled"
    assert "error" not in run.manifest
    assert report["completed_episodes"] == 0
    if phase == "act":
        assert report["episodes"][0]["status"] == "cancelled"
        assert report["episodes"][0]["steps"] == 0
    else:
        assert report["attempted_episodes"] == 0
