from types import SimpleNamespace

from unisis.workflows.collection.native import collect_native
from unisis.workflows.storage import read_json, write_json
from unisis.workflows.tasks.base import TaskContract


def test_manifest_preserves_policy_lineage_and_actual_dataset_identity(
    tmp_path, monkeypatch
):
    contract = TaskContract(
        robot="test",
        control_mode="joint",
        action_names=("joint",),
        action_units=("rad",),
        action_low=(-1,),
        action_high=(1,),
        control_hz=20,
        state_names=("joint",),
        cameras={},
        language_required=False,
    )
    events = []

    class Sink:
        frames = 12
        episodes = [
            {
                "episode_index": 0,
                "source_trial_index": 3,
                "frames": 12,
                "status": "success",
            }
        ]

        def __init__(self, path, received_contract, **kwargs):
            assert path == tmp_path / "dataset"
            assert received_contract == contract
            assert kwargs == {"repo_id": "owner/custom", "success_only": False}

        def finalize(self):
            events.append("finalize")

    report = {
        "protocol": {
            "policy": {"provider": "example-policy", "revision": "fixed"},
            "task": {"provider": "example-task", "task_id": 9},
        }
    }

    def evaluate(config, run, recorder_factory):
        recorder_factory(contract)
        write_json(tmp_path / "evaluation.json", report)

    monkeypatch.setattr("unisis.workflows.collection.native.NativeLeRobotSink", Sink)
    monkeypatch.setattr("unisis.workflows.collection.native.run_trials", evaluate)
    manifest = {"run_id": "recording", "artifacts": {"evaluation": "evaluation.json"}}
    run = SimpleNamespace(
        path=tmp_path,
        manifest=manifest,
        stopping=False,
        update=lambda **kwargs: manifest.update(kwargs),
    )
    config = SimpleNamespace(
        dataset=SimpleNamespace(repo_id="owner/custom", success_only=False)
    )
    collect_native(config, run)
    saved = read_json(tmp_path / "dataset/meta/workflows.json")
    assert events == ["finalize"]
    assert saved["dataset"] == {"repo_id": "owner/custom", "fps": 20, "frames": 12}
    assert saved["contract"] == contract.model_dump(mode="json")
    assert saved["lineage"]["kind"] == "policy_rollout"
    assert saved["lineage"]["policy"] == report["protocol"]["policy"]
    assert saved["lineage"]["action_target"] == "applied_action"
    assert saved["lineage"]["privileged_observations"] is False
    assert saved["episodes"][0]["source_trial_index"] == 3
    assert manifest["artifacts"]["evaluation"] == "evaluation.json"


def test_cancel_before_dataset_creation_does_not_fail_or_write_manifest(
    tmp_path, monkeypatch
):
    from unisis.cli import load_config
    from unisis.workflows.errors import RunCancelled
    from unisis.workflows.runs import Run, request_stop

    config = load_config("collect", "examples/workflows/collect-native-policy.json")
    with Run(tmp_path / "collect", "collect", config) as run:

        def cancel(config, contract, **kwargs):
            request_stop(run.path)
            assert kwargs["stopping"]()
            raise RunCancelled("policy.rpc.Ready")

        class Task:
            contract = config.policy.contract
            closed = False

            def descriptor(self):
                return {"provider": "test"}

            def close(self):
                self.closed = True

        task = Task()
        monkeypatch.setattr("unisis.workflows.rollout._task_factory", lambda _: task)
        monkeypatch.setattr("unisis.workflows.policies.load_policy", cancel)
        collect_native(config, run)
    assert task.closed
    assert run.manifest["status"] == "cancelled"
    assert "error" not in run.manifest
    assert read_json(run.path / "evaluation.json")["attempted_episodes"] == 0
    assert not (run.path / "dataset/meta/workflows.json").exists()
