"""Policy rollouts with native task scoring and explicit dataset provenance."""

from contextlib import suppress

from ..errors import WorkflowError, at_stage
from ..rollout import run_trials
from ..storage import read_json, write_json
from .lerobot import NativeLeRobotSink


def collect_native(config, run):
    sink = None
    contract = None

    def recorder_factory(task_contract):
        nonlocal sink, contract
        contract = task_contract
        sink = NativeLeRobotSink(
            run.path / "dataset",
            task_contract,
            repo_id=config.dataset.repo_id,
            success_only=config.dataset.success_only,
        )
        return sink

    try:
        run_trials(config, run, recorder_factory=recorder_factory)
    except BaseException:
        if sink is not None:
            with suppress(Exception):
                sink.finalize()
        raise
    if sink is None:
        if run.stopping:
            return run.manifest
        raise WorkflowError(
            "execution_failed", "Collection did not initialize a dataset"
        )
    try:
        sink.finalize()
        if sink.frames == 0 and not run.stopping:
            raise WorkflowError(
                "empty_dataset",
                "No completed episodes met the dataset selection rule",
                category="execution",
                details={"success_only": config.dataset.success_only},
                suggested_action=(
                    "Inspect episode results, the collection policy, "
                    "and the episode selection rule."
                ),
            )
        report = read_json(run.path / "evaluation.json")
        manifest = {
            "schema_version": 1,
            "contract": contract.model_dump(mode="json"),
            "lineage": {
                "kind": "policy_rollout",
                "policy": report["protocol"]["policy"],
                "task": report["protocol"]["task"],
                "action_target": "applied_action",
                "run_id": run.manifest["run_id"],
                "success_only": config.dataset.success_only,
                "privileged_observations": False,
            },
            "episodes": sink.episodes,
            "dataset": {
                "repo_id": config.dataset.repo_id,
                "fps": contract.control_hz,
                "frames": sink.frames,
            },
        }
        write_json(run.path / "dataset/meta/workflows.json", manifest)
        run.update(
            artifacts={
                **run.manifest["artifacts"],
                "dataset": str(run.path / "dataset"),
                "dataset_manifest": str(run.path / "dataset/meta/workflows.json"),
                "episodes": len(sink.episodes),
            }
        )
    except Exception as exc:
        raise at_stage(exc, "dataset.finalize") from exc
    return run.manifest
