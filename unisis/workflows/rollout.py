"""Reproducible native task trials and optional trajectory recording."""

import contextlib
import hashlib
import json
import os

import numpy as np

from .errors import RunCancelled, WorkflowError, at_stage
from .evaluation.video import EpisodeVideo
from .observations import policy_observation
from .storage import write_json


def _hash(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _error(exc, stage="eval.execute"):
    return at_stage(exc, stage).as_dict()


def _snapshot(path, values):
    arrays = {key: np.asarray(value) for key, value in values.items()}
    if any(array.dtype.hasobject for array in arrays.values()):
        raise WorkflowError(
            "invalid_snapshot", "Snapshots cannot contain Python objects"
        )
    temporary = path.with_suffix(".partial.npz")
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _rgb(observation, camera=None):
    if camera is not None:
        if not camera.startswith("observation.images.") or camera not in observation:
            raise WorkflowError(
                "missing_video_camera", f"Requested RGB camera is unavailable: {camera}"
            )
        return camera, observation[camera]
    for key, value in observation.items():
        if key.startswith("observation.images."):
            return key, value
    raise WorkflowError(
        "missing_video_camera", "Video recording requires a task RGB camera"
    )


def _task_factory(config):
    from .tasks import make_task

    return make_task(provider=config.provider, **config.options.model_dump())


def _policy_factory(config, contract, *, stopping=None):
    from .policies import load_policy

    return load_policy(config, contract, stopping=stopping)


def run_trials(
    config, run, task_factory=None, policy_factory=None, recorder_factory=None
):
    """Persist every attempted trial; execution errors fail the run, never score as success."""
    task = policy = None
    recorder = None
    results = []
    protocol = {
        "schema_version": 1,
        "config": config.model_dump(mode="json"),
        "versions": run.manifest["versions"],
        "runtime": run.manifest.get("runtime"),
    }

    def persist():
        completed = [
            row for row in results if row["status"] in ("success", "failure", "timeout")
        ]
        successes = sum(row["status"] == "success" for row in completed)
        report = {
            "schema_version": 2,
            "protocol": protocol,
            "protocol_sha256": _hash(protocol),
            "episodes": results,
            "planned_episodes": len(config.trials),
            "attempted_episodes": len(results),
            "completed_episodes": len(completed),
            "completion_rate": len(completed) / len(config.trials),
            "success_rate": successes / len(completed) if completed else None,
        }
        write_json(run.path / "evaluation.json", report)
        run.update(
            artifacts={"evaluation": str(run.path / "evaluation.json")},
            metrics={
                key: report[key]
                for key in (
                    "planned_episodes",
                    "attempted_episodes",
                    "completed_episodes",
                    "completion_rate",
                    "success_rate",
                )
            },
        )

    persist()
    stage = "task.load"
    try:
        if run.stopping:
            raise RunCancelled(stage)
        task = (task_factory or _task_factory)(config.task)
        protocol.update(
            task=task.descriptor(), contract=task.contract.model_dump(mode="json")
        )
        persist()
        stage = "policy.load"
        if run.stopping:
            raise RunCancelled(stage)
        policy = (
            policy_factory(config.policy, task.contract)
            if policy_factory is not None
            else _policy_factory(
                config.policy, task.contract, stopping=lambda: run.stopping
            )
        )
        protocol.update(policy=policy.metadata())
        persist()
        if recorder_factory is not None:
            stage = "dataset.create"
            recorder = recorder_factory(task.contract)
        for index, trial in enumerate(config.trials):
            if run.stopping:
                break
            row = {
                "index": index,
                "seed": trial.seed,
                "reset_options": trial.reset_options,
                "status": "running",
                "success": None,
                "steps": 0,
                "action_clipped_steps": 0,
                "return": 0.0,
                "terminated": False,
                "truncated": False,
                "video": None,
            }
            results.append(row)
            persist()
            video = None
            caught = None
            observation = None
            trajectory = {
                key: []
                for key in (
                    "raw_action",
                    "applied_action",
                    "applied_action_reported",
                    "reward",
                    "terminated",
                    "truncated",
                    "success",
                    "action_clipped",
                )
            }
            try:
                stage = "task.reset"
                observation = task.reset(seed=trial.seed, **trial.reset_options)
                row["task"] = task.descriptor()
                stage = "artifact.initial_state"
                row["initial_state"] = _snapshot(
                    run.path / f"initial-state-{index:06d}.npz", task.snapshot()
                )
                row["initial_state"]["visibility"] = "privileged"
                persist()
                stage = "policy.reset"
                policy.reset(seed=trial.seed)
                if config.video.mode != "none":
                    stage = "artifact.video"
                    video = EpisodeVideo(
                        run.path / "videos" / f"episode-{index:06d}.mp4",
                        task.contract.control_hz,
                        config.video.max_frames,
                    )
                    camera, pixels = _rgb(observation, config.video.camera)
                    row["video_camera"] = camera
                    video.append(pixels)
                for _ in range(task.horizon):
                    if run.stopping:
                        row.update(status="cancelled")
                        break
                    stage = "policy.act"
                    previous_observation = (
                        policy_observation(observation, task.contract)
                        if recorder is not None
                        else None
                    )
                    action = policy.act(policy_observation(observation, task.contract))
                    stage = "task.step"
                    observation, reward, terminated, truncated, info = task.step(action)
                    row["steps"] += 1
                    if any(
                        not isinstance(flag, (bool, np.bool_))
                        for flag in (terminated, truncated)
                    ):
                        raise WorkflowError(
                            "invalid_task_result",
                            "Task terminal flags must be booleans",
                        )
                    if not isinstance(info.get("success"), (bool, np.bool_)):
                        raise WorkflowError(
                            "invalid_task_result",
                            "Task must report explicit success as a boolean",
                        )
                    row["action_clipped_steps"] += int(
                        bool(info.get("action_clipped", False))
                    )
                    reward = float(reward)
                    if not np.isfinite(reward):
                        raise WorkflowError(
                            "invalid_task_result", "Task reward must be finite"
                        )
                    if recorder is not None:
                        stage = "dataset.record"
                        if "applied_action" not in info:
                            raise WorkflowError(
                                "invalid_task_result",
                                "Recording requires the task's applied_action",
                            )
                        recorder.add(
                            policy_observation(previous_observation, task.contract),
                            info["applied_action"],
                        )
                    row["return"] += reward
                    trajectory["raw_action"].append(
                        np.asarray(info.get("raw_action", action)).copy()
                    )
                    trajectory["applied_action"].append(
                        np.asarray(info.get("applied_action", action)).copy()
                    )
                    trajectory["applied_action_reported"].append(
                        "applied_action" in info
                    )
                    trajectory["reward"].append(reward)
                    trajectory["terminated"].append(bool(terminated))
                    trajectory["truncated"].append(bool(truncated))
                    trajectory["success"].append(bool(info.get("success", False)))
                    trajectory["action_clipped"].append(
                        bool(info.get("action_clipped", False))
                    )
                    row.update(terminated=bool(terminated), truncated=bool(truncated))
                    if video is not None:
                        video.append(_rgb(observation, row["video_camera"])[1])
                    if info["success"] or terminated or truncated:
                        status = (
                            "success"
                            if info["success"]
                            else "timeout"
                            if truncated
                            else "failure"
                        )
                        row.update(status=status, success=bool(info["success"]))
                        break
                else:
                    row.update(status="timeout", success=False, truncated=True)
                    if trajectory["truncated"]:
                        trajectory["truncated"][-1] = True
            except BaseException as exc:
                caught = (
                    exc
                    if isinstance(exc, (KeyboardInterrupt, RunCancelled))
                    else at_stage(
                        exc, stage, details={"trial_index": index, "step": row["steps"]}
                    )
                )
                row.update(
                    status="cancelled"
                    if isinstance(exc, (KeyboardInterrupt, RunCancelled))
                    else "execution_error",
                    success=None,
                    error=_error(caught, stage),
                )
            finally:
                if recorder is not None:
                    try:
                        row["recorded"] = bool(recorder.finish_episode(row))
                    except Exception as exc:
                        row["recording_error"] = _error(exc, "dataset.episode")
                        if caught is None:
                            caught = at_stage(exc, "dataset.episode")
                            row.update(
                                status="execution_error",
                                success=None,
                                error=_error(caught),
                            )
                try:
                    arrays = {
                        key: np.asarray(value) for key, value in trajectory.items()
                    }
                    if observation is not None and "observation.state" in observation:
                        arrays["final_observation_state"] = np.asarray(
                            observation["observation.state"]
                        )
                    row["trajectory"] = _snapshot(
                        run.path / f"trajectory-{index:06d}.npz", arrays
                    )
                    row["trajectory"]["transitions"] = len(trajectory["reward"])
                except Exception as exc:
                    row["trajectory_error"] = _error(exc, "artifact.trajectory")
                    if caught is None:
                        caught = at_stage(exc, "artifact.trajectory")
                        row.update(
                            status="execution_error", success=None, error=_error(caught)
                        )
                if video is not None:
                    try:
                        row["video"] = video.close(
                            keep=config.video.mode == "all"
                            or row["status"] != "success"
                        )
                    except Exception as exc:
                        row["video_error"] = _error(exc, "artifact.video")
                        if caught is None:
                            caught = at_stage(exc, "artifact.video")
                            row.update(
                                status="execution_error",
                                success=None,
                                error=_error(caught),
                            )
                persist()
            if caught is not None:
                raise caught
            if row["status"] == "cancelled":
                break
        if policy is not None:
            protocol["policy"] = policy.metadata()
            persist()
    except RunCancelled as exc:
        if policy is not None:
            with contextlib.suppress(WorkflowError, RuntimeError, OSError):
                protocol["policy"] = policy.metadata()
        run.update(status="cancelled")
        run.event(status="cancelled", stage=exc.stage)
        persist()
    except Exception as exc:
        error = at_stage(exc, stage)
        protocol["error"] = error.as_dict()
        persist()
        raise error from exc
    finally:
        try:
            if policy is not None:
                policy.close()
        finally:
            if task is not None:
                task.close()
    return run.manifest
