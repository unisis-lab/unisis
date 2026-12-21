"""Task-specific episode selection and provenance over the shared LeRobot writer."""

from pathlib import Path

from unisis.engine.data.recording.backends.lerobot_dataset import LeRobotDatasetBackend

from ..errors import WorkflowError, at_stage
from ..tasks.base import TaskContract


class NativeLeRobotSink:
    def __init__(
        self,
        root: Path,
        contract: TaskContract,
        repo_id: str = "local/unisis",
        success_only: bool = True,
    ):
        self.root = Path(root)
        self.contract = contract
        self.repo_id = repo_id
        self.success_only = success_only
        self.episodes: list[dict] = []
        self.frames = 0
        features = {
            "action": {
                "dtype": "float32",
                "shape": (len(contract.action_names),),
                "names": list(contract.action_names),
            },
            **{
                key: {
                    "dtype": "video",
                    "shape": shape,
                    "names": ["height", "width", "channels"],
                }
                for key, shape in contract.cameras.items()
            },
        }
        if contract.state_names:
            features["observation.state"] = {
                "dtype": "float32",
                "shape": (len(contract.state_names),),
                "names": list(contract.state_names),
            }
        try:
            self.writer = LeRobotDatasetBackend(
                output_dir=str(self.root.parent),
                root=str(self.root),
                repo_id=repo_id,
                fps=contract.control_hz,
                robot_type=contract.robot,
                features=features,
                use_videos=bool(contract.cameras),
                action_bounds=(contract.action_low, contract.action_high),
                language_required=contract.language_required,
            )
        except Exception as exc:
            raise at_stage(exc, "collection.dataset.create") from exc

    def add(self, observation, applied_action):
        """Record only declared robot observations and the action actually applied."""
        frame = {
            key: observation.get(key) for key in self.writer.features if key != "action"
        }
        frame.update(task=observation.get("task", ""), action=applied_action)
        try:
            self.writer.record_frame(frame)
        except ValueError as exc:
            raise WorkflowError(
                "invalid_dataset", str(exc), stage="collection.dataset.add"
            ) from exc
        except Exception as exc:
            raise at_stage(exc, "collection.dataset.add") from exc

    def finish_episode(self, row):
        status = row["status"]
        save = status == "success" or (
            not self.success_only and status in {"failure", "timeout"}
        )
        try:
            if not save:
                self.writer.discard_episode()
                return False
            source_index = row.get("index")
            if type(source_index) is not int or source_index < 0:
                raise WorkflowError(
                    "invalid_dataset", "Source trial index must be nonnegative"
                )
            frames = self.writer.finish_episode()
        except Exception as exc:
            raise at_stage(exc, "collection.dataset.save") from exc
        if not frames:
            return False
        self.episodes.append(
            {
                "episode_index": len(self.episodes),
                "source_trial_index": source_index,
                "frames": frames,
                "status": status,
            }
        )
        self.frames += frames
        return True

    def finalize(self):
        try:
            self.writer.finalize()
        except PermissionError as exc:
            raise WorkflowError(
                "storage_failed",
                str(exc),
                stage="collection.dataset.verify",
                details={
                    "root": str(self.root),
                    "path": exc.filename,
                    "reason": "permission_denied",
                },
                suggested_action=(
                    "Check permissions on the reported path. If it is a Hugging Face datasets "
                    "cache path, set HF_DATASETS_CACHE to a writable directory before starting "
                    "the process. Preserve the recorded dataset and existing caches."
                ),
            ) from exc
        except ValueError as exc:
            raise WorkflowError(
                "invalid_dataset", str(exc), stage="collection.dataset.verify"
            ) from exc
        except Exception as exc:
            raise at_stage(
                exc, "collection.dataset.finalize", details={"root": str(self.root)}
            ) from exc
