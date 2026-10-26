"""Native task recording, with dimensions and timing supplied by its contract."""

from pathlib import Path

import numpy as np

from ..errors import WorkflowError, at_stage, require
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
        self._pending = 0
        self._closed = False
        self._verified = False
        self.features = {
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
            self.features["observation.state"] = {
                "dtype": "float32",
                "shape": (len(contract.state_names),),
                "names": list(contract.state_names),
            }
        self._module = require("lerobot.datasets.lerobot_dataset", "dataset")
        try:
            self.dataset = self._module.LeRobotDataset.create(
                repo_id=repo_id,
                fps=contract.control_hz,
                root=self.root,
                robot_type=contract.robot,
                features=self.features,
                use_videos=bool(contract.cameras),
                video_backend="pyav",
            )
        except Exception as exc:
            raise at_stage(exc, "collection.dataset.create") from exc

    def _check_open(self):
        if self._closed:
            raise WorkflowError(
                "invalid_state", "Dataset sink has already been finalized"
            )

    @staticmethod
    def _vector(value, size, key):
        try:
            array = np.asarray(value, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise WorkflowError(
                "invalid_dataset", f"{key} must be a numeric vector"
            ) from exc
        if array.shape != (size,) or not np.isfinite(array).all():
            raise WorkflowError(
                "invalid_dataset",
                f"{key} must be a finite vector with shape {(size,)}",
                details={"feature": key, "actual_shape": list(array.shape)},
            )
        return array.copy()

    def add(self, observation, applied_action):
        """Record robot-visible pre-action observation and the action actually applied."""
        self._check_open()
        task = observation.get("task", "")
        if not isinstance(task, str) or (
            self.contract.language_required and not task.strip()
        ):
            raise WorkflowError(
                "invalid_dataset", "Observation must contain its task instruction"
            )
        frame = {
            "task": task,
            "action": self._vector(
                applied_action, len(self.contract.action_names), "action"
            ),
        }
        if self.contract.state_names:
            frame["observation.state"] = self._vector(
                observation.get("observation.state"),
                len(self.contract.state_names),
                "observation.state",
            )
        if np.any(frame["action"] < np.asarray(self.contract.action_low)) or np.any(
            frame["action"] > np.asarray(self.contract.action_high)
        ):
            raise WorkflowError(
                "invalid_dataset", "Applied action exceeds declared task bounds"
            )
        for key, shape in self.contract.cameras.items():
            image = np.asarray(observation.get(key))
            if image.shape != shape or image.dtype != np.uint8:
                raise WorkflowError(
                    "invalid_dataset",
                    f"{key} must be uint8 RGB with shape {shape}",
                    details={"feature": key, "actual_shape": list(image.shape)},
                )
            frame[key] = image.copy()
        try:
            self.dataset.add_frame(frame)
        except Exception as exc:
            raise at_stage(exc, "collection.dataset.add") from exc
        self._pending += 1

    def finish_episode(self, row):
        self._check_open()
        status = row["status"]
        save = status == "success" or (
            not self.success_only and status in {"failure", "timeout"}
        )
        if save and self._pending:
            source_index = row.get("index")
            if type(source_index) is not int or source_index < 0:
                raise WorkflowError(
                    "invalid_dataset", "Source trial index must be nonnegative"
                )
            try:
                self.dataset.save_episode(parallel_encoding=False)
            except Exception as exc:
                raise at_stage(exc, "collection.dataset.save") from exc
            self.episodes.append(
                {
                    "episode_index": len(self.episodes),
                    "source_trial_index": source_index,
                    "frames": self._pending,
                    "status": status,
                }
            )
            self.frames += self._pending
            self._pending = 0
            return True
        self.dataset.clear_episode_buffer()
        self._pending = 0
        return False

    def finalize(self):
        """Discard partial data, close native writers, and validate persisted boundaries."""
        if not self._closed:
            try:
                try:
                    self.dataset.clear_episode_buffer()
                except Exception:
                    # Resource release must not replace the original cleanup failure.
                    try:
                        self.dataset.finalize()
                    except Exception:
                        pass
                    raise
                self.dataset.finalize()
            except Exception as exc:
                raise at_stage(exc, "collection.dataset.finalize") from exc
            finally:
                self._pending = 0
                self._closed = True
        if self._verified or not self.episodes:
            return
        try:
            loaded = self._module.LeRobotDataset(
                self.repo_id, root=self.root, video_backend="pyav"
            )
            if len(loaded) != self.frames or loaded.num_episodes != len(self.episodes):
                raise ValueError(
                    "Saved frame/episode counts differ from collection records"
                )
            if loaded.fps != self.contract.control_hz:
                raise ValueError(
                    "Saved control frequency differs from the task contract"
                )
            for key, feature in self.features.items():
                actual = loaded.features[key]
                if (
                    tuple(actual["shape"]) != tuple(feature["shape"])
                    or actual["dtype"] != feature["dtype"]
                    or actual["names"] != feature["names"]
                ):
                    raise ValueError(f"Saved feature contract differs: {key}")
            offset = 0
            for episode in self.episodes:
                for index in {offset, offset + episode["frames"] - 1}:
                    frame = loaded[index]
                    if int(frame["episode_index"]) != episode["episode_index"]:
                        raise ValueError(
                            "Saved episode boundaries differ from collection records"
                        )
                    if self.contract.state_names:
                        self._vector(
                            np.atleast_1d(frame["observation.state"]),
                            len(self.contract.state_names),
                            "observation.state",
                        )
                    # LeRobot's reader squeezes numeric features of length one.
                    self._vector(
                        np.atleast_1d(frame["action"]),
                        len(self.contract.action_names),
                        "action",
                    )
                    for key, (height, width, channels) in self.contract.cameras.items():
                        image = np.asarray(frame[key])
                        if (
                            image.shape != (channels, height, width)
                            or not np.isfinite(image).all()
                        ):
                            raise ValueError(
                                f"Decoded camera frame does not match contract: {key}"
                            )
                offset += episode["frames"]
            self._verified = True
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
        except (OSError, ImportError, WorkflowError) as exc:
            raise at_stage(
                exc, "collection.dataset.verify", details={"root": str(self.root)}
            ) from exc
        except Exception as exc:
            raise WorkflowError(
                "invalid_dataset",
                str(exc),
                stage="collection.dataset.verify",
                details={"root": str(self.root)},
            ) from exc
