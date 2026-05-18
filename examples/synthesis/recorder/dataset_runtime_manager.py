from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from unisis.synthesis.utils import BaseEnvConfig, UnisisBaseEnv

try:
    from examples.synthesis.recorder.replay_cube_dataset import (
        CubeReplayEnv,
        _episode_bounds,
        _load_lerobot_dataset,
    )
except ImportError:
    from replay_cube_dataset import (
        CubeReplayEnv,
        _episode_bounds,
        _load_lerobot_dataset,
    )


DEFAULT_REPLAY_HZ = 50.0


class DatasetRuntimeManager:
    """Small recording/replay facade for one scene service."""

    def __init__(
        self,
        *,
        output_dir: str | Path = "output",
        repo_namespace: str = "record_data",
        scene_yaml_dirs: Sequence[str | Path] | None = None,
        show_viewer: bool = True,
    ) -> None:
        self.output_dir = self._resolve_project_path(output_dir)
        self.repo_namespace = repo_namespace.strip("/")
        self.scene_yaml_dirs = [
            self._resolve_project_path(path)
            for path in (
                scene_yaml_dirs
                or [
                    "examples/synthesis/scene_yaml",
                    "output/lab",
                ]
            )
        ]
        self.backend = "genesis"
        self.show_viewer = bool(show_viewer)

        self.env: Any | None = None
        self.current_scene_id: str | None = None
        self.current_episode: int | None = None
        self._is_recording = False
        self._is_finalized = False

    @staticmethod
    def _project_root() -> Path:
        return Path(__file__).resolve().parents[3]

    @classmethod
    def _resolve_project_path(cls, path: str | Path) -> Path:
        resolved = Path(path).expanduser()
        if resolved.is_absolute():
            return resolved
        return cls._project_root() / resolved

    @staticmethod
    def _validate_scene_id(scene_id: str) -> str:
        value = str(scene_id).strip()
        if not value:
            raise ValueError("scene_id must not be empty.")
        if Path(value).name != value:
            raise ValueError("scene_id must be a file stem, not a path.")
        return value

    def _repo_id(self, scene_id: str) -> str:
        if not self.repo_namespace:
            return scene_id
        return f"{self.repo_namespace}/{scene_id}"

    def _dataset_root(self, scene_id: str) -> Path:
        if not self.repo_namespace:
            return self.output_dir / scene_id
        return self.output_dir / self.repo_namespace / scene_id

    def _find_scene_yaml(self, scene_id: str) -> Path:
        scene_id = self._validate_scene_id(scene_id)
        checked: list[str] = []
        for scene_dir in self.scene_yaml_dirs:
            for suffix in (".yaml", ".yml"):
                candidate = scene_dir / f"{scene_id}{suffix}"
                checked.append(str(candidate))
                if candidate.is_file():
                    return candidate
        raise FileNotFoundError(
            f"Could not find scene yaml for scene_id {scene_id!r}. "
            f"Checked: {checked}"
        )

    def _ensure_current_scene(self, scene_id: str) -> str:
        scene_id = self._validate_scene_id(scene_id)
        if self.current_scene_id is None:
            raise RuntimeError(
                "No active scene. Call start_recording() or replay() first."
            )
        if scene_id != self.current_scene_id:
            raise RuntimeError(
                f"Manager is bound to scene_id {self.current_scene_id!r}, "
                f"not {scene_id!r}."
            )
        return scene_id

    def _ensure_can_continue_recording(self) -> None:
        if self._is_finalized:
            raise RuntimeError("Dataset recording has already been finalized.")
        if self.env is None:
            raise RuntimeError("No active recording environment.")

    def _create_recording_env(self, scene_id: str) -> UnisisBaseEnv:
        return UnisisBaseEnv(
            BaseEnvConfig(
                backend=self.backend,
                show_viewer=self.show_viewer,
                auto_add_ground=True,
                recording_camera_res=(320, 240),
                dataset_output_dir=str(self.output_dir),
                dataset_repo_id=self._repo_id(scene_id),
            )
        )

    def _dataset_exists(self, scene_id: str) -> bool:
        return self._dataset_root(scene_id).exists()

    def _dataset_namespace_root(self) -> Path:
        if not self.repo_namespace:
            return self.output_dir
        return self.output_dir / self.repo_namespace

    def list_dataset(self) -> list[str]:
        root = self._dataset_namespace_root()
        if not root.is_dir():
            return []
        return sorted(path.name for path in root.iterdir() if path.is_dir())

    def _next_episode_index(self, scene_id: str) -> int:
        if not self._dataset_exists(scene_id):
            return 0
        dataset = _load_lerobot_dataset(
            self._repo_id(scene_id),
            self._dataset_root(scene_id),
        )
        return len(dataset.meta.episodes)

    def list_episode(self, scene_id: str) -> list[int]:
        scene_id = self._validate_scene_id(scene_id)
        if not self._dataset_exists(scene_id):
            return []
        dataset = _load_lerobot_dataset(
            self._repo_id(scene_id),
            self._dataset_root(scene_id),
        )
        episodes = getattr(getattr(dataset, "meta", None), "episodes", None)
        if episodes is None:
            return []
        if isinstance(episodes, dict):
            for key in ("episode_index", "dataset_from_index", "dataset_to_index"):
                values = episodes.get(key)
                if values is not None:
                    return list(range(len(values)))
            return []
        try:
            return list(range(len(episodes)))
        except TypeError:
            pass
        return []

    def start_recording(self, scene_id: str, *, episode: int | None = None) -> None:
        scene_id = self._validate_scene_id(scene_id)
        if self.env is not None:
            raise RuntimeError("Manager already has an active environment.")
        if self._is_finalized:
            raise RuntimeError("Dataset recording has already been finalized.")

        scene_yaml = self._find_scene_yaml(scene_id)
        resume = self._dataset_exists(scene_id)
        episode_index = (
            self._next_episode_index(scene_id) if episode is None else int(episode)
        )
        env = self._create_recording_env(scene_id)
        try:
            env.load_scene_from_yaml(scene_yaml, auto_build=False)
            env.start_dataset_recording(
                episode=episode_index,
                output_dir=str(self.output_dir),
                repo_id=self._repo_id(scene_id),
                backend_config={"resume": resume},
            )
        except Exception:
            env.close()
            raise

        self.env = env
        self.current_scene_id = scene_id
        self.current_episode = episode_index
        self._is_recording = True

    def next_episode(self, scene_id: str, *, episode: int | None = None) -> int:
        self._ensure_current_scene(scene_id)
        self._ensure_can_continue_recording()

        num_frames = 0
        if self._is_recording:
            num_frames = self.env.stop_dataset_recording_episode()
            self._is_recording = False

        self.env.sim.reset_scene()
        next_episode = (
            int(episode)
            if episode is not None
            else int(self.current_episode if self.current_episode is not None else -1)
            + 1
        )
        self.env.start_dataset_recording_episode(episode=next_episode)
        self.current_episode = next_episode
        self._is_recording = True
        return int(num_frames)

    def stop_recording(self, scene_id: str) -> str:
        self._ensure_current_scene(scene_id)
        self._ensure_can_continue_recording()

        if self._is_recording:
            self.env.stop_dataset_recording_episode()
            self._is_recording = False

        dataset_path = self.env.finalize_dataset_recording()
        self._is_finalized = True
        return str(dataset_path)

    def replay(self, scene_id: str, episode: int) -> int:
        scene_id = self._validate_scene_id(scene_id)
        if self._is_recording:
            raise RuntimeError("Cannot replay while recording is active.")
        if self.current_scene_id is not None and scene_id != self.current_scene_id:
            raise RuntimeError(
                f"Manager is bound to scene_id {self.current_scene_id!r}, "
                f"not {scene_id!r}."
            )

        if self.env is not None:
            self.env.close()
            self.env = None

        scene_yaml = self._find_scene_yaml(scene_id)
        repo_id = self._repo_id(scene_id)
        dataset = _load_lerobot_dataset(repo_id, self._dataset_root(scene_id))
        start_index, end_index = _episode_bounds(dataset, int(episode))
        action_start_index = start_index + 1
        if action_start_index >= end_index:
            raise RuntimeError(
                "No replayable actions remain after skipping the initial historical action."
            )

        env = CubeReplayEnv(
            scene_yaml_path=scene_yaml,
            backend=self.backend,
            show_viewer=self.show_viewer,
        )
        try:
            env.load()
            env.configure_action_frequency(
                replay_hz=DEFAULT_REPLAY_HZ,
                action_substeps=None,
            )
            env.align_to_first_recorded_frame()

            num_actions = 0
            for frame_index in range(action_start_index, end_index):
                frame = dict(dataset[frame_index])
                if "action" not in frame:
                    raise KeyError(
                        "Dataset frame does not contain an 'action' field. "
                        "Record with dataset_action_mode='libero_eef_delta' before replaying."
                    )
                env.step_action(frame["action"])
                num_actions += 1
        except Exception:
            env.close()
            raise

        self.env = env
        self.current_scene_id = scene_id
        self.current_episode = int(episode)
        return num_actions

    def close(self) -> None:
        if self.env is not None:
            self.env.close()
            self.env = None
        self._is_recording = False
