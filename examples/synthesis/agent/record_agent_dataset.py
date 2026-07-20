"""Run an Agent-generated script and record it as a LeRobot dataset.

Example:
    uv run python examples/synthesis/agent/record_agent_dataset.py \
        output/agent_scripts/pick_up_the_bbq_sauce_and_place_it_in_the_basket.yaml_20260706_150322.py \
        --repo-id record_data/agent_pick_up_bbq_sauce \
        --output-dir output/agent_datasets \
        --camera-pos 2.0 0.0 2.5 \
        --camera-lookat 0.0 0.0 0.8 \
        --camera-fov 40

The generated script is executed through its ``main()`` entry point.  The
recorder replaces the script's ``UnisisBaseEnv`` with a small subclass that
starts dataset recording before the script builds the scene and finalizes the
dataset when the script closes the environment.
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import re
import shutil
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import unisis.synthesis.utils as synthesis_utils
from unisis.synthesis.utils import BaseEnvConfig, UnisisBaseEnv

DEFAULT_OUTPUT_DIR = Path("output") / "agent_datasets"
DEFAULT_REPO_NAMESPACE = "record_data"
DEFAULT_CAMERA_KEYS = "front,wrist"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Record an Agent-generated script as a LeRobot dataset."
    )
    parser.add_argument(
        "script",
        type=Path,
        help="Agent-generated Python script defining a callable main().",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Root directory for local LeRobot datasets.",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default=None,
        help="Dataset repo id. Defaults to <namespace>/agent__<script-name>.",
    )
    parser.add_argument(
        "--repo-namespace",
        type=str,
        default=DEFAULT_REPO_NAMESPACE,
        help="Namespace used when --repo-id is omitted.",
    )
    parser.add_argument(
        "--record-hz",
        type=float,
        default=10.0,
        help="Dataset frame sampling frequency and LeRobot FPS.",
    )
    parser.add_argument(
        "--camera-res",
        type=int,
        nargs=2,
        default=(256, 256),
        metavar=("WIDTH", "HEIGHT"),
        help="Dataset camera resolution.",
    )
    parser.add_argument(
        "--camera-pos",
        type=float,
        nargs=3,
        default=None,
        metavar=("X", "Y", "Z"),
        help="Front camera world position. Required when recording front.",
    )
    parser.add_argument(
        "--camera-lookat",
        type=float,
        nargs=3,
        default=None,
        metavar=("X", "Y", "Z"),
        help="Front camera world look-at point. Required when recording front.",
    )
    parser.add_argument(
        "--camera-fov",
        type=float,
        default=40.0,
        help="Front camera field of view in degrees. Defaults to 40.",
    )
    parser.add_argument(
        "--cameras",
        type=str,
        default=DEFAULT_CAMERA_KEYS,
        help="Comma-separated cameras: front,wrist,top,none.",
    )
    parser.add_argument(
        "--vis",
        action="store_true",
        help="Enable the simulator viewer while recording.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Genesis random seed passed to the generated script.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Append to an existing local LeRobot dataset.",
    )
    parser.add_argument(
        "--load-yaml-sensors",
        action="store_true",
        help="Load sensors declared by the scene YAML.",
    )
    parser.add_argument(
        "--add-ground",
        action="store_true",
        help="Add the default Genesis ground plane when loading the scene.",
    )
    return parser.parse_args()


def resolve_repo_path(path: str | Path) -> Path:
    resolved_path = Path(path).expanduser()
    if not resolved_path.is_absolute():
        resolved_path = REPO_ROOT / resolved_path
    return resolved_path.resolve()


def resolve_scene_path(scene_reference: str | Path, script_path: Path) -> Path:
    """Resolve a scene path relative to the generated Agent script."""
    resolved_path = Path(scene_reference).expanduser()
    if not resolved_path.is_absolute():
        resolved_path = script_path.parent / resolved_path
    return resolved_path.resolve()


def resolve_dataset_path(output_dir: str | Path, repo_id: str) -> Path:
    return (resolve_repo_path(output_dir) / repo_id).resolve()


def confirm_existing_dataset(dataset_path: Path) -> bool:
    prompt = (
        f"[record_agent_dataset] Dataset already exists: {dataset_path}\n"
        "Choose action: [r]esume / [d]elete / [a]bort: "
    )
    while True:
        try:
            answer = input(prompt).strip().lower()
        except EOFError as exc:
            raise RuntimeError(
                "Target dataset already exists, but no interactive input is "
                "available. Pass --resume to append to it, or delete it manually "
                "before recording."
            ) from exc
        if answer in {"r", "resume"}:
            return True
        if answer in {"d", "delete"}:
            shutil.rmtree(dataset_path)
            print(f"[record_agent_dataset] deleted dataset: {dataset_path}")
            return False
        if answer in {"a", "abort", "q", "quit"}:
            raise SystemExit("[record_agent_dataset] aborted by user.")
        print("Please enter 'r' to resume, 'd' to delete, or 'a' to abort.")


def _load_agent_script(path: Path) -> ModuleType:
    module_name = f"_agent_dataset_{abs(hash(path))}_{path.stem.replace('.', '_')}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load Agent script: {path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    if not callable(getattr(module, "main", None)):
        raise AttributeError(f"{path} does not define callable main().")
    if not hasattr(module, "SCENE_YAML"):
        raise AttributeError(f"{path} does not define SCENE_YAML.")
    return module


def _sanitize_repo_component(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("._-")
    if not value:
        raise ValueError("Could not derive a dataset name from the Agent script.")
    return value


def default_repo_id(script_path: Path, namespace: str) -> str:
    name = script_path.name
    if name.endswith(".py"):
        name = name[:-3]
    name = _sanitize_repo_component(name)
    clean_namespace = namespace.strip("/")
    dataset_name = f"agent__{name}"
    return f"{clean_namespace}/{dataset_name}" if clean_namespace else dataset_name


def load_scene_document(scene_yaml_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    with scene_yaml_path.open("r", encoding="utf-8") as stream:
        document = yaml.safe_load(stream) or {}
    if not isinstance(document, dict):
        raise ValueError(f"Scene YAML root must be a mapping: {scene_yaml_path}")
    scene = document.get("scene", document)
    if not isinstance(scene, dict):
        raise ValueError(
            f"Scene YAML 'scene' block must be a mapping: {scene_yaml_path}"
        )
    return document, scene


def resolve_task_text(
    *,
    module: ModuleType,
    document: dict[str, Any],
    scene: dict[str, Any],
    script_path: Path,
) -> str:
    module_task = str(getattr(module, "TASK_TEXT", "")).strip()
    if module_task:
        return module_task

    task = document.get("task", scene.get("task", {}))
    task = task if isinstance(task, dict) else {}
    metadata = scene.get("metadata", document.get("metadata", {}))
    metadata = metadata if isinstance(metadata, dict) else {}
    for candidate in (
        task.get("description"),
        task.get("name"),
        metadata.get("language"),
    ):
        text = str(candidate or "").strip()
        if text:
            return text
    return script_path.stem


def build_dataset_camera_configs(
    *,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    requested = [key.strip().lower() for key in args.cameras.split(",") if key.strip()]
    if requested == ["none"]:
        return []
    if not requested:
        raise ValueError("At least one dataset camera must be requested.")
    supported = {"front", "wrist", "top"}
    unknown = sorted(set(requested) - supported)
    if unknown:
        raise ValueError(f"Unsupported camera key(s): {', '.join(unknown)}")

    configs: list[dict[str, Any]] = []

    if "front" in requested:
        if args.camera_pos is None or args.camera_lookat is None:
            raise ValueError(
                "Recording the front camera requires both --camera-pos X Y Z "
                "and --camera-lookat X Y Z."
            )
        position = tuple(float(value) for value in args.camera_pos)
        lookat = tuple(float(value) for value in args.camera_lookat)
        config: dict[str, Any] = {
            "key": "front",
            "kind": "scene",
            "pos": position,
            "lookat": lookat,
            "res": tuple(args.camera_res),
            "fov": float(args.camera_fov),
            "output": ("rgb",),
            "shadow": False,
        }
        configs.append(config)

    if "wrist" in requested:
        configs.append(
            {
                "key": "wrist",
                "kind": "entity",
                "link": "auto",
                "res": tuple(args.camera_res),
                "up": (1.0, 0.0, 0.0),
                "shadow": False,
            }
        )
    if "top" in requested:
        configs.append(
            {
                "key": "top",
                "kind": "scene",
                "res": tuple(args.camera_res),
                "up": (1.0, 0.0, 0.0),
                "shadow": False,
            }
        )
    return configs


class AgentDatasetEnv(UnisisBaseEnv):
    """Inject dataset recording into an Agent-generated environment."""

    recording_args: argparse.Namespace
    recording_task: str
    recording_camera_configs: list[dict[str, Any]]
    recording_output_dir: Path
    recording_repo_id: str
    last_instance: "AgentDatasetEnv | None" = None

    def __init__(self, config: BaseEnvConfig | None = None) -> None:
        args = self.recording_args
        config = config or BaseEnvConfig()
        config.dataset_output_dir = str(self.recording_output_dir)
        config.dataset_repo_id = self.recording_repo_id
        config.dataset_task = self.recording_task
        config.dataset_fps = int(args.record_hz)
        config.dataset_record_hz = float(args.record_hz)
        config.dataset_action_mode = "libero_eef_delta"
        config.auto_add_ground = bool(args.add_ground)
        super().__init__(config)
        AgentDatasetEnv.last_instance = self
        self._agent_dataset_closed = False
        self._agent_dataset_frame_count: int | None = None

    def load_scene_from_yaml(self, yaml_path: str | Path, **kwargs: Any) -> Any:
        # The generated script normally requests auto_build=True.  Dataset
        # cameras must be attached before build_scene(), so defer the build to
        # start_dataset_recording().
        kwargs["auto_build"] = False
        kwargs["create_recording_camera"] = False
        kwargs["load_sensors"] = bool(self.recording_args.load_yaml_sensors)
        result = super().load_scene_from_yaml(yaml_path, **kwargs)
        self.start_dataset_recording(
            episode=0,
            output_dir=self.recording_output_dir,
            repo_id=self.recording_repo_id,
            task=self.recording_task,
            fps=int(self.recording_args.record_hz),
            record_hz=float(self.recording_args.record_hz),
            action_mode="libero_eef_delta",
            camera_configs=self.recording_camera_configs,
            backend_config={
                "resume": bool(self.recording_args.resume),
                "use_videos": True,
            },
            observation_state_provider=self.get_libero_proprio_observation_state,
        )
        return result

    def close(self) -> None:
        if self._agent_dataset_closed:
            return
        try:
            if self._is_dataset_recording:
                self._agent_dataset_frame_count = self.stop_dataset_recording_episode()
            if (
                self._dataset_recorder_registered
                and not self._dataset_recorder_finalized
            ):
                dataset_path = self.finalize_dataset_recording()
                print(
                    "[record_agent_dataset] "
                    f"frames={self._agent_dataset_frame_count or 0} "
                    f"dataset_path={dataset_path}"
                )
        finally:
            self._agent_dataset_closed = True
            super().close()


def _validate_args(args: argparse.Namespace) -> None:
    if args.record_hz <= 0.0:
        raise ValueError("--record-hz must be positive.")
    if not float(args.record_hz).is_integer():
        raise ValueError(
            "--record-hz must be an integer value because it is also used as "
            "the LeRobot dataset FPS."
        )
    if args.camera_res[0] <= 0 or args.camera_res[1] <= 0:
        raise ValueError("--camera-res values must be positive.")
    if args.camera_fov is not None and not 0.0 < args.camera_fov < 180.0:
        raise ValueError("--camera-fov must be between 0 and 180 degrees.")


def main() -> None:
    args = parse_args()
    _validate_args(args)

    script_path = resolve_repo_path(args.script)
    if not script_path.is_file():
        raise FileNotFoundError(f"Agent script not found: {script_path}")

    module = _load_agent_script(script_path)
    scene_yaml_path = resolve_scene_path(
        getattr(module, "SCENE_YAML"),
        script_path,
    )
    document, scene = load_scene_document(scene_yaml_path)
    task_text = resolve_task_text(
        module=module,
        document=document,
        scene=scene,
        script_path=script_path,
    )
    repo_id = args.repo_id or default_repo_id(script_path, args.repo_namespace)
    output_dir = resolve_repo_path(args.output_dir)
    dataset_path = resolve_dataset_path(output_dir, repo_id)
    resume = bool(args.resume)
    if dataset_path.exists() and not resume:
        resume = confirm_existing_dataset(dataset_path)
    args.resume = resume

    camera_configs = build_dataset_camera_configs(args=args)
    AgentDatasetEnv.recording_args = args
    AgentDatasetEnv.recording_task = task_text
    AgentDatasetEnv.recording_camera_configs = camera_configs
    AgentDatasetEnv.recording_output_dir = output_dir
    AgentDatasetEnv.recording_repo_id = repo_id

    original_env_class = synthesis_utils.UnisisBaseEnv
    synthesis_utils.UnisisBaseEnv = AgentDatasetEnv
    # The generated scripts import the class directly, so also replace the
    # already-imported module global.  The package-level replacement covers
    # scripts that import UnisisBaseEnv lazily inside main().
    module.UnisisBaseEnv = AgentDatasetEnv
    # Use the same resolved path for the generated script's second scene load.
    # This prevents its own relative-path handling from resolving differently.
    module.SCENE_YAML = str(scene_yaml_path)
    try:
        print(f"[record_agent_dataset] script={script_path}")
        print(f"[record_agent_dataset] scene={scene_yaml_path}")
        print(f"[record_agent_dataset] repo_id={repo_id}")
        print(f"[record_agent_dataset] cameras={args.cameras}")
        front_camera = next(
            (config for config in camera_configs if config.get("key") == "front"),
            None,
        )
        if front_camera is not None:
            print(
                "[record_agent_dataset] front_camera="
                f"pos={front_camera['pos']} lookat={front_camera['lookat']} "
                f"fov={front_camera['fov']}"
            )

        script_main = module.main
        parameters = inspect.signature(script_main).parameters
        main_kwargs: dict[str, Any] = {}
        if "show_viewer" in parameters:
            main_kwargs["show_viewer"] = args.vis
        if "seed" in parameters:
            main_kwargs["seed"] = args.seed
        script_main(**main_kwargs)
    finally:
        instance = AgentDatasetEnv.last_instance
        if instance is not None:
            instance.close()
        synthesis_utils.UnisisBaseEnv = original_env_class


if __name__ == "__main__":
    main()
