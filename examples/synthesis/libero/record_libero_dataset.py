"""
Record LIBERO task scripts as LeRobot datasets.

Usage:
    uv run python examples/synthesis/libero/record_libero_dataset.py \
        examples/synthesis/libero/libero_object/pick_up_the_ketchup_and_place_it_in_the_basket.yaml.py \
        --episodes 1 \
        --output-dir output/libero_datasets

Record N episodes for one task:
    uv run python examples/synthesis/libero/record_libero_dataset.py <task_yaml.py> \
        --episodes <N>

Append one task into a shared LIBERO dataset:
    uv run python examples/synthesis/libero/record_libero_dataset.py <task_yaml.py> \
        --episodes <N> \
        --output-dir <dataset_root> \
        --repo-id record_data/libero \
        --resume

If the target dataset directory already exists and --resume is not passed, the
script asks whether to resume the existing dataset or delete it before recording.

Note:
    observation.state follows the official LeRobot LIBERO convention by default:
    8D robot proprioception = ee position (3), ee orientation axis-angle (3),
    and gripper qpos (2).
    The default image observations are video-backed 256x256 front/wrist cameras.
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import shutil
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.synthesis.libero.libero_common import load_libero_scene_spec
from unisis.engine.config import Device
from unisis.synthesis.utils import BaseEnvConfig, UnisisBaseEnv

DEFAULT_OUTPUT_DIR = Path("output") / "libero_datasets"
DEFAULT_REPO_NAMESPACE = "record_data"
DEFAULT_CAMERA_KEYS = "front,wrist"
BACKEND = "genesis"
_LIBERO_TABLE_AGENTVIEW_QUAT = (
    0.6380177736282349,
    0.3048497438430786,
    0.30484986305236816,
    0.6380177736282349,
)
_LIBERO_LOW_AGENTVIEW_QUAT = (
    0.6182166934013367,
    0.3432307541370392,
    0.3432314395904541,
    0.6182177066802979,
)
_LIBERO_AGENTVIEW_CAMERA_BY_FIXTURE = {
    "floor": (
        (0.8965773716836134, 5.216182733499864e-07, 0.65),
        _LIBERO_LOW_AGENTVIEW_QUAT,
    ),
    "living_room_table": (
        (0.6065773716836134, 0.0, 0.96),
        _LIBERO_LOW_AGENTVIEW_QUAT,
    ),
    "main_table": (
        (0.6586131746834771, 0.0, 1.6103500240372423),
        _LIBERO_TABLE_AGENTVIEW_QUAT,
    ),
    "kitchen_table": (
        (0.6586131746834771, 0.0, 1.6103500240372423),
        _LIBERO_TABLE_AGENTVIEW_QUAT,
    ),
    "study_table": (
        (0.4586131746834771, 0.0, 1.6103500240372423),
        _LIBERO_TABLE_AGENTVIEW_QUAT,
    ),
    "coffee_table": ((1.5, 0.0, 0.9), (0.56, 0.43, 0.43, 0.56)),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Record a LIBERO task script into a local LeRobot dataset."
    )
    parser.add_argument(
        "task_script",
        type=Path,
        help="Path to a LIBERO task script defining SCENE_YAML and run_task(env).",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=1,
        help="Number of episodes to record.",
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
        help="Dataset repo id. Defaults to <repo-namespace>/<suite>__<task>.",
    )
    parser.add_argument(
        "--repo-namespace",
        type=str,
        default=DEFAULT_REPO_NAMESPACE,
        help="Namespace used when --repo-id is omitted.",
    )
    parser.add_argument(
        "--settle-steps",
        type=int,
        default=None,
        help="Steps before running each task. Defaults to task PRE_TASK_SETTLE_STEPS, then scene metadata, then 200.",
    )
    parser.add_argument(
        "--post-task-steps",
        type=int,
        default=10,
        help="Steps after run_task(env) before stopping each episode.",
    )
    parser.add_argument(
        "--record-hz",
        type=float,
        default=10.0,
        help="Dataset frame sampling frequency. Also written as LeRobot dataset FPS.",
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
        "--cameras",
        type=str,
        default=DEFAULT_CAMERA_KEYS,
        help="Comma-separated cameras to record. Supported: front,wrist,top,none.",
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
        help="Genesis random seed.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an existing local LeRobot dataset instead of creating a new one.",
    )
    parser.add_argument(
        "--load-yaml-sensors",
        action="store_true",
        help="Also load sensors declared by the LIBERO scene YAML.",
    )
    return parser.parse_args()


def resolve_repo_path(path: str | Path) -> Path:
    resolved_path = Path(path).expanduser()
    if not resolved_path.is_absolute():
        resolved_path = REPO_ROOT / resolved_path
    return resolved_path.resolve()


def resolve_dataset_path(output_dir: str | Path, repo_id: str) -> Path:
    return (resolve_repo_path(output_dir) / repo_id).resolve()


def load_task_module(task_script: Path) -> ModuleType:
    module_name = f"_libero_dataset_record_{abs(hash(task_script))}_{task_script.stem.replace('.', '_')}"
    spec = importlib.util.spec_from_file_location(module_name, task_script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load task script: {task_script}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    if not hasattr(module, "SCENE_YAML"):
        raise AttributeError(f"{task_script} does not define SCENE_YAML.")
    if not callable(getattr(module, "run_task", None)):
        raise AttributeError(f"{task_script} does not define callable run_task(env).")
    return module


def task_dataset_name(task_script: Path) -> str:
    try:
        relative = task_script.relative_to(
            REPO_ROOT / "examples" / "synthesis" / "libero"
        )
    except ValueError:
        relative = task_script
    suite = relative.parent.name if relative.parent.name else "libero"
    name = task_script.name
    if name.endswith(".yaml.py"):
        name = name[: -len(".yaml.py")]
    elif name.endswith(".py"):
        name = name[:-3]
    return _sanitize_repo_component(f"{suite}__{name}")


def default_repo_id(task_script: Path, repo_namespace: str) -> str:
    dataset_name = task_dataset_name(task_script)
    namespace = repo_namespace.strip("/")
    return f"{namespace}/{dataset_name}" if namespace else dataset_name


def _sanitize_repo_component(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("._-")
    if not value:
        raise ValueError("Could not derive a dataset name from the task script.")
    return value


def _camera_from_mujoco_pose(
    *,
    pos: tuple[float, float, float],
    quat: tuple[float, float, float, float],
) -> dict[str, Any]:
    w, x, y, z = quat
    rot = (
        (
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - z * w),
            2.0 * (x * z + y * w),
        ),
        (
            2.0 * (x * y + z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - x * w),
        ),
        (
            2.0 * (x * z - y * w),
            2.0 * (y * z + x * w),
            1.0 - 2.0 * (x * x + y * y),
        ),
    )
    forward = (-rot[0][2], -rot[1][2], -rot[2][2])
    lookat = tuple(pos[idx] + forward[idx] for idx in range(3))
    up = (rot[0][1], rot[1][1], rot[2][1])
    return {"pos": pos, "lookat": lookat, "up": up, "fov": 45.0}


def libero_agentview_camera_for_fixtures(
    fixture_ids: tuple[str, ...],
) -> dict[str, Any]:
    for fixture_id in fixture_ids:
        if fixture_id in _LIBERO_AGENTVIEW_CAMERA_BY_FIXTURE:
            pos, quat = _LIBERO_AGENTVIEW_CAMERA_BY_FIXTURE[fixture_id]
            return _camera_from_mujoco_pose(pos=pos, quat=quat)

    pos, quat = _LIBERO_AGENTVIEW_CAMERA_BY_FIXTURE["main_table"]
    return _camera_from_mujoco_pose(pos=pos, quat=quat)


def dataset_camera_configs(
    *,
    scene_camera: dict[str, Any],
    fixture_ids: tuple[str, ...],
    camera_keys: str,
    camera_res: tuple[int, int],
) -> list[dict[str, Any]]:
    configs: list[dict[str, Any]] = []
    requested = [key.strip().lower() for key in camera_keys.split(",") if key.strip()]
    if requested == ["none"]:
        return []
    supported = {"front", "wrist", "top"}
    unknown = sorted(set(requested) - supported)
    if unknown:
        raise ValueError(f"Unsupported camera key(s): {', '.join(unknown)}")

    libero_camera = libero_agentview_camera_for_fixtures(fixture_ids)
    if "front" in requested:
        configs.append(
            {
                "key": "front",
                "kind": "scene",
                "pos": libero_camera["pos"],
                "lookat": libero_camera["lookat"],
                "up": libero_camera["up"],
                "res": camera_res,
                "fov": libero_camera["fov"],
                "output": ("rgb",),
                "shadow": False,
            }
        )
    if "wrist" in requested:
        configs.append(
            {
                "key": "wrist",
                "kind": "entity",
                "link": "auto",
                "res": camera_res,
                "up": (1.0, 0.0, 0.0),
                "shadow": False,
            }
        )
    if "top" in requested:
        configs.append(
            {
                "key": "top",
                "kind": "scene",
                "res": camera_res,
                "up": (1.0, 0.0, 0.0),
                "shadow": False,
            }
        )
    if not configs:
        raise ValueError("At least one dataset camera must be requested.")
    return configs


def build_env(
    *,
    args: argparse.Namespace,
    scene_camera: dict[str, Any],
    fixture_ids: tuple[str, ...],
    repo_id: str,
    task: str,
) -> UnisisBaseEnv:
    libero_camera = libero_agentview_camera_for_fixtures(fixture_ids)
    return UnisisBaseEnv(
        BaseEnvConfig(
            backend=BACKEND,
            device=Device.CPU,
            genesis_precision="32",
            genesis_init_kwargs={"seed": args.seed} if args.seed is not None else {},
            genesis_vis_options_kwargs={"shadow": False},
            show_viewer=args.vis,
            enable_unity_sync=False,
            auto_add_ground=False,
            recording_camera_pos=libero_camera["pos"],
            recording_camera_lookat=libero_camera["lookat"],
            recording_camera_fov=libero_camera["fov"],
            recording_camera_res=tuple(args.camera_res),
            dataset_output_dir=str(resolve_repo_path(args.output_dir)),
            dataset_repo_id=repo_id,
            dataset_task=task,
            dataset_fps=int(args.record_hz),
            dataset_record_hz=args.record_hz,
            dataset_action_mode="libero_eef_delta",
            dataset_camera_configs=dataset_camera_configs(
                scene_camera=scene_camera,
                fixture_ids=fixture_ids,
                camera_keys=args.cameras,
                camera_res=tuple(args.camera_res),
            ),
        )
    )


def validate_args(args: argparse.Namespace) -> None:
    if args.episodes < 1:
        raise ValueError("--episodes must be at least 1.")
    if args.post_task_steps < 0:
        raise ValueError("--post-task-steps must be non-negative.")
    if args.settle_steps is not None and args.settle_steps < 0:
        raise ValueError("--settle-steps must be non-negative.")
    if args.record_hz <= 0.0:
        raise ValueError("--record-hz must be positive.")
    if not float(args.record_hz).is_integer():
        raise ValueError(
            "--record-hz must be an integer value because it is also used as dataset FPS."
        )
    if args.camera_res[0] <= 0 or args.camera_res[1] <= 0:
        raise ValueError("--camera-res values must be positive.")


def confirm_existing_dataset(dataset_path: Path) -> bool:
    prompt = (
        f"[record_libero_dataset] Dataset already exists: {dataset_path}\n"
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
            print(f"[record_libero_dataset] deleted existing dataset: {dataset_path}")
            return False
        if answer in {"a", "abort", "q", "quit"}:
            raise SystemExit("[record_libero_dataset] aborted by user.")
        print("Please enter 'r' to resume, 'd' to delete, or 'a' to abort.")


def main() -> None:
    args = parse_args()
    validate_args(args)

    task_script = resolve_repo_path(args.task_script)
    task_module = load_task_module(task_script)
    scene_yaml_path = resolve_repo_path(getattr(task_module, "SCENE_YAML"))
    scene_spec = load_libero_scene_spec(scene_yaml_path)
    task_text = scene_spec.language or str(getattr(task_module, "TASK", ""))
    repo_id = args.repo_id or default_repo_id(task_script, args.repo_namespace)
    dataset_path = resolve_dataset_path(args.output_dir, repo_id)
    resume = args.resume
    if dataset_path.exists() and not resume:
        resume = confirm_existing_dataset(dataset_path)
    settle_steps = (
        args.settle_steps
        if args.settle_steps is not None
        else int(
            getattr(
                task_module, "PRE_TASK_SETTLE_STEPS", scene_spec.pre_task_settle_steps
            )
        )
    )

    env = build_env(
        args=args,
        scene_camera=scene_spec.camera,
        fixture_ids=scene_spec.fixture_ids,
        repo_id=repo_id,
        task=task_text,
    )
    try:
        env.load_scene_from_yaml(
            scene_yaml_path,
            auto_build=False,
            load_sensors=args.load_yaml_sensors,
            create_recording_camera=False,
        )
        frame_counts: list[int] = []
        for episode_index in range(args.episodes):
            if episode_index == 0:
                env.start_dataset_recording(
                    episode=episode_index,
                    output_dir=str(resolve_repo_path(args.output_dir)),
                    repo_id=repo_id,
                    task=task_text,
                    backend_config={"resume": resume, "use_videos": True},
                    observation_state_provider=env.get_libero_proprio_observation_state,
                )
            else:
                env.sim.reset_scene()
                env.start_dataset_recording_episode(
                    episode=episode_index,
                    task=task_text,
                )

            env.step(settle_steps)
            task_module.run_task(env)
            env.step(args.post_task_steps)
            num_frames = env.stop_dataset_recording_episode()
            frame_counts.append(num_frames)
            print(
                "[record_libero_dataset] "
                f"{task_script.relative_to(REPO_ROOT)} episode {episode_index}: "
                f"{num_frames} frames"
            )

        recorded_dataset_path = env.finalize_dataset_recording()
        print(f"[record_libero_dataset] repo_id={repo_id}")
        print(f"[record_libero_dataset] dataset_path={recorded_dataset_path}")
        print(f"[record_libero_dataset] total_frames={sum(frame_counts)}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
