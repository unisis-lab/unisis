"""Launch an Agent dataset recorder repeatedly for multiple episodes.
Choose a camera position
uv run python examples/synthesis/scene_yaml/load_scene_yaml.py \
  --scene-yaml output/new_generate_scene/002_living_room/scene.yaml\
  --add-ground  \
  --print-camera

lerobot-dataset-viz \
        --repo-id record_data/agent_pick_up_bbq_sauce \
        --root output/agent_datasets/record_data/agent_pick_up_bbq_sauce \
        --mode local \
        --episode-index 0 \
        --num-workers 0

Example:
    uv run python examples/synthesis/agent/record_agent_dataset_batch.py \
        scene/agent/latest.py \
        --episodes 10 \
        --repo-id record_data/agent \
        --camera-pos 2.0 0.0 2.5 \
        --camera-lookat 0.0 0.0 0.8 \
        --camera-fov 40

Each episode is recorded in a fresh child process.  The first child creates the
dataset; later children pass ``--resume`` and append episodes to the same
LeRobot dataset.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
RECORDER_SCRIPT = Path(__file__).with_name("record_agent_dataset.py").resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch the Agent dataset recorder once per episode."
    )
    parser.add_argument(
        "script",
        type=Path,
        help="Agent-generated Python script defining a callable main().",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=1,
        help="Number of independent recorder launches and dataset episodes.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output") / "agent_datasets",
        help="Root directory for the local LeRobot dataset.",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default=None,
        help="Dataset repo id. Defaults to the recorder's derived repo id.",
    )
    parser.add_argument(
        "--repo-namespace",
        type=str,
        default="record_data",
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
        help="Front camera world position forwarded to every recorder launch.",
    )
    parser.add_argument(
        "--camera-lookat",
        type=float,
        nargs=3,
        default=None,
        metavar=("X", "Y", "Z"),
        help="Front camera world look-at point forwarded to every recorder launch.",
    )
    parser.add_argument(
        "--camera-fov",
        type=float,
        default=40.0,
        help="Front camera field of view forwarded to every recorder launch. Defaults to 40.",
    )
    parser.add_argument(
        "--cameras",
        type=str,
        default="front,wrist",
        help="Comma-separated cameras: front,wrist,top,none.",
    )
    parser.add_argument(
        "--vis",
        action="store_true",
        help="Enable the simulator viewer for every episode.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Genesis random seed passed to every recorder launch.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Append the first episode to an existing dataset.",
    )
    parser.add_argument(
        "--load-yaml-sensors",
        action="store_true",
        help="Load sensors declared by the scene YAML.",
    )
    parser.add_argument(
        "--add-ground",
        action="store_true",
        help="Add the default Genesis ground plane for every episode.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.episodes < 1:
        raise ValueError("--episodes must be at least 1.")
    if args.record_hz <= 0.0 or not float(args.record_hz).is_integer():
        raise ValueError("--record-hz must be a positive integer.")
    if args.camera_res[0] <= 0 or args.camera_res[1] <= 0:
        raise ValueError("--camera-res values must be positive.")
    if args.camera_fov is not None and not 0.0 < args.camera_fov < 180.0:
        raise ValueError("--camera-fov must be between 0 and 180 degrees.")


def build_recorder_command(
    args: argparse.Namespace,
    *,
    episode_index: int,
) -> list[str]:
    command = [
        sys.executable,
        str(RECORDER_SCRIPT),
        str(args.script),
        "--output-dir",
        str(args.output_dir),
        "--repo-namespace",
        args.repo_namespace,
        "--record-hz",
        str(args.record_hz),
        "--camera-res",
        str(args.camera_res[0]),
        str(args.camera_res[1]),
        "--cameras",
        args.cameras,
    ]
    if args.repo_id is not None:
        command.extend(["--repo-id", args.repo_id])
    if args.camera_pos is not None:
        command.extend(["--camera-pos", *(str(value) for value in args.camera_pos)])
    if args.camera_lookat is not None:
        command.extend(
            ["--camera-lookat", *(str(value) for value in args.camera_lookat)]
        )
    if args.camera_fov is not None:
        command.extend(["--camera-fov", str(args.camera_fov)])
    if args.vis:
        command.append("--vis")
    if args.seed is not None:
        command.extend(["--seed", str(args.seed)])
    if args.load_yaml_sensors:
        command.append("--load-yaml-sensors")
    if args.add_ground:
        command.append("--add-ground")
    if args.resume or episode_index > 0:
        command.append("--resume")
    return command


def main() -> None:
    args = parse_args()
    validate_args(args)

    for episode_index in range(args.episodes):
        print(
            f"[record_agent_dataset_batch] "
            f"starting episode {episode_index + 1}/{args.episodes}",
            flush=True,
        )
        subprocess.run(
            build_recorder_command(args, episode_index=episode_index),
            cwd=REPO_ROOT,
            check=True,
        )

    print(
        f"[record_agent_dataset_batch] completed {args.episodes} episode(s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
