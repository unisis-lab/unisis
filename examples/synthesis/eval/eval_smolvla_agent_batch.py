"""Batch-launch SmolVLA Agent-task evaluation from shell-provided configuration.

``eval_smolvla_agent.sh`` supplies the scene, Agent-run, and checkpoint
configuration. For each scene number, the launcher requires one matching script at:

``<SCENES_ROOT>/<scene>_<SCENE_GROUP>/agent/<AGENT_RUN_PREFIX>*/latest.py``.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import shlex
import subprocess
import sys
from pathlib import Path

# Shared evaluation configuration ---------------------------------------------
CHECKPOINT_MODEL_SUBDIR = "pretrained_model"

SEED = 0
CAMERA_POS = (3.5, 0.0, 2.5)
CAMERA_LOOKAT = (0.0, 0.0, 0.5)
CAMERA_FOV = 40.0
CAMERA_RES = (256, 256)
OUTPUT_ROOT = Path("./output/eval")

EVAL_EPISODES = 50
MAX_STEPS = 300
NUM_STEPS_WAIT = 10
REPLAY_HZ = 10


REPO_ROOT = Path(__file__).resolve().parents[3]
EVALUATOR = Path(__file__).with_name("eval_smolvla_agent.py")
RENAME_MAP = (
    '{"observation.images.image":"observation.images.camera1",'
    '"observation.images.image2":"observation.images.camera2"}'
)


def scene_directory(*, scenes_root: Path, scene_group: str, scene_id: int) -> Path:
    return scenes_root / f"{scene_id:03d}_{scene_group}"


def discover_task_script(
    *,
    scenes_root: Path,
    scene_group: str,
    scene_id: int,
    agent_run_prefix: str,
) -> Path:
    scene_dir = scene_directory(
        scenes_root=scenes_root,
        scene_group=scene_group,
        scene_id=scene_id,
    )
    matches = sorted(scene_dir.glob(f"agent/{agent_run_prefix}*/latest.py"))
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise FileNotFoundError(
            f"No latest.py for scene {scene_dir} matching {agent_run_prefix}*."
        )
    formatted = "\n  ".join(str(path) for path in matches)
    raise RuntimeError(
        f"Multiple Agent scripts found for scene {scene_dir}; make "
        f"--agent-run-prefix more specific:\n  {formatted}"
    )


def checkpoint_path(*, checkpoint_root: Path, step: int) -> Path:
    return checkpoint_root / f"{step:06d}" / CHECKPOINT_MODEL_SUBDIR


def build_command(
    *, task_script: Path, policy_path: Path, output_dir: Path
) -> list[str]:
    return [
        sys.executable,
        str(EVALUATOR),
        f"--policy.path={policy_path}",
        "--policy.device=cuda",
        "--policy.empty-cameras=1",
        "--policy.chunk-size=20",
        "--policy.n-action-steps=10",
        f"--task-script={task_script}",
        f"--eval.n-episodes={EVAL_EPISODES}",
        f"--max-steps={MAX_STEPS}",
        f"--num-steps-wait={NUM_STEPS_WAIT}",
        f"--replay-hz={REPLAY_HZ}",
        f"--seed={SEED}",
        "--camera-pos",
        *(str(value) for value in CAMERA_POS),
        "--camera-lookat",
        *(str(value) for value in CAMERA_LOOKAT),
        f"--camera-fov={CAMERA_FOV}",
        "--camera-res",
        *(str(value) for value in CAMERA_RES),
        f"--rename-map={RENAME_MAP}",
        "--check-agent",
        f"--output-dir={output_dir}",
        "--record-cameras",
    ]


def run_evaluation(command: list[str]) -> None:
    subprocess.run(command, check=True, cwd=REPO_ROOT)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch-evaluate configured SmolVLA checkpoints on Agent tasks."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved scripts and commands without starting evaluation.",
    )
    parser.add_argument("--scenes-root", type=Path, required=True)
    parser.add_argument("--scene-group", required=True)
    parser.add_argument("--scene-ids", type=int, nargs="+", required=True)
    parser.add_argument("--agent-run-prefix", required=True)
    parser.add_argument("--policy-checkpoint-root", type=Path, required=True)
    parser.add_argument("--checkpoint-steps", type=int, nargs="+", required=True)
    parser.add_argument(
        "--env.max-parallel-tasks",
        "--max-parallel-tasks",
        dest="max_parallel_tasks",
        type=int,
        default=1,
        help="Maximum scene/checkpoint evaluation processes to run in parallel.",
    )
    args = parser.parse_args()
    if args.max_parallel_tasks < 1:
        raise ValueError("--env.max-parallel-tasks must be at least 1.")

    task_scripts = {
        scene_id: discover_task_script(
            scenes_root=args.scenes_root,
            scene_group=args.scene_group,
            scene_id=scene_id,
            agent_run_prefix=args.agent_run_prefix,
        )
        for scene_id in args.scene_ids
    }
    commands: list[list[str]] = []
    for step in args.checkpoint_steps:
        policy_path = checkpoint_path(
            checkpoint_root=args.policy_checkpoint_root,
            step=step,
        )
        if not args.dry_run and not policy_path.is_dir():
            raise FileNotFoundError(f"Checkpoint model not found: {policy_path}")

        for scene_id, task_script in task_scripts.items():
            scene_name = scene_directory(
                scenes_root=args.scenes_root,
                scene_group=args.scene_group,
                scene_id=scene_id,
            ).name
            output_dir = (
                OUTPUT_ROOT / args.agent_run_prefix / f"{step:06d}" / scene_name
            )
            command = build_command(
                task_script=task_script,
                policy_path=policy_path,
                output_dir=output_dir,
            )
            print(
                f"========== scene={scene_name}, seed={SEED}, "
                f"checkpoint={step:06d} =========="
            )
            print(shlex.join(command))
            commands.append(command)

    if args.dry_run:
        return
    if args.max_parallel_tasks == 1:
        for command in commands:
            run_evaluation(command)
        return

    # Match eval_smolvla_libero.py: use spawn so each worker starts with a clean
    # Genesis/Torch state. Every worker loads an independent policy on the GPU.
    mp_ctx = mp.get_context("spawn")
    with mp_ctx.Pool(processes=args.max_parallel_tasks) as pool:
        pool.map(run_evaluation, commands)


if __name__ == "__main__":
    main()
