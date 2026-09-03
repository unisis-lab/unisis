from __future__ import annotations

import argparse
import gc
import importlib
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from types import MethodType
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.synthesis.demo.franka_black_bowl_bottom_drawer_demo import (
    BOTTOM_DRAWER_LINK_NAME,
    BOWL_GRASP_KWARGS,
    BOWL_NAME,
    CABINET_NAME,
    DEFAULT_SCENE_YAML,
    apply_unity_port,
    resolve_scene_yaml_path,
)
from unisis.engine.config import Device
from unisis.synthesis.utils import (
    BaseEnvConfig,
    UnisisBaseEnv,
    close_gripper,
    move_relative_pose,
    open_gripper,
    put_into_region,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the black-bowl scene with one grasp per episode for memory probes."
        )
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=3,
        help="Number of one-grasp episodes to run.",
    )
    parser.add_argument(
        "--operation",
        choices=("grasp", "grasp-place"),
        default="grasp",
        help=(
            "Probe only grasp_object, or probe grasp plus put_into_region with "
            "an attached object."
        ),
    )
    parser.add_argument(
        "--port",
        type=int,
        default=6088,
        help="Unity sync TCP port. Ignored with --no-unity-sync.",
    )
    parser.add_argument(
        "--scene-yaml",
        default=DEFAULT_SCENE_YAML,
        help="Scene YAML under examples/lab/libero, or a full path.",
    )
    parser.add_argument(
        "--pre-steps",
        type=int,
        default=200,
        help="Simulation steps before each grasp.",
    )
    parser.add_argument(
        "--no-unity-sync",
        action="store_true",
        help="Disable Unity sync to isolate backend memory behavior.",
    )
    parser.add_argument(
        "--show-fps-console",
        action="store_true",
        help="Show Genesis FPS logs in the console.",
    )
    parser.add_argument(
        "--vis",
        action="store_true",
        help="Show Genesis viewer.",
    )
    parser.add_argument(
        "--bypass-plan-path",
        action="store_true",
        help="Replace plan_to_pose with IK interpolation to isolate planner memory.",
    )
    parser.add_argument(
        "--collision-mesh",
        action="store_true",
        help="Force grasp mesh extraction to prefer collision meshes over visual meshes.",
    )
    return parser.parse_args()


def current_rss_kb() -> int | None:
    status_path = Path("/proc/self/status")
    if status_path.exists():
        for line in status_path.read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])

    try:
        completed = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(os.getpid())],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None

    output = completed.stdout.strip()
    return int(output) if output else None


def log_memory(label: str) -> None:
    rss_kb = current_rss_kb()
    if rss_kb is None:
        print(f"[mem] {label}: rss=unknown", flush=True)
        return
    print(f"[mem] {label}: rss={rss_kb / 1024:.1f} MiB ({rss_kb} KiB)", flush=True)


def patch_grasp_to_collision_mesh() -> None:
    grasp_module = importlib.import_module(
        "unisis.synthesis.utils.api.primitives.grasp"
    )
    placement_module = importlib.import_module(
        "unisis.synthesis.utils.api.primitives.placement"
    )
    original_extract = grasp_module.extract_entity_trimesh

    def extract_collision_mesh(entity: Any, prefer_visual: bool = True) -> Any:
        return original_extract(entity, prefer_visual=False)

    grasp_module.extract_entity_trimesh = extract_collision_mesh
    placement_module.extract_entity_trimesh = extract_collision_mesh
    print(
        "[probe] patched grasp/placement extract_entity_trimesh(prefer_visual=False)",
        flush=True,
    )


def patch_plan_to_pose_with_ik(env: UnisisBaseEnv) -> None:
    robot_adapter = env.require_robot_adapter()

    def ik_only_plan_to_pose(
        self: Any,
        *,
        target_pos: Any,
        target_quat: Any,
        open_width: float,
        attached_entity: Any | None = None,
        num_waypoints: int = 120,
    ) -> list[np.ndarray]:
        return self._ik_interpolation_plan(
            target_pos=target_pos,
            target_quat=target_quat,
            num_waypoints=num_waypoints,
            init_qpos=self.get_current_qpos(),
        )

    robot_adapter.plan_to_pose = MethodType(ik_only_plan_to_pose, robot_adapter)
    print(
        "[probe] patched robot_adapter.plan_to_pose with IK interpolation", flush=True
    )


def run_one_grasp_episode(
    env: UnisisBaseEnv,
    *,
    episode_idx: int,
    total_episodes: int,
    pre_steps: int,
    operation: str,
) -> None:
    print(f"[probe] episode {episode_idx}/{total_episodes}: start", flush=True)
    log_memory(f"episode {episode_idx}:before_open_gripper")
    open_gripper(env)
    if pre_steps > 0:
        env.step(pre_steps)
    log_memory(f"episode {episode_idx}:before_grasp")

    grasp_module = importlib.import_module(
        "unisis.synthesis.utils.api.primitives.grasp"
    )
    grasp_module.grasp_object(env, BOWL_NAME, grasp_kwargs=deepcopy(BOWL_GRASP_KWARGS))

    log_memory(f"episode {episode_idx}:after_grasp")

    if operation == "grasp-place":
        close_gripper(env, bound_object=BOWL_NAME)
        log_memory(f"episode {episode_idx}:after_close_gripper")
        move_relative_pose(env, position=(0.0, 0.0, 0.03), planner="cartesian_push")
        log_memory(f"episode {episode_idx}:after_lift")
        put_into_region(
            env,
            grasped_object_name=BOWL_NAME,
            target_object_name=CABINET_NAME,
            target_link_name=BOTTOM_DRAWER_LINK_NAME,
        )
        log_memory(f"episode {episode_idx}:after_put_into_region")

    env.sim.reset_scene()
    log_memory(f"episode {episode_idx}:after_reset")
    gc.collect()
    log_memory(f"episode {episode_idx}:after_gc")


def main() -> None:
    args = parse_args()
    scene_yaml_path = resolve_scene_yaml_path(args.scene_yaml)

    if args.collision_mesh:
        patch_grasp_to_collision_mesh()

    env = UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU,
            genesis_precision="32",
            show_fps_console=args.show_fps_console,
            show_viewer=args.vis,
            enable_unity_sync=not args.no_unity_sync,
        )
    )
    if not args.no_unity_sync:
        apply_unity_port(env, args.port)

    try:
        print(f"[probe] scene={scene_yaml_path}", flush=True)
        if not args.no_unity_sync:
            print(f"[probe] unity_sync_port={args.port}", flush=True)
        log_memory("before_load_scene")
        env.load_scene_from_yaml(scene_yaml_path)
        log_memory("after_load_scene")

        if args.bypass_plan_path:
            patch_plan_to_pose_with_ik(env)

        for episode_idx in range(1, args.episodes + 1):
            run_one_grasp_episode(
                env,
                episode_idx=episode_idx,
                total_episodes=args.episodes,
                pre_steps=args.pre_steps,
                operation=args.operation,
            )
        log_memory("before_close")
    finally:
        env.close()
        gc.collect()
        log_memory("after_close_gc")


if __name__ == "__main__":
    main()
