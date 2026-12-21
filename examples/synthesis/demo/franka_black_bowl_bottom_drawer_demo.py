from __future__ import annotations

import argparse
import ctypes
import gc
import sys
from pathlib import Path

from unisis.engine.config import Device, ServiceConfig, load_default
from unisis.synthesis import (
    BaseEnvConfig,
    UnisisBaseEnv,
    approach_articulation,
    close_gripper,
    execute_articulation,
    grasp_object,
    move_relative_pose,
    open_gripper,
    put_into_region,
)

CABINET_NAME = "white_cabinet_1"
BOTTOM_DRAWER_LINK_NAME = "cabinet_bottom"
BOWL_NAME = "akita_black_bowl_1"

DEFAULT_SCENE_YAML = "franka_black_bowl_bottom_drawer.yaml"
PRE_TASK_STEPS = 200
SETTLE_STEPS = 1000

# The cabinet yaw maps its local +Y slide axis to world -X.
DRAWER_CLOSE_PUSH_DIRECTION = (-1.0, 0.0, 0.0)
DRAWER_FINGERTIP_APPROACH_DIRECTION = (-1.0, 0.0, -1.0)
DRAWER_CLOSE_CLOSING_AXIS = (0.0, -1.0, 0.0)

BOWL_GRASP_KWARGS = {
    "grasp_context": {
        "pregrasp_offset": 0.18,
        "width_clearance": 0.005,
        "max_gripper_width": 0.078,
    },
    "grasp_engine": {
        "local_aabb": {
            "init": {},
            "context": {
                "local_aabb_direction": "+z",
                "local_aabb_surface_offset": -0.006,
                "local_aabb_center_offset": (0.0, 0.05, 0.0),
                "local_aabb_approach_rotation_deg": 0.0,
            },
        }
    },
}

DRAWER_PUSH_KWARGS = {
    "articulation_engine": {
        "push": {
            "init": {},
            "context": {
                "direction": DRAWER_CLOSE_PUSH_DIRECTION,
                "frame": "world",
                "offset": 0.10,
                "approach_direction": DRAWER_FINGERTIP_APPROACH_DIRECTION,
                "closing_axis": DRAWER_CLOSE_CLOSING_AXIS,
                "closing_axis_frame": "world",
                "step_size": 0.002,
            },
        },
    },
}

DRAWER_EXECUTE_KWARGS = {
    "articulation_engine": {
        "push": {
            "init": {},
            "context": {
                "direction": DRAWER_CLOSE_PUSH_DIRECTION,
                "frame": "world",
                "distance": 0.15,
                "step_size": 0.002,
            },
        },
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the lab Franka black-bowl bottom-drawer task."
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Unity sync TCP port (default: from config.yaml).",
    )
    parser.add_argument(
        "--scene-yaml",
        default=DEFAULT_SCENE_YAML,
        help="Scene YAML under examples/lab/libero, or a full path.",
    )
    parser.add_argument(
        "-v",
        "--vis",
        action="store_true",
        help="Show Genesis viewer (Unisis physics backend window).",
    )
    parser.add_argument(
        "--show-fps-console",
        action="store_true",
        help="Show Genesis FPS logs in the console.",
    )
    return parser.parse_args()


def resolve_scene_yaml_path(scene_yaml: str | Path) -> Path:
    path = Path(scene_yaml).expanduser()
    if path.is_file():
        return path.resolve()

    repo_root = Path(__file__).resolve().parents[3]
    if len(path.parts) == 1:
        lab_libero_path = (
            repo_root / "examples" / "lab" / "libero" / path.name
        ).resolve()
        if lab_libero_path.is_file():
            return lab_libero_path

    resolved = path.resolve()
    if resolved.is_file():
        return resolved
    raise FileNotFoundError(
        f"Scene YAML not found: {str(scene_yaml)!r} "
        f"(tried examples/lab/libero and {resolved})"
    )


def apply_unity_port(env: UnisisBaseEnv, port: int | None) -> None:
    cfg = load_default()
    base = cfg.get("service") or ServiceConfig()
    sync_port = int(port) if port is not None else int(base.port)
    mesh_http_port = int(port) + 200 if port is not None else base.mesh_http_port
    env.sim._service = ServiceConfig(
        host=getattr(base, "host", "127.0.0.1"),
        port=sync_port,
        mesh_http_port=mesh_http_port,
        mesh_url_host=getattr(base, "mesh_url_host", None),
    )


def release_episode_memory() -> None:
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (AttributeError, OSError):
            pass


def put_bowl_in_bottom_drawer(env: UnisisBaseEnv) -> None:
    grasp_object(env, BOWL_NAME, grasp_kwargs=BOWL_GRASP_KWARGS)
    close_gripper(env, bound_object=BOWL_NAME)
    move_relative_pose(env, position=(0.0, 0.0, 0.03), planner="cartesian_push")
    put_into_region(
        env,
        grasped_object_name=BOWL_NAME,
        target_object_name=CABINET_NAME,
        target_link_name=BOTTOM_DRAWER_LINK_NAME,
    )
    open_gripper(env, bound_object=BOWL_NAME)
    move_relative_pose(env, position=(0.0, 0.0, 0.08), planner="cartesian_push")


def push_bottom_drawer_closed(env: UnisisBaseEnv) -> None:
    open_gripper(env)
    approach_articulation(
        env,
        CABINET_NAME,
        link=BOTTOM_DRAWER_LINK_NAME,
        articulation_kwargs=DRAWER_PUSH_KWARGS,
    )
    execute_articulation(
        env,
        CABINET_NAME,
        link=BOTTOM_DRAWER_LINK_NAME,
        articulation_kwargs=DRAWER_EXECUTE_KWARGS,
    )
    move_relative_pose(env, position=(0.05, 0.0, 0.05), planner="cartesian_push")


def run_drawer_episode(env: UnisisBaseEnv) -> None:
    open_gripper(env)
    env.step(PRE_TASK_STEPS)
    put_bowl_in_bottom_drawer(env)
    push_bottom_drawer_closed(env)
    env.step(SETTLE_STEPS)


def main() -> None:
    args = parse_args()
    scene_yaml_path = resolve_scene_yaml_path(args.scene_yaml)

    env = UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU,
            genesis_precision="32",
            show_fps_console=args.show_fps_console,
            show_viewer=args.vis,
            enable_unity_sync=True,
        )
    )
    apply_unity_port(env, args.port)

    try:
        print(scene_yaml_path)
        if args.port is not None:
            print(f"Unity sync port: {args.port}")
        env.load_scene_from_yaml(scene_yaml_path)

        while True:
            run_drawer_episode(env)
            env.sim.reset_scene()
            release_episode_memory()
    finally:
        env.close()


if __name__ == "__main__":
    main()
