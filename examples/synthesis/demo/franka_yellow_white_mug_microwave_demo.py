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

MICROWAVE_NAME = "microwave_1"
MICROWAVE_DOOR_LINK_NAME = "microdoorroot"
MICROWAVE_DOOR_JOINT_NAME = "microjoint"
MUG_NAME = "white_yellow_mug_1"

DEFAULT_SCENE_YAML = "franka_yellow_white_mug_microwave.yaml"
PRE_TASK_STEPS = 200
SETTLE_STEPS = 1000

MUG_GRASP_KWARGS = {
    "num_waypoints": 150,
    "grasp_context": {
        "pregrasp_offset": 0.02,
        "width_clearance": 0.005,
        "max_gripper_width": 0.078,
    },
    "grasp_engine": {
        "local_aabb": {
            "init": {},
            "context": {
                "local_aabb_direction": "+x",
                "local_aabb_surface_offset": 0.0,
                "local_aabb_center_offset": (0.0, 0.0, 0.01),
                "local_aabb_approach_rotation_deg": 90.0,
            },
        }
    },
}

MICROWAVE_PLACEMENT_KWARGS = {
    "preplace_offset": 0.2,
    "approach_axis": "+x",
    "xy_offset": (-0.04, -0.013),
    "bottom_clearance": 0.01,
    "object_orientation": {
        "object_axis": "+x",
        "target_axis": "-x",
    },
}

# The lab microwave is rotated 90 degrees around world Z from the source task.
MICROWAVE_DOOR_APPROACH_KWARGS = {
    "articulation_context": {
        "num_waypoints": 180,
    },
    "articulation_engine": {
        "push": {
            "init": {},
            "context": {
                "direction": (-0.343, -0.939, -1.0),
                "frame": "world",
                "offset": 0.1,
                "face_percentile": 10.0,
                "approach_direction": "-z",
                "step_size": 0.002,
            },
        },
    },
}

MICROWAVE_DOOR_CLOSE_KWARGS = {
    "articulation_context": {
        "num_waypoints": 80,
    },
    "articulation_engine": {
        "hinge": {
            "init": {},
            "context": {
                "joint": MICROWAVE_DOOR_JOINT_NAME,
                "target_joint_position": 0.0,
                "step_size": 0.002,
            },
        },
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the lab Franka yellow-white-mug microwave task."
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


def put_mug_in_microwave(env: UnisisBaseEnv) -> None:
    grasp_object(env, MUG_NAME, grasp_kwargs=MUG_GRASP_KWARGS)
    close_gripper(env, grasp_force=(-30, -30), bound_object=MUG_NAME)
    move_relative_pose(env, position=(0.0, 0.0, 0.05), planner="cartesian_push")
    put_into_region(
        env,
        grasped_object_name=MUG_NAME,
        target_object_name=MICROWAVE_NAME,
        region="heating_region",
        placement_kwargs=MICROWAVE_PLACEMENT_KWARGS,
    )
    open_gripper(env, bound_object=MUG_NAME)
    move_relative_pose(env, position=(-0.1, 0.0, 0.0), planner="cartesian_push")
    move_relative_pose(env, position=(-0.3, 0.0, 0.1), planner="plan")


def close_microwave(env: UnisisBaseEnv) -> None:
    approach_articulation(
        env,
        MICROWAVE_NAME,
        link=MICROWAVE_DOOR_LINK_NAME,
        articulation_kwargs=MICROWAVE_DOOR_APPROACH_KWARGS,
    )
    execute_articulation(
        env,
        MICROWAVE_NAME,
        link=MICROWAVE_DOOR_LINK_NAME,
        articulation_kwargs=MICROWAVE_DOOR_CLOSE_KWARGS,
    )


def run_microwave_episode(env: UnisisBaseEnv) -> None:
    open_gripper(env)
    env.step(PRE_TASK_STEPS)
    put_mug_in_microwave(env)
    close_microwave(env)
    env.step(SETTLE_STEPS)


def main() -> None:
    args = parse_args()
    scene_yaml_path = resolve_scene_yaml_path(args.scene_yaml)

    print(scene_yaml_path)
    if args.port is not None:
        print(f"Unity sync port: {args.port}")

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
        env.load_scene_from_yaml(scene_yaml_path)

        while True:
            run_microwave_episode(env)
            env.sim.reset_scene()
            release_episode_memory()
    finally:
        env.close()


if __name__ == "__main__":
    main()
