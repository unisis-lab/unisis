from __future__ import annotations

import argparse
from pathlib import Path

from unisis.engine.config import Device, ServiceConfig, load_default
from unisis.synthesis import (
    BaseEnvConfig,
    UnisisBaseEnv,
    close_gripper,
    grasp_object,
    move_relative_pose,
    open_gripper,
)
from unisis.synthesis.env.robot_telemetry_ui import install_unity_robot_telemetry

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SCENE_YAML = PROJECT_ROOT / "assets" / "pcb" / "PCB" / "scene.yaml"
DEFAULT_ROBOT_NAME = "franka2"
DEFAULT_PCB_NAME = "PCB_2"
DEFAULT_DRAG_DISTANCE = 0.08
DRAG_DIRECTION = (0.0, -1.0, 0.0)

PCB_EDGE_GRASP_KWARGS = {
    "num_waypoints": 180,
    "approach_step_size": 0.001,
    "grasp_context": {
        "pregrasp_offset": 0.10,
        "width_clearance": 0.002,
        "max_gripper_width": 0.020,
        "min_gripper_width": 0.005,
    },
    "grasp_engine": {
        "local_aabb": {
            "init": {},
            "context": {
                "local_aabb_direction": "-y",
                "local_aabb_surface_offset": -0.010,
            },
        }
    },
}

OPEN_GRIPPER_KWARGS = {
    "settle_steps": 80,
}

CLOSE_GRIPPER_KWARGS = {
    "grasp_force": (-8.0, -8.0),
    "gripper_width": 0.004,
    "pre_force_steps": 200,
    "post_force_steps": 100,
    "sustain_closed_steps": 200,
}

DRAG_KWARGS = {
    "planner": "cartesian_push",
    "cartesian_step_size": 0.001,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Use one Franka arm to grasp a PCB edge and drag it outward."
    )
    parser.add_argument(
        "--scene-yaml",
        type=Path,
        default=DEFAULT_SCENE_YAML,
        help="PCB scene YAML. Default: assets/pcb/PCB/scene.yaml",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Unity sync TCP port (default: from config.yaml).",
    )
    parser.add_argument(
        "-v",
        "--vis",
        action="store_true",
        help="Show the Genesis viewer.",
    )
    parser.add_argument(
        "--show-fps-console",
        action="store_true",
        help="Show Genesis FPS logs in the console.",
    )
    return parser.parse_args()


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


def select_robot(env: UnisisBaseEnv, robot_name: str) -> None:
    robot = env.get_robot(robot_name)
    robot_adapter = env.get_robot_adapter(robot_name)
    if robot is None or robot_adapter is None:
        available = sorted(env.robots_by_name)
        raise KeyError(
            f"Robot {robot_name!r} was not found. Available robots: {available}"
        )
    env.robot = robot
    env.robot_adapter = robot_adapter


def grasp_pcb_edge_and_drag(env: UnisisBaseEnv) -> None:
    if DEFAULT_DRAG_DISTANCE <= 0.0:
        raise ValueError("DEFAULT_DRAG_DISTANCE must be positive.")
    env.require_entity(DEFAULT_PCB_NAME)

    open_gripper(env, **OPEN_GRIPPER_KWARGS)
    grasp_object(env, DEFAULT_PCB_NAME, grasp_kwargs=PCB_EDGE_GRASP_KWARGS)
    close_gripper(env, **CLOSE_GRIPPER_KWARGS)
    move_relative_pose(
        env,
        position=tuple(
            component * DEFAULT_DRAG_DISTANCE for component in DRAG_DIRECTION
        ),
        grasped_object_name=DEFAULT_PCB_NAME,
        **DRAG_KWARGS,
    )


def main() -> None:
    args = parse_args()
    scene_yaml = args.scene_yaml.expanduser().resolve()

    env = UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU,
            backend="genesis",
            genesis_precision="32",
            show_fps_console=args.show_fps_console,
            show_viewer=args.vis,
            enable_unity_sync=True,
        )
    )
    apply_unity_port(env, args.port)

    try:
        print(f"[pcb_to_holder] scene yaml: {scene_yaml}")
        if args.port is not None:
            print(f"[pcb_to_holder] Unity sync port: {args.port}")

        env.load_scene_from_yaml(scene_yaml)
        select_robot(env, DEFAULT_ROBOT_NAME)
        install_unity_robot_telemetry(env, log_prefix="pcb_to_holder")
        print(
            f"[pcb_to_holder] {DEFAULT_ROBOT_NAME} grasping the -Y edge of "
            f"{DEFAULT_PCB_NAME} and dragging it {DEFAULT_DRAG_DISTANCE:.3f} m outward."
        )
        grasp_pcb_edge_and_drag(env)
        print("[pcb_to_holder] Drag finished; continuing simulation.")
        while True:
            env.step()
    finally:
        env.close()


if __name__ == "__main__":
    main()
