from __future__ import annotations

import argparse
import ctypes
import gc
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

from unisis.engine.config import Device, ServiceConfig, load_default
from unisis.synthesis import (
    BaseEnvConfig,
    UnisisBaseEnv,
    close_gripper,
    grasp_object,
    move_relative_pose,
    move_to_contact,
    open_gripper,
)
from unisis.synthesis.env.robot_telemetry_ui import install_unity_robot_telemetry

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SCENE_YAML = PROJECT_ROOT / "assets" / "pcb" / "Board" / "scene.yaml"

CYLINDER_NAME = "Cylinder_0"
BOARD_NAME = "board"
PRE_TASK_STEPS = 200
SETTLE_STEPS = 300
INSERTION_BOTTOM_CLEARANCE = 0.015

CYLINDER_GRASP_KWARGS = {
    "num_waypoints": 180,
    "grasp_context": {
        "pregrasp_offset": 0.10,
        "width_clearance": 0.003,
        "max_gripper_width": 0.078,
    },
    "grasp_engine": {
        "world_center_up": {
            "init": {},
            "context": {
                "world_top_inset": 0.012,
                "closing_axis": "world_x",
            },
        }
    },
}

CONTACT_KWARGS = {
    "contact_end": "down",
    "precontact_offset": 0.05,
    "approach_step_size": 0.0002,
    "num_waypoints": 200,
    "ee_pos_tol": 0.0002,
    "ee_rot_tol_deg": 0.2,
    "ee_servo_iters": 8,
    "ee_servo_gain": 0.8,
    "ee_servo_correction_limit": 0.005,
    "ee_servo_settle_steps": 10,
}


@dataclass(frozen=True)
class HoleTarget:
    region: str
    local_contact_point: tuple[float, float, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pick up Cylinder_0 and insert it into a random PCB board hole."
    )
    parser.add_argument(
        "--scene-yaml",
        type=Path,
        default=DEFAULT_SCENE_YAML,
        help="PCB scene YAML. Default: assets/pcb/Board/scene.yaml",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Unity sync TCP port (default: from config.yaml).",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="Number of episodes to run. Omit to loop forever.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for reproducible hole selection.",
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


def load_hole_targets(regions_xml: Path) -> tuple[HoleTarget, ...]:
    root = ET.parse(regions_xml).getroot()
    holes: list[HoleTarget] = []
    for site in root.findall(".//site"):
        name = site.attrib.get("name", "")
        if not name.startswith("hole_"):
            continue
        position = tuple(float(value) for value in site.attrib["pos"].split())
        size = tuple(float(value) for value in site.attrib["size"].split())
        if len(position) != 3 or len(size) < 2:
            raise ValueError(f"Invalid cylindrical hole site {name!r} in {regions_xml}")
        holes.append(
            HoleTarget(
                region=name,
                local_contact_point=(
                    position[0],
                    position[1],
                    position[2] - size[1] + INSERTION_BOTTOM_CLEARANCE,
                ),
            )
        )
    if not holes:
        raise ValueError(f"No hole regions found in {regions_xml}")
    return tuple(holes)


def insert_cylinder_into_hole(
    env: UnisisBaseEnv,
    *,
    hole: HoleTarget,
) -> None:
    open_gripper(env)
    env.step(PRE_TASK_STEPS)
    grasp_object(env, CYLINDER_NAME, grasp_kwargs=CYLINDER_GRASP_KWARGS)
    close_gripper(env, grasp_force=(-30, -30), gripper_width=0.050)
    move_relative_pose(
        env,
        position=(0.0, 0.0, 0.10),
        planner="cartesian_push",
        grasped_object_name=CYLINDER_NAME,
    )
    move_to_contact(
        env,
        grasped_object_name=CYLINDER_NAME,
        target_object_name=BOARD_NAME,
        contact_mode="axis_to_hole",
        grasped_shape_engine={"z_aligned": {}},
        target_shape_engine={
            "explicit_axis": {
                "local_center": hole.local_contact_point,
                "local_axis_dir": (0.0, 0.0, 1.0),
            }
        },
        max_approach_distance=0.05,
        ee_servo=3,
        contact_kwargs=CONTACT_KWARGS,
    )
    open_gripper(env)
    move_relative_pose(
        env,
        position=(0.0, 0.0, 0.10),
        planner="cartesian_push",
    )
    env.step(SETTLE_STEPS)


def release_episode_memory() -> None:
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (AttributeError, OSError):
            pass


def main() -> None:
    args = parse_args()
    if args.episodes is not None and args.episodes < 0:
        raise ValueError("--episodes must be non-negative.")

    scene_yaml = args.scene_yaml.expanduser().resolve()
    regions_xml = scene_yaml.parent / "assets" / "board_hole_regions.xml"
    hole_targets = load_hole_targets(regions_xml)
    rng = random.Random(args.seed)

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
        print(f"[pcb] scene yaml: {scene_yaml}")
        print(f"[pcb] hole regions: {len(hole_targets)} from {regions_xml}")
        if args.port is not None:
            print(f"[pcb] Unity sync port: {args.port}")

        env.load_scene_from_yaml(scene_yaml)
        install_unity_robot_telemetry(env, log_prefix="pcb_random_hole")

        episode_idx = 0
        while args.episodes is None or episode_idx < args.episodes:
            episode_idx += 1
            hole = rng.choice(hole_targets)
            print(f"[episode {episode_idx}] target region: {hole.region}")
            insert_cylinder_into_hole(env, hole=hole)
            print(f"[episode {episode_idx}] placed; resetting scene.")
            env.sim.reset_scene()
            release_episode_memory()
    finally:
        env.close()


if __name__ == "__main__":
    main()
