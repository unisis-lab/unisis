from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from unisis.engine.config import Device
from unisis.synthesis import (
    BaseEnvConfig,
    UnisisBaseEnv,
)
from unisis.synthesis.api.primitives import (
    close_gripper,
    grasp_object,
    grasp_object_link,
    move_joint_relative_pose,
    move_relative_pose,
    open_gripper,
    put_on_region,
)
from unisis.synthesis.libero_goal_checker import print_libero_goal_evaluation

SCENE_YAML = "examples/synthesis/scene_yaml/libero/libero_10/KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it.yaml"

STOVE_NAME = "flat_stove_1"
STOVE_SWITCH_LINK_NAME = "button"
STOVE_COOK_REGION_NAME = "cook_region"
MOKA_POT_NAME = "moka_pot_1"


def _as_printable(value: Any) -> Any:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def _format_attrs(attrs: dict[str, Any]) -> str:
    return ", ".join(f"{key}={value!r}" for key, value in attrs.items())


def _resolve_entity_xml_path(scene_yaml_path: Path, entity_id: str) -> Path | None:
    with scene_yaml_path.open("r", encoding="utf-8") as f:
        scene_config = yaml.safe_load(f)

    for entity_config in scene_config.get("entities", []):
        if entity_config.get("id") == entity_id and "file" in entity_config:
            return (scene_yaml_path.parent / entity_config["file"]).resolve()
    return None


def _print_button_mjcf_params(stove_xml_path: Path) -> None:
    root = ET.parse(stove_xml_path).getroot()
    button_body = root.find(".//body[@name='button']")
    if button_body is None:
        print(f"[button physics] MJCF body 'button' not found in {stove_xml_path}")
        return

    print(f"[button physics] MJCF: {stove_xml_path}")
    print(f"[button physics] body: {_format_attrs(button_body.attrib)}")

    inertial = button_body.find("inertial")
    if inertial is not None:
        print(f"[button physics] inertial: {_format_attrs(inertial.attrib)}")

    joint = button_body.find("joint")
    if joint is not None:
        print(f"[button physics] joint: {_format_attrs(joint.attrib)}")

    geoms = button_body.findall("geom")
    collision_geoms = [
        geom
        for geom in geoms
        if geom.attrib.get("contype", "1") != "0"
        or geom.attrib.get("conaffinity", "1") != "0"
    ]
    print(
        "[button physics] geoms: "
        f"total={len(geoms)}, collision_like={len(collision_geoms)}"
    )
    for index, geom in enumerate(collision_geoms[:5]):
        attrs = {
            key: geom.attrib[key]
            for key in (
                "type",
                "pos",
                "quat",
                "size",
                "density",
                "friction",
                "solref",
                "solimp",
                "contype",
                "conaffinity",
            )
            if key in geom.attrib
        }
        print(f"[button physics] collision geom {index}: {_format_attrs(attrs)}")
    if len(collision_geoms) > 5:
        print(f"[button physics] collision geoms omitted: {len(collision_geoms) - 5}")


def _print_button_runtime_params(env: UnisisBaseEnv) -> None:
    stove = env.require_entity(STOVE_NAME)
    link = stove.get_link(STOVE_SWITCH_LINK_NAME)
    joint = stove.get_joint(STOVE_SWITCH_LINK_NAME)

    if link is None:
        print(f"[button physics] runtime link {STOVE_SWITCH_LINK_NAME!r}: not found")
    else:
        link_attrs = {
            name: _as_printable(getattr(link, name))
            for name in (
                "name",
                "idx",
                "idx_local",
                "parent_idx",
                "mass",
                "inertial_mass",
                "inertia",
                "inertial_i",
                "invweight",
            )
            if hasattr(link, name)
        }
        print(f"[button physics] runtime link attrs: {_format_attrs(link_attrs)}")

    print(f"[button physics] runtime joint: {joint}")
    if joint is not None:
        joint_attrs = {
            name: _as_printable(getattr(joint, name))
            for name in (
                "name",
                "idx",
                "idx_local",
                "dof_idx_local",
                "dofs_idx_local",
                "type",
                "axis",
                "damping",
                "stiffness",
                "frictionloss",
            )
            if hasattr(joint, name)
        }
        print(f"[button physics] runtime joint attrs: {_format_attrs(joint_attrs)}")


def print_button_physics(env: UnisisBaseEnv, scene_yaml_path: Path) -> None:
    print("[button physics] ===== flat_stove_1.button =====")
    stove_xml_path = _resolve_entity_xml_path(scene_yaml_path, STOVE_NAME)
    if stove_xml_path is None:
        print(f"[button physics] entity {STOVE_NAME!r} XML path not found.")
    else:
        _print_button_mjcf_params(stove_xml_path)
    _print_button_runtime_params(env)
    print("[button physics] =================================")


def turn_on_the_stove(env: UnisisBaseEnv) -> None:
    # TODO: Libero toggles flat_stove "burner" MuJoCo site alpha via set_visualization()
    # when button qpos >= 0.5; Genesis does not render MJCF sites, so the burner stays
    # metal-colored. Sync a red-on indicator (geom/debug draw/Unity link color) here.
    grasp_object_link(
        env,
        STOVE_NAME,
        STOVE_SWITCH_LINK_NAME,
        grasp_kwargs={
            "grasp_context": {
                "pregrasp_offset": 0.06,
                "width_clearance": 0.01,
                "max_gripper_width": 0.08,
            },
            "grasp_engine": {
                "world_center_up": {
                    "init": {},
                    "context": {
                        "world_top_inset": 0.01,
                        "closing_axis": "world_y",
                    },
                }
            },
        },
    )
    close_gripper(env, gripper_width=0.015, grasp_force=(-200, -200))
    move_joint_relative_pose(env, {"joint7": np.deg2rad(-90.0)}, num_waypoints=90)
    open_gripper(env)


def put_moka_pot_on_stove(env: UnisisBaseEnv) -> None:
    grasp_object(
        env,
        MOKA_POT_NAME,
        grasp_kwargs={
            "grasp_context": {
                "pregrasp_offset": 0.08,
                "width_clearance": 0.01,
                "max_gripper_width": 0.078,
            },
            "grasp_engine": {
                "local_aabb": {
                    "init": {},
                    "context": {
                        "local_aabb_surface_offset": -0.032,
                        "local_aabb_direction": "+z",
                        "local_aabb_center_offset": (0, 0.055, 0),
                    },
                }
            },
        },
    )
    close_gripper(env, grasp_force=(-10, -10))
    move_relative_pose(env, position=(0.0, 0.0, 0.05), planner="cartesian_push")
    put_on_region(
        env,
        grasped_object_name=MOKA_POT_NAME,
        target_object_name=STOVE_NAME,
        region=STOVE_COOK_REGION_NAME,
        placement_kwargs={
            "preplace_offset": 0.1,
        },
    )
    open_gripper(env)
    move_relative_pose(env, position=(0.0, 0.0, 0.08), planner="cartesian_push")


def run_task(env: UnisisBaseEnv) -> None:
    turn_on_the_stove(env)
    put_moka_pot_on_stove(env)


def main(show_viewer: bool = False, seed: int | None = None) -> None:
    scene_yaml_path = Path(SCENE_YAML).expanduser().resolve()
    env = UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU,
            genesis_precision="32",
            genesis_init_kwargs={"seed": seed} if seed is not None else {},
            show_viewer=show_viewer,
            enable_unity_sync=False,
            auto_add_ground=False,
            recording_camera_pos=(2.0, 0.0, 2.5),
            recording_camera_lookat=(0.0, 0.0, 0.8),
            recording_camera_fov=40,
        )
    )

    try:
        env.load_scene_from_yaml(scene_yaml_path, auto_build=True)
        env.step(200)
        print_button_physics(env, scene_yaml_path)
        run_task(env)
        env.step(10)
        print_libero_goal_evaluation(env, scene_yaml_path)
        if show_viewer:
            env.step(1000)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--vis", action="store_true", help="Enable viewer.")
    parser.add_argument("--seed", type=int, default=None, help="Genesis random seed.")
    args = parser.parse_args()
    main(show_viewer=args.vis, seed=args.seed)
