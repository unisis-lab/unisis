from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import yaml

from unisis.engine.config import Device
from unisis.synthesis.utils import (
    BaseEnvConfig,
    UnisisBaseEnv,
    close_gripper,
    grasp_object,
    grasp_object_link,
    move_relative_pose,
    move_to_contact,
    open_gripper,
)

STOVE_NAME = "flat_stove_1"
STOVE_SWITCH_LINK_NAME = "button"
STOVE_COOK_LINK_NAME = "burner"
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
        print(
            "[button physics] collision geoms omitted: " f"{len(collision_geoms) - 5}"
        )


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
    # 好像因为按钮的阻尼很大
    for _ in range(6):
        move_relative_pose(
            env,
            orientation=(0, 0, 90 / 6),
        )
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
                        "local_aabb_surface_offset": -0.012,
                        "local_aabb_direction": "+z",
                        "local_aabb_center_offset": (0, 0.05, 0),
                    },
                }
            },
        },
    )
    close_gripper(env, grasp_force=(-10, -10))

    move_relative_pose(
        env,
        position=(0.0, 0.0, 0.08),
        planner="cartesian_push",
        grasped_object_name=MOKA_POT_NAME,
    )
    move_to_contact(
        env,
        grasped_object_name=MOKA_POT_NAME,
        target_object_name=STOVE_NAME,
        target_link_name=STOVE_COOK_LINK_NAME,
        max_approach_distance=0.25,
        grasped_shape_engine={"z_aligned": {}},
        target_shape_engine={"z_aligned": {"feature_point": "top"}},
        contact_kwargs={
            # "approach_step_size": 0.0015,
            # "num_waypoints": 250,
            "precontact_offset": 0.1,
            "contact_end": "down",
        },
    )
    open_gripper(env)
    move_relative_pose(env, position=(0.0, 0.0, 0.08), planner="cartesian_push")


def main() -> None:
    scene_yaml = "examples/synthesis/scene_yaml/libero/libero_10/KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it.yaml"

    scene_yaml_path = Path(scene_yaml).expanduser().resolve()
    env = UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU,
            genesis_precision="32",
            show_viewer=True,
            auto_add_ground=False,
        )
    )

    try:
        env.load_scene_from_yaml(scene_yaml_path, auto_build=True)
        print_button_physics(env, scene_yaml_path)
        # input("Press Enter to turn on the stove...")
        turn_on_the_stove(env)
        # input("Press Enter to put the moka pot on the stove...")
        put_moka_pot_on_stove(env)

        while True:
            env.step(1000)
    finally:
        env.close()


if __name__ == "__main__":
    main()
