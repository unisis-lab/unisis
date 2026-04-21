from __future__ import annotations

"""Test the contact API by inserting a tube into a tube rack scene."""

import argparse
import tempfile
from pathlib import Path

import yaml

from unisis.synthesis.utils import (
    BaseEnvConfig,
    UnisisBaseEnv,
    close_gripper,
    grasp_object,
    has_collision,
    is_in_contact,
    move_relative_pose,
    move_to_contact,
    open_gripper,
)


def _default_scene_yaml() -> Path:
    return Path(__file__).resolve().parents[2] / "scene_yaml" / "franka_lab_n.yaml"


def _make_backend_scene_yaml(source_path: Path, backend: str) -> Path:
    if backend != "newton":
        return source_path

    with source_path.open(encoding="utf-8") as f:
        scene_data = yaml.safe_load(f) or {}

    project_root = source_path.parents[3]
    fr3_urdf = (
        project_root / "assets" / "franka_emika_panda" / "urdf" / "fr3_franka_hand.urdf"
    )
    if not fr3_urdf.exists():
        raise FileNotFoundError(f"Expected Newton Franka URDF at {fr3_urdf}")

    for entity in scene_data.get("entities", []):
        if entity.get("id") == "franka":
            entity["type"] = "urdf"
            entity["file"] = str(fr3_urdf.resolve())
            entity["use_fixed_base"] = True
        file_path = entity.get("file")
        if isinstance(file_path, str):
            candidate = Path(file_path).expanduser()
            if not candidate.is_absolute():
                resolved = (source_path.parent / candidate).resolve()
                if resolved.exists():
                    entity["file"] = str(resolved)

    tmp_dir = Path(tempfile.mkdtemp(prefix="tube_to_rack_contact_newton_"))
    patched_path = tmp_dir / source_path.name
    with patched_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(scene_data, f, sort_keys=False, allow_unicode=True)
    return patched_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test tube-to-rack contact using the synthesis contact API."
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without the Genesis viewer.",
    )
    args = parser.parse_args()

    backend = "newton"
    scene_yaml_path = _make_backend_scene_yaml(_default_scene_yaml().resolve(), backend)
    env = UnisisBaseEnv(
        BaseEnvConfig(
            backend=backend,
            show_viewer=not args.headless,
            auto_add_ground=True,
        )
    )
    try:
        env.load_scene_from_yaml(
            scene_yaml_path,
            project_root=str(scene_yaml_path.parents[2]),
            auto_build=True,
        )
        env.step(1000)
        grasp_object(env, "tube")
        close_gripper(env)
        move_relative_pose(
            env,
            grasped_object_name="tube",
            position=(0, 0, 0.1),
        )
        res = move_to_contact(
            env,
            grasped_object_name="tube",
            target_object_name="rack",
            contact_mode="axis_to_hole",
            max_approach_distance=0.08,
            grasped_shape_engine={
                "pca": {},
            },
            target_shape_engine={
                "medium_tube_rack": {},
            },
            contact_kwargs={"contact_end": "down"},
            # debug_set_object_contact_pose=True
        )
        print(
            "precontact hand target before refine:",
            res["precontact_result"]["target_pos"],
        )
        print(
            "precontact hand target after refine:",
            res["precontact_refine_result"]["target_pos"],
        )
        print("tube-rack contact detected:", is_in_contact(env, "tube", "rack"))
        print("tube collision detected:", has_collision(env, "tube"))
        move_relative_pose(
            env,
            grasped_object_name="tube",
            position=(0, 0, -0.037),
        )
        open_gripper(env)
        env.step(200)
        env.step(3000)
    finally:
        env.close()


if __name__ == "__main__":
    main()
