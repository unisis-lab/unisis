import argparse
from pathlib import Path

from unisis.engine.config import Device
from unisis.synthesis.utils import (
    BaseEnvConfig,
    UnisisBaseEnv,
    close_gripper,
    grasp_object,
    move_relative_pose,
    move_to_contact,
    open_gripper,
)

STACK_STEPS = (
    ("object_red", "object_yellow"),
    ("object_green", "object_red"),
    ("object_blue", "object_green"),
)

GRASP_WAYPOINTS = 120
CONTACT_WAYPOINTS = 120
GRIPPER_WIDTH = 0.028


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the demo scene YAML stack task.")
    parser.add_argument(
        "--scene-yaml",
        default="franka_0_cylinder.yaml",
        help=(
            "Scene YAML filename under examples/lab, or an explicit path. "
            "Examples: franka_0_cube.yaml, rizon4_0_cylinder.yaml"
        ),
    )
    return parser.parse_args()


def resolve_scene_yaml_path(scene_yaml: str) -> Path:
    repo_root = Path(__file__).resolve().parents[3]
    yaml_path = Path(scene_yaml).expanduser()
    if not yaml_path.is_absolute() and len(yaml_path.parts) == 1:
        yaml_path = repo_root / "examples" / "lab" / yaml_path
    return yaml_path.resolve()


def stack_object_on_target(
    env: UnisisBaseEnv,
    object_name: str,
    target_name: str,
) -> None:
    open_gripper(env)
    grasp_object(
        env,
        object_name,
        grasp_kwargs={"num_waypoints": GRASP_WAYPOINTS},
    )
    close_gripper(env, gripper_width=GRIPPER_WIDTH)

    move_relative_pose(
        env,
        position=[0.0, 0.0, 0.08],
        planner="cartesian_push",
        grasped_object_name=object_name,
    )
    # return
    move_to_contact(
        env,
        grasped_object_name=object_name,
        target_object_name=target_name,
        max_approach_distance=0.25,
        grasped_shape_engine={"z_aligned": {}},
        target_shape_engine={"z_aligned": {"feature_point": "top"}},
        contact_kwargs={
            "approach_step_size": 0.0015,
            "num_waypoints": CONTACT_WAYPOINTS,
            "precontact_offset": 0.05,
        },
    )
    open_gripper(env)
    env.step(80)
    move_relative_pose(env, position=[0.0, 0.0, 0.05], planner="cartesian_push")


if __name__ == "__main__":
    env = UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU,
            genesis_precision="32",
            show_viewer=True,
        )
    )

    try:
        args = parse_args()
        scene_yaml = args.scene_yaml
        print(scene_yaml)
        env.load_scene_from_yaml(resolve_scene_yaml_path(scene_yaml))
        while True:  # run multiple episodes in the same scene
            open_gripper(env)
            move_relative_pose(
                env,
                position=[0.0, 0.0, 0.05],
                planner="cartesian_push",
            )
            for object_name, target_name in STACK_STEPS:
                stack_object_on_target(
                    env,
                    object_name,
                    target_name,
                )

            env.step(1000)
            env.sim.reset_scene()
        # while True:
        #     env.step()
    finally:
        env.close()
