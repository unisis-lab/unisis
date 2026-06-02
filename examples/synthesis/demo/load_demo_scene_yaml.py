import os.path
from pathlib import Path

from unisis.engine.config import Device
from unisis.synthesis.utils import (
    BaseEnvConfig,
    UnisisBaseEnv,
    close_gripper,
    grasp_object,
    is_on_top_of,
    move_relative_pose,
    move_to_contact,
    open_gripper,
)

STACK_STEPS = (
    ("object_red", "object_yellow"),
    ("object_green", "object_red"),
    ("object_blue", "object_green"),
)

OBJECT_CONFIGS = {
    "cube": {
        "grasp_waypoints": 150,
        "gripper_width": 0.025,
    },
    "cylinder": {
        "grasp_waypoints": 250,
        "gripper_width": 0.03,
    },
}


def check_stack(env: UnisisBaseEnv) -> bool:
    results = [
        (object_name, target_name, is_on_top_of(env, object_name, target_name))
        for object_name, target_name in STACK_STEPS
    ]
    for object_name, target_name, is_stacked in results:
        print(f"[stack-check] {object_name} on {target_name}: {is_stacked}")
    success = all(is_stacked for _, _, is_stacked in results)
    print(f"[stack-check] success: {success}")
    return success


def get_object_config(scene_yaml: str) -> dict[str, float | int]:
    for object_type, config in OBJECT_CONFIGS.items():
        if object_type in scene_yaml:
            return config
    msg = f"Cannot infer object config from scene yaml: {scene_yaml}"
    raise ValueError(msg)


def stack_object_on_target(
    env: UnisisBaseEnv,
    object_name: str,
    target_name: str,
    *,
    grasp_waypoints: int,
    gripper_width: float,
) -> None:
    open_gripper(env)
    grasp_object(
        env,
        object_name,
        grasp_kwargs={"num_waypoints": grasp_waypoints},
    )
    close_gripper(env, gripper_width=gripper_width)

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
            "num_waypoints": 250,
            "precontact_offset": 0.05,
        },
    )
    open_gripper(env)
    env.step(80)
    move_relative_pose(env, position=[0.0, 0.0, 0.05], planner="cartesian_push")


env = UnisisBaseEnv(
    BaseEnvConfig(
        device=Device.CPU,
        genesis_precision="32",
        show_viewer=True,
    )
)

try:
    # scene_yaml = "dual_0_cube.yaml"
    # scene_yaml = "franka_0_cube.yaml"
    # scene_yaml = "rizon4_0_cube.yaml"
    # scene_yaml = "dual_0_cylinder.yaml"
    scene_yaml = "franka_0_cylinder.yaml"
    # scene_yaml = "rizon4_0_cylinder.yaml"
    print(scene_yaml)
    object_config = get_object_config(scene_yaml)
    repo_root = Path(__file__).resolve().parents[3]
    yaml_path = repo_root / "examples" / "lab" / scene_yaml
    env.load_scene_from_yaml(yaml_path)
    # env.start_recording()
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
                grasp_waypoints=object_config["grasp_waypoints"],
                gripper_width=object_config["gripper_width"],
            )

        output_file = os.path.join("output", scene_yaml.replace(".yaml", ".mp4"))
        # env.stop_recording(output_file)
        env.step(1000)

        if not check_stack(env):
            input()

        env.sim.reset_scene()
    # while True:
    #     env.step()
finally:
    env.close()
