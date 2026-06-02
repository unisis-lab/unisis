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
    ("cylinder_red", "flat_yellow_cylinder"),
    ("cylinder_green", "cylinder_red"),
    ("cylinder_blue", "cylinder_green"),
)


def check_stack(env: UnisisBaseEnv) -> bool:
    results = [
        (cylinder_name, target_name, is_on_top_of(env, cylinder_name, target_name))
        for cylinder_name, target_name in STACK_STEPS
    ]
    for cylinder_name, target_name, is_stacked in results:
        print(f"[stack-check] {cylinder_name} on {target_name}: {is_stacked}")
    success = all(is_stacked for _, _, is_stacked in results)
    print(f"[stack-check] success: {success}")
    return success


def stack_cylinder_on_target(
    env: UnisisBaseEnv, cylinder_name: str, target_name: str
) -> None:
    open_gripper(env)
    grasp_object(
        env,
        cylinder_name,
        grasp_kwargs={"num_waypoints": 250},
    )
    close_gripper(env, gripper_width=0.03)

    move_relative_pose(
        env,
        position=[0.0, 0.0, 0.08],
        planner="cartesian_push",
        grasped_object_name=cylinder_name,
    )
    # return
    move_to_contact(
        env,
        grasped_object_name=cylinder_name,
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
    # scene_yaml = "franka_0_cylinder.yaml"
    scene_yaml = "rizon4_0_cylinder.yaml"
    # scene_yaml = "dual_0_cylinder.yaml"
    print(scene_yaml)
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
        for cylinder_name, target_name in STACK_STEPS:
            stack_cylinder_on_target(env, cylinder_name, target_name)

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
