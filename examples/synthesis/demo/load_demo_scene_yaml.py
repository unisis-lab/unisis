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
    ("cube_red", "flat_yellow_block"),
    ("cube_green", "cube_red"),
    ("cube_blue", "cube_green"),
)


def stack_cube_on_target(env: UnisisBaseEnv, cube_name: str, target_name: str) -> None:
    open_gripper(env)
    grasp_object(
        env,
        cube_name,
        grasp_kwargs={"num_waypoints": 200},
    )
    close_gripper(env)

    move_relative_pose(
        env,
        position=[0.0, 0.0, 0.08],
        planner="plan",
        grasped_object_name=cube_name,
    )
    # return
    move_to_contact(
        env,
        grasped_object_name=cube_name,
        target_object_name=target_name,
        max_approach_distance=0.25,
        grasped_shape_engine={"z_aligned": {}},
        target_shape_engine={"z_aligned": {"feature_point": "top"}},
        contact_kwargs={
            "approach_step_size": 0.0015,
            "num_waypoints": 400,
            "precontact_offset": 0.05,
        },
    )
    open_gripper(env)
    env.step(80)
    move_relative_pose(env, position=[0.0, 0.0, 0.05], planner="plan")


env = UnisisBaseEnv(
    BaseEnvConfig(
        device=Device.CPU,
        genesis_precision="32",
        show_viewer=True,
    )
)

try:
    # env.load_scene_from_yaml("output/lab/franka_0_cube.yaml")
    # env.load_scene_from_yaml("output/lab/rizon4_0_cube.yaml")
    env.load_scene_from_yaml("output/lab/dual_0_cube.yaml")
    open_gripper(env)
    move_relative_pose(
        env,
        position=[0.0, 0.0, 0.2],
        planner="cartesian_push",
        # grasped_object_name=cube_name,
    )
    # env.step(1000)
    # close_gripper(env)
    # env.step(1000)
    # open_gripper(env)
    # grasp_object(env, "cube_red")
    # while True:
    #     env.step()
    for cube_name, target_name in STACK_STEPS:
        stack_cube_on_target(env, cube_name, target_name)

    while True:
        env.step()
finally:
    env.close()
