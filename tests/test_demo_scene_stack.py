from __future__ import annotations

from pathlib import Path

import pytest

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

SCENE_YAMLS = (
    "franka_0_cube.yaml",
    "rizon4_0_cube.yaml",
    "dual_0_cube.yaml",
)

STACK_STEPS = (
    ("object_red", "object_yellow"),
    ("object_green", "object_red"),
    ("object_blue", "object_green"),
)

REPEAT_COUNT = 3


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _stack_cube_on_target(env: UnisisBaseEnv, cube_name: str, target_name: str) -> None:
    open_gripper(env)
    grasp_object(
        env,
        cube_name,
        grasp_kwargs={"num_waypoints": 250},
    )
    close_gripper(env, gripper_width=0.03)

    move_relative_pose(
        env,
        position=[0.0, 0.0, 0.08],
        planner="cartesian_push",
        grasped_object_name=cube_name,
    )
    move_to_contact(
        env,
        grasped_object_name=cube_name,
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


def _run_stack_episode(env: UnisisBaseEnv) -> None:
    open_gripper(env)
    move_relative_pose(
        env,
        position=[0.0, 0.0, 0.05],
        planner="cartesian_push",
    )
    for cube_name, target_name in STACK_STEPS:
        _stack_cube_on_target(env, cube_name, target_name)
    env.step(1000)


def _stack_results(env: UnisisBaseEnv) -> dict[tuple[str, str], bool]:
    return {
        (cube_name, target_name): is_on_top_of(env, cube_name, target_name)
        for cube_name, target_name in STACK_STEPS
    }


@pytest.mark.parametrize("scene_yaml", SCENE_YAMLS)
def test_demo_scene_stacks_all_cubes_headless(scene_yaml: str) -> None:
    env = UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU,
            genesis_precision="32",
            show_viewer=True,
        )
    )

    try:
        yaml_path = _repo_root() / "examples" / "lab" / scene_yaml
        env.load_scene_from_yaml(yaml_path)

        for episode_index in range(REPEAT_COUNT):
            _run_stack_episode(env)
            results = _stack_results(env)
            assert all(results.values()), (
                f"{scene_yaml} episode {episode_index + 1} failed stack check: "
                f"{results}"
            )
            env.sim.reset_scene()
    finally:
        env.close()
