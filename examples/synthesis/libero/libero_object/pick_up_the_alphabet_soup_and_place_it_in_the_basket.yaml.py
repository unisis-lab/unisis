from __future__ import annotations

import argparse
from pathlib import Path

from unisis.engine.config import Device
from unisis.synthesis.utils import (
    BaseEnvConfig,
    UnisisBaseEnv,
    close_gripper,
    grasp_object,
    move_relative_pose,
    open_gripper,
    put_into_region,
)
from unisis.synthesis.utils.libero_goal_checker import print_libero_goal_evaluation
from unisis.synthesis.utils.tactile_live_plot import (
    install_tactile_live_plots,
    patch_env_step_for_tactile_plots,
)

ALPHABET_SOUP_NAME = "alphabet_soup_1"
BASKET_NAME = "basket_1"
BASKET_CONTAIN_REGION = "contain_region"

ALPHABET_SOUP_GRASP_KWARGS = {
    "grasp_context": {
        "pregrasp_offset": 0.08,
        "width_clearance": 0.005,
        "max_gripper_width": 0.078,
    },
    "grasp_engine": {
        "world_center_up": {
            "init": {},
            "context": {
                "world_top_inset": 0.03,
                "closing_axis": "world_x",
            },
        }
    },
}

BASKET_PLACEMENT_KWARGS = {
    "preplace_offset": 0.1,
    "approach_axis": "-z",
    # "object_orientation": {
    #     "object_axis": "+x",
    #     "target_axis": "+region_y",
    # },
    "clearance": 0.005,
    "bottom_clearance": 0.15,
    "settle_steps": 80,
}


def put_alphabet_soup_in_basket(env: UnisisBaseEnv) -> None:
    grasp_object(env, ALPHABET_SOUP_NAME, grasp_kwargs=ALPHABET_SOUP_GRASP_KWARGS)
    close_gripper(env, bound_object=ALPHABET_SOUP_NAME)
    move_relative_pose(env, position=(0.0, 0.0, 0.2))
    put_into_region(
        env,
        grasped_object_name=ALPHABET_SOUP_NAME,
        target_object_name=BASKET_NAME,
        region=BASKET_CONTAIN_REGION,
        placement_kwargs=BASKET_PLACEMENT_KWARGS,
    )
    open_gripper(env, bound_object=ALPHABET_SOUP_NAME)
    move_relative_pose(env, position=(0.0, 0.0, 0.08), planner="cartesian_push")


def main(show_viewer: bool = False) -> None:
    scene_yaml = "examples/synthesis/scene_yaml/libero/libero_object/pick_up_the_alphabet_soup_and_place_it_in_the_basket.yaml"

    scene_yaml_path = Path(scene_yaml).expanduser().resolve()
    env = UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU,
            genesis_precision="32",
            show_viewer=show_viewer,
            enable_unity_sync=True,
            auto_add_ground=False,
        )
    )

    plot_session = None
    try:
        env.load_scene_from_yaml(scene_yaml_path, auto_build=True)
        plot_session = install_tactile_live_plots(env, enabled=show_viewer)
        patch_env_step_for_tactile_plots(env, plot_session)

        while True:
            open_gripper(env, bound_object=ALPHABET_SOUP_NAME)
            env.step(200)
            put_alphabet_soup_in_basket(env)
            env.step(1000)
            print_libero_goal_evaluation(env, scene_yaml_path)
            env.sim.reset_scene()
    finally:
        if plot_session is not None:
            plot_session.close()
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--vis", action="store_true", help="Enable viewer.")
    args = parser.parse_args()
    main(show_viewer=args.vis)
