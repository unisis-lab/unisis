"""Recorder-invoked alphabet soup pick-and-place using physical primitives."""

from examples.benchmarks.manipulation.validate_alphabet_soup_basket import (
    check_alphabet_soup_in_basket,
)
from examples.synthesis.demo.franka_alphabet_soup_basket_demo import (
    ALPHABET_SOUP_GRASP_KWARGS,
    ALPHABET_SOUP_NAME,
    BASKET_CONTAIN_REGION,
    BASKET_NAME,
    BASKET_PLACEMENT_KWARGS,
)
from unisis.synthesis.utils import (
    close_gripper,
    grasp_object,
    move_relative_pose,
    open_gripper,
    put_into_region,
)


def run(env, event):
    event("Opening the gripper")
    open_gripper(env)
    env.step(200)

    event("Approaching and grasping the alphabet soup can")
    grasp_object(env, ALPHABET_SOUP_NAME, grasp_kwargs=ALPHABET_SOUP_GRASP_KWARGS)
    close_gripper(env)

    event("Lifting the soup can")
    move_relative_pose(env, position=(0.0, 0.0, 0.2))

    event("Placing the soup can into the basket")
    put_into_region(
        env,
        grasped_object_name=ALPHABET_SOUP_NAME,
        target_object_name=BASKET_NAME,
        region=BASKET_CONTAIN_REGION,
        placement_kwargs=BASKET_PLACEMENT_KWARGS,
    )

    event("Releasing the can and retreating")
    open_gripper(env)
    move_relative_pose(env, position=(0.0, 0.0, 0.08), planner="cartesian_push")
    env.step(1000)

    event("Verifying the soup can is in the basket")
    success = check_alphabet_soup_in_basket(env)
    if not success:
        raise RuntimeError("Alphabet soup can is not inside the basket after settling.")
    return success
