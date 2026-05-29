from __future__ import annotations

from typing import Any

from ...base_env import UnisisBaseEnv


def open_gripper(
    env: UnisisBaseEnv,
    *,
    gripper_width: float | None = None,
) -> dict[str, Any]:
    """Open the gripper.

    ``gripper_width`` is the target fingertip opening span in meters, using the
    same convention as ``GraspCandidate.width``. ``None`` opens fully. The
    robot adapter converts this span to joint commands internally.
    """
    robot_adapter = env.require_robot_adapter()
    robot_adapter.open_gripper(gripper_width)
    env.step(80)
    return {"gripper_state": "open"}


def close_gripper(
    env: UnisisBaseEnv,
    grasp_force=None,
    *,
    gripper_width: float | None = None,
) -> dict[str, Any]:
    """Close the gripper and optionally apply a sustained grasp force.

    ``gripper_width`` is the target fingertip opening span in meters, using the
    same convention as ``GraspCandidate.width``. ``None`` closes fully. The
    robot adapter converts this span to joint commands internally.
    """
    robot_adapter = env.require_robot_adapter()
    pre_force_steps = 500
    post_force_steps = 200
    # TODO: Automatically determine the number of pre/post force steps based on the expected time to complete the gripper close action and the expected time for forces to stabilize after closing, possibly with some safety margin. This could be done by measuring the time taken for these phases in a few test runs and then using those measurements to set the step counts.
    robot_adapter.close_gripper(gripper_width)
    env.step(pre_force_steps)
    print(
        f"Applied gripper close command, now applying grasp force and stepping for {post_force_steps} steps."
    )
    if hasattr(robot_adapter, "apply_grasp_force"):
        robot_adapter.apply_grasp_force(grasp_force)
        env.step(post_force_steps)
    return {
        "gripper_state": "closed",
        "pre_force_steps": pre_force_steps,
        "post_force_steps": post_force_steps,
    }
