from __future__ import annotations

from typing import Any

from ...base_env import UnisisBaseEnv

# TODO: Until stable physical grasp (contact/friction) is reliable, use
# close_gripper(..., bound_object=<name>) after grasping and
# open_gripper(..., bound_object=<name>) when releasing. Consider wiring this
# into grasp_object / high-level pick-place flows by default on Genesis.


def open_gripper(
    env: UnisisBaseEnv,
    *,
    gripper_width: float | None = None,
    bound_object: str | None = None,
) -> dict[str, Any]:
    """Open the gripper.

    ``gripper_width`` is the target fingertip opening span in meters, using the
    same convention as ``GraspCandidate.width``. ``None`` opens fully. The
    robot adapter converts this span to joint commands internally.

    When ``bound_object`` is set, any weld constraint created by a prior
    ``close_gripper`` call is removed before opening.
    """
    robot_adapter = env.require_robot_adapter()
    if bound_object is not None:
        backend_object = env.resolve_backend_entity(env.require_entity(bound_object))
        if not hasattr(robot_adapter, "unbind_object_from_gripper"):
            raise NotImplementedError(
                f"{robot_adapter.__class__.__name__} does not support bound_object."
            )
        robot_adapter.unbind_object_from_gripper(backend_object)
    robot_adapter.open_gripper(gripper_width)
    env.step(80)
    return {
        "gripper_state": "open",
        "bound_object": bound_object,
    }


def close_gripper(
    env: UnisisBaseEnv,
    grasp_force=None,
    *,
    gripper_width: float | None = None,
    bound_object: str | None = None,
) -> dict[str, Any]:
    """Close the gripper and optionally apply a sustained grasp force.

    ``gripper_width`` is the target fingertip opening span in meters, using the
    same convention as ``GraspCandidate.width``. ``None`` closes fully. The
    robot adapter converts this span to joint commands internally.

    When ``bound_object`` is set, the object is welded to the end-effector link
    after closing (Genesis ``add_weld_constraint``).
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
    if bound_object is not None:
        backend_object = env.resolve_backend_entity(env.require_entity(bound_object))
        if not hasattr(robot_adapter, "bind_object_to_gripper"):
            raise NotImplementedError(
                f"{robot_adapter.__class__.__name__} does not support bound_object."
            )
        robot_adapter.bind_object_to_gripper(backend_object)
    return {
        "gripper_state": "closed",
        "pre_force_steps": pre_force_steps,
        "post_force_steps": post_force_steps,
        "bound_object": bound_object,
    }
