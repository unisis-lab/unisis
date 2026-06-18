from __future__ import annotations

from typing import Any

from ...base_env import UnisisBaseEnv

__all__ = ["close_gripper", "open_gripper"]

# TODO: Until stable physical grasp (contact/friction) is reliable, production
# pick-place flows should use friction-only close/open without bound_object.
# bound_object enables Genesis weld grasp for local testing/debug only; do not
# rely on it in demos or task flows unless explicitly debugging grasp stability.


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

    ``bound_object`` is for test/debug weld grasp only. Normal flows should pass
    ``bound_object=None`` and release objects via friction/contact physics.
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
    settle_steps = int(getattr(env.config, "gripper_open_settle_steps", 80))
    env.step(max(1, settle_steps))
    return {
        "gripper_state": "open",
        "bound_object": bound_object,
    }


def close_gripper(
    env: UnisisBaseEnv,
    grasp_force=None,
    *,
    pre_force_steps: int | None = None,
    post_force_steps: int | None = None,
    gripper_width: float | None = None,
    bound_object: str | None = None,
) -> dict[str, Any]:
    """Close the gripper and optionally apply a sustained grasp force.

    ``gripper_width`` is the target fingertip opening span in meters, using the
    same convention as ``GraspCandidate.width``. ``None`` closes fully. The
    robot adapter converts this span to joint commands internally.

    When ``bound_object`` is set, the object is welded to the end-effector link
    after closing (Genesis ``add_weld_constraint``).

    ``bound_object`` is for test/debug weld grasp only. Normal flows should pass
    ``bound_object=None`` and rely on gripper force plus contact friction.
    """
    robot_adapter = env.require_robot_adapter()
    # TODO: Automatically determine the number of pre/post force steps based on the expected time to complete the gripper close action and the expected time for forces to stabilize after closing, possibly with some safety margin. This could be done by measuring the time taken for these phases in a few test runs and then using those measurements to set the step counts.
    pre_steps = int(
        pre_force_steps
        if pre_force_steps is not None
        else env.config.gripper_pre_force_steps
    )
    post_steps = int(
        post_force_steps
        if post_force_steps is not None
        else env.config.gripper_post_force_steps
    )
    robot_adapter.close_gripper(gripper_width)
    env.step(max(1, pre_steps))
    if hasattr(robot_adapter, "apply_grasp_force"):
        robot_adapter.apply_grasp_force(grasp_force)
        env.step(max(1, post_steps))
    sustain_steps = int(getattr(env.config, "gripper_sustain_closed_steps", 400))
    for _ in range(max(0, sustain_steps)):
        robot_adapter.close_gripper(gripper_width)
        if hasattr(robot_adapter, "apply_grasp_force"):
            robot_adapter.apply_grasp_force(grasp_force)
        env.step(1)
    if bound_object is not None:
        backend_object = env.resolve_backend_entity(env.require_entity(bound_object))
        if not hasattr(robot_adapter, "bind_object_to_gripper"):
            raise NotImplementedError(
                f"{robot_adapter.__class__.__name__} does not support bound_object."
            )
        robot_adapter.bind_object_to_gripper(backend_object)
    return {
        "gripper_state": "closed",
        "pre_force_steps": pre_steps,
        "post_force_steps": post_steps,
        "sustain_closed_steps": sustain_steps,
        "bound_object": bound_object,
    }
