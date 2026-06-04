from __future__ import annotations

from typing import Any

from ...base_env import UnisisBaseEnv
from ...debug import (
    build_contact_axis_debug_pose,
    log_ee_pose_error,
    update_contact_axis_debug_frames,
    update_grasp_debug_frames,
)
from ...engines.contact import AxisToHoleContactEngine, ContactContext, ContactEngine
from ...engines.grasp.geometry import (
    extract_entity_trimesh,
    invert_transform,
    make_transform,
    pose_from_transform,
    to_numpy,
)
from ..common import measure_ee_pose_error
from ..control import execute_joint_path, servo_to_ee_pose
from ..queries import is_in_contact

__all__ = ["move_to_contact"]


def move_to_contact(
    env: UnisisBaseEnv,
    grasped_object_name: str,
    target_object_name: str,
    target_link_name: str | None = None,
    contact_mode: str = "axis_to_hole",
    max_approach_distance: float = 0.5,
    grasped_shape_engine: dict[str, dict[str, Any]] | None = None,
    target_shape_engine: dict[str, dict[str, Any]] | None = None,
    contact_kwargs: dict[str, Any] | None = None,
    ee_servo: int = 1,
    debug_set_object_contact_pose: bool = False,
) -> dict[str, Any]:
    if contact_mode != "axis_to_hole":
        raise NotImplementedError(
            f"move_to_contact currently only supports contact_mode='axis_to_hole', got {contact_mode!r}."
        )

    robot_adapter = env.require_robot_adapter()
    contact_kwargs = dict(contact_kwargs or {})
    ee_servo_rounds = int(ee_servo)
    if ee_servo_rounds < 0:
        raise ValueError("ee_servo must be non-negative.")
    ee_servo_kwargs = {
        "pos_tol": float(contact_kwargs.get("ee_pos_tol", 0.0015)),
        "rot_tol_deg": float(contact_kwargs.get("ee_rot_tol_deg", 1.5)),
        "max_iters": int(contact_kwargs.get("ee_servo_iters", 4)),
        "correction_gain": float(contact_kwargs.get("ee_servo_gain", 1.0)),
        "correction_limit": float(
            contact_kwargs.get("ee_servo_correction_limit", 0.02)
        ),
        "settle_steps": int(contact_kwargs.get("ee_servo_settle_steps", 8)),
    }
    approach_step_size = float(contact_kwargs.get("approach_step_size", 0.001))
    if approach_step_size <= 0.0:
        raise ValueError("contact_kwargs['approach_step_size'] must be positive.")
    precontact_num_waypoints = int(contact_kwargs.get("num_waypoints", 100))
    if precontact_num_waypoints < 2:
        raise ValueError("contact_kwargs['num_waypoints'] must be at least 2.")
    precontact_offset = float(
        contact_kwargs.get("precontact_offset", min(0.5, max_approach_distance))
    )
    if precontact_offset <= 0.0:
        raise ValueError("contact_kwargs['precontact_offset'] must be positive.")
    grasped_object = env.require_entity(grasped_object_name)
    target_object = env.require_entity(target_object_name)
    grasped_mesh_entity = grasped_object
    target_mesh_entity = target_object
    target_mesh_pos = target_object.get_pos()
    target_mesh_quat = target_object.get_quat()
    if target_link_name is not None:
        if not hasattr(target_object, "get_link"):
            raise ValueError(
                f"Target object {target_object_name!r} does not support link lookup."
            )
        target_mesh_entity = target_object.get_link(target_link_name)
        if target_mesh_entity is None:
            raise ValueError(
                f"Link {target_link_name!r} was not found on target object {target_object_name!r}."
            )
        if hasattr(target_mesh_entity, "get_pos"):
            target_mesh_pos = target_mesh_entity.get_pos()
        if hasattr(target_mesh_entity, "get_quat"):
            target_mesh_quat = target_mesh_entity.get_quat()

    grasped_mesh = extract_entity_trimesh(grasped_mesh_entity, prefer_visual=True)
    target_mesh = extract_entity_trimesh(target_mesh_entity, prefer_visual=True)
    contact_engine = ContactEngine([AxisToHoleContactEngine()])
    candidates = contact_engine.run(
        grasped_mesh,
        target_mesh,
        ContactContext(
            contact_mode=contact_mode,
            budget=1,
            precontact_offset=precontact_offset,
            max_approach_distance=max_approach_distance,
            grasped_object_pos=to_numpy(grasped_object.get_pos()).reshape(-1),
            grasped_object_quat_wxyz=to_numpy(grasped_object.get_quat()).reshape(-1),
            target_object_pos=to_numpy(target_mesh_pos).reshape(-1),
            target_object_quat_wxyz=to_numpy(target_mesh_quat).reshape(-1),
            metadata={
                "contact_kwargs": contact_kwargs,
                "grasped_shape_engine": grasped_shape_engine,
                "target_shape_engine": target_shape_engine,
            },
        ),
    )
    if not candidates:
        raise RuntimeError(
            f"No contact candidates generated for {grasped_object_name!r} -> {target_object_name!r}."
        )

    candidate = candidates[0]
    contact_axis_debug = build_contact_axis_debug_pose(
        candidate,
        candidate.object_contact_pos,
        candidate.object_contact_quat,
    )
    update_grasp_debug_frames(
        env,
        grasp_pos=candidate.object_contact_pos,
        grasp_quat=candidate.object_contact_quat,
        pregrasp_pos=candidate.object_precontact_pos,
        pregrasp_quat=candidate.object_precontact_quat,
    )
    update_contact_axis_debug_frames(
        env,
        object_axis_pos=(None if contact_axis_debug is None else contact_axis_debug[0]),
        object_axis_dir=(None if contact_axis_debug is None else contact_axis_debug[1]),
    )
    env.step()

    if debug_set_object_contact_pose:
        for _ in range(500):
            grasped_object.set_position(candidate.object_contact_pos.tolist())
            grasped_object.set_rotation(candidate.object_contact_quat.tolist())
            env.step()
        return {
            "candidate": candidate,
            "contact_mode": contact_mode,
            "grasped_object_name": grasped_object_name,
            "target_object_name": target_object_name,
            "target_link_name": target_link_name,
            "grasped_shape_engine": grasped_shape_engine,
            "target_shape_engine": target_shape_engine,
            "contact_kwargs": contact_kwargs,
            "debug_set_object_contact_pose": True,
        }

    # Capture the current rigid grasp relationship as an object-to-hand
    # transform. The later hand targets are derived by keeping this relative
    # transform fixed while moving the grasped object toward the contact poses.
    current_object_to_hand = invert_transform(
        make_transform(grasped_object.get_pos(), grasped_object.get_quat())
    ) @ make_transform(*robot_adapter.get_ee_pose())
    # Convert the object-level pre-contact pose into the corresponding hand pose
    # by re-applying the current grasp transform.
    precontact_hand_transform = (
        make_transform(
            candidate.object_precontact_pos,
            candidate.object_precontact_quat,
        )
        @ current_object_to_hand
    )
    precontact_hand_pos, precontact_hand_quat = pose_from_transform(
        precontact_hand_transform
    )
    precontact_axis_debug = build_contact_axis_debug_pose(
        candidate,
        candidate.object_precontact_pos,
        candidate.object_precontact_quat,
    )

    update_grasp_debug_frames(
        env,
        robot_target_pos=precontact_hand_pos,
        robot_target_quat=precontact_hand_quat,
    )
    update_contact_axis_debug_frames(
        env,
        object_axis_pos=(
            None if precontact_axis_debug is None else precontact_axis_debug[0]
        ),
        object_axis_dir=(
            None if precontact_axis_debug is None else precontact_axis_debug[1]
        ),
    )
    env.step()
    precontact_path = robot_adapter.plan_to_pose(
        target_pos=precontact_hand_pos,
        target_quat=precontact_hand_quat,
        open_width=0.0,
        # attached_entity=env.resolve_backend_entity(grasped_object), # TODO: support attached_entity link in plan_to_pose for better collision checking
        num_waypoints=precontact_num_waypoints,
    )
    execute_joint_path(env, precontact_path, final_hold_ms=100)
    precontact_result = {
        "path": precontact_path,
        "path_length": len(precontact_path),
        "grasped_object_name": grasped_object_name,
        "target_pos": precontact_hand_pos,
        "target_quat": precontact_hand_quat,
        "target_euler_deg": None,
        "gripper_state": "unchanged",
    }

    # Re-sample the grasp relationship after the first pre-contact move to
    # compensate for small object slip before the final insertion motion.
    refined_object_to_hand = invert_transform(
        make_transform(grasped_object.get_pos(), grasped_object.get_quat())
    ) @ make_transform(*robot_adapter.get_ee_pose())
    refined_precontact_hand_transform = (
        make_transform(
            candidate.object_precontact_pos,
            candidate.object_precontact_quat,
        )
        @ refined_object_to_hand
    )
    refined_precontact_hand_pos, refined_precontact_hand_quat = pose_from_transform(
        refined_precontact_hand_transform
    )
    refined_precontact_axis_debug = build_contact_axis_debug_pose(
        candidate,
        candidate.object_precontact_pos,
        candidate.object_precontact_quat,
    )

    update_grasp_debug_frames(
        env,
        robot_target_pos=refined_precontact_hand_pos,
        robot_target_quat=refined_precontact_hand_quat,
    )
    update_contact_axis_debug_frames(
        env,
        object_axis_pos=(
            None
            if refined_precontact_axis_debug is None
            else refined_precontact_axis_debug[0]
        ),
        object_axis_dir=(
            None
            if refined_precontact_axis_debug is None
            else refined_precontact_axis_debug[1]
        ),
    )
    env.step()
    precontact_refine_servo_results: list[dict[str, Any]] = []
    for servo_round in range(ee_servo_rounds):
        precontact_refine_servo_results.append(
            servo_to_ee_pose(
                env,
                phase=f"precontact_refine[{servo_round + 1}/{ee_servo_rounds}]",
                target_pos=refined_precontact_hand_pos,
                target_quat=refined_precontact_hand_quat,
                open_width=0.0,
                **ee_servo_kwargs,
            )
        )
    precontact_refine_error = measure_ee_pose_error(
        robot_adapter,
        target_pos=refined_precontact_hand_pos,
        target_quat=refined_precontact_hand_quat,
    )
    log_ee_pose_error(
        phase="precontact_refine",
        target_pos=precontact_refine_error["target_pos"],
        actual_pos=precontact_refine_error["actual_pos"],
        pos_err=precontact_refine_error["pos_err"],
        pos_err_norm=precontact_refine_error["pos_err_norm"],
        rot_err_deg=precontact_refine_error["rot_err_deg"],
    )
    precontact_refine_result = {
        # "path": refined_precontact_path,
        # "path_length": len(refined_precontact_path),
        "grasped_object_name": grasped_object_name,
        "target_pos": refined_precontact_hand_pos,
        "target_quat": refined_precontact_hand_quat,
        "target_euler_deg": None,
        "gripper_state": "unchanged",
        "ee_servo_rounds": ee_servo_rounds,
        "ee_servo_results": precontact_refine_servo_results,
        "ee_servo_result": (
            precontact_refine_servo_results[-1]
            if precontact_refine_servo_results
            else None
        ),
    }
    current_object_to_hand = refined_object_to_hand

    contact_hand_transform = (
        make_transform(candidate.object_contact_pos, candidate.object_contact_quat)
        @ current_object_to_hand
    )
    contact_hand_pos, contact_hand_quat = pose_from_transform(contact_hand_transform)
    approach_path = robot_adapter.cartesian_push_to_pose(
        target_pos=contact_hand_pos,
        target_quat=contact_hand_quat,
        open_width=0.0,
        step_size=approach_step_size,
        pos_tol=1.0e-4,
        rot_tol=1.0e-3,
    )
    step_count = len(approach_path)

    def has_target_contact() -> bool:
        return is_in_contact(
            env,
            grasped_object_name,
            target_object_name,
        )

    approach_execution = execute_joint_path(
        env,
        approach_path,
        final_hold_ms=0,
        stop_condition=has_target_contact,
        control_mode="position_velocity",
    )
    target_contact_detected = bool(
        approach_execution["stopped"] or has_target_contact()
    )
    completed_approach_steps = int(approach_execution["completed_waypoints"])
    alpha = float(completed_approach_steps / max(1, step_count))
    object_pos = candidate.object_precontact_pos + alpha * (
        candidate.object_contact_pos - candidate.object_precontact_pos
    )
    hand_transform = (
        make_transform(object_pos, candidate.object_contact_quat)
        @ current_object_to_hand
    )
    hand_pos, hand_quat = pose_from_transform(hand_transform)
    approach_results = [
        {
            "path": approach_path[:completed_approach_steps],
            "path_length": completed_approach_steps,
            "target_pos": hand_pos,
            "commanded_target_pos": hand_pos,
            "target_quat": hand_quat,
            "gripper_state": "unchanged",
            "target_contact_detected": target_contact_detected,
            "execution": approach_execution,
        }
    ]

    return {
        "candidate": candidate,
        "contact_mode": contact_mode,
        "precontact_result": precontact_result,
        "precontact_refine_result": precontact_refine_result,
        "approach_results": approach_results,
        "approach_steps": completed_approach_steps,
        "target_contact_detected": target_contact_detected,
        "grasped_object_name": grasped_object_name,
        "target_object_name": target_object_name,
        "target_link_name": target_link_name,
        "grasped_shape_engine": grasped_shape_engine,
        "target_shape_engine": target_shape_engine,
        "contact_kwargs": contact_kwargs,
    }
