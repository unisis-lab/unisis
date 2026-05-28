from __future__ import annotations

from typing import Any

import numpy as np

from ..base_env import UnisisBaseEnv
from ..contact import AxisToHoleContactEngine, ContactContext, ContactEngine
from ..debug import (
    build_contact_axis_debug_pose,
    log_ee_pose_error,
    update_contact_axis_debug_frames,
    update_grasp_debug_frames,
)
from ..grasp import (
    CenterUpGraspEngine,
    OBBGraspEngine,
    SurfaceSamplingGraspEngine,
    WorldCenterUpGraspEngine,
)
from ..grasp.base import BaseGraspEngine, GraspEngine
from ..grasp.geometry import (
    euler_deg_to_quat_wxyz,
    extract_entity_trimesh,
    invert_transform,
    make_transform,
    pose_from_transform,
    quat_to_rotmat_wxyz,
    rotmat_to_quat_wxyz,
    to_numpy,
)
from ..grasp.models import GraspContext
from .common import (
    measure_ee_pose_error,
    not_implemented,
    sync_candidates_to_world,
)
from .control import execute_joint_path, servo_to_ee_pose
from .scene_queries import is_in_contact


def move_to_pose(
    env: UnisisBaseEnv,
    position: Any | None = None,
    orientation: Any | None = None,
    grasped_object_name: str | None = None,
) -> dict[str, Any]:
    robot_adapter = env.require_robot_adapter()
    current_pos, current_quat = robot_adapter.get_ee_pose()
    target_pos = (
        current_pos.copy() if position is None else to_numpy(position).reshape(-1)
    )
    if orientation is None:
        target_quat = current_quat.copy()
        target_euler_deg = None
    else:
        orientation_arr = to_numpy(orientation).reshape(-1)
        if orientation_arr.shape == (3,):
            target_euler_deg = orientation_arr
            target_quat = euler_deg_to_quat_wxyz(target_euler_deg)
        elif orientation_arr.shape == (4,):
            target_euler_deg = None
            target_quat = orientation_arr
        else:
            raise ValueError(
                "move_to_pose expects orientation to have shape (3,) for Euler XYZ degrees or (4,) for a WXYZ quaternion."
            )
    if target_pos.shape != (3,):
        raise ValueError("move_to_pose expects position to have shape (3,).")
    if target_quat.shape != (4,):
        raise ValueError("move_to_pose expects a target quaternion with shape (4,).")

    update_grasp_debug_frames(
        env,
        robot_target_pos=target_pos,
        robot_target_quat=target_quat,
    )
    env.step()

    attached_entity = None
    if grasped_object_name is not None:
        grasped_object = env.require_entity(grasped_object_name)
        attached_entity = env.resolve_backend_entity(grasped_object)
    path = robot_adapter.plan_to_pose(
        target_pos=target_pos,
        target_quat=target_quat,
        open_width=0.0,
        attached_entity=attached_entity,
    )
    # env.step(1)
    execute_joint_path(env, path)

    return {
        "path": path,
        "path_length": len(path),
        "grasped_object_name": grasped_object_name,
        "target_pos": target_pos,
        "target_quat": target_quat,
        "target_euler_deg": target_euler_deg,
        "gripper_state": "unchanged",
    }


def move_relative_pose(
    env: UnisisBaseEnv,
    position: Any | None = None,
    orientation: Any | None = None,
    *,
    frame: str = "world",
    planner: str = "cartesian_push",
    grasped_object_name: str | None = None,
) -> dict[str, Any]:
    robot_adapter = env.require_robot_adapter()
    current_pos, current_quat = robot_adapter.get_ee_pose()
    current_rot = quat_to_rotmat_wxyz(current_quat)

    frame = frame.lower()
    if frame not in {"world", "hand"}:
        raise ValueError("move_relative_pose expects frame to be 'world' or 'hand'.")

    planner = planner.lower()
    if planner not in {"cartesian_push", "plan"}:
        raise ValueError(
            "move_relative_pose expects planner to be 'cartesian_push' or 'plan'."
        )

    delta_pos = (
        np.zeros(3, dtype=np.float64)
        if position is None
        else to_numpy(position).reshape(-1)
    )
    if delta_pos.shape != (3,):
        raise ValueError("move_relative_pose expects position to have shape (3,).")

    if orientation is None:
        delta_rot = np.eye(3, dtype=np.float64)
        delta_orientation = None
    else:
        delta_orientation = to_numpy(orientation).reshape(-1)
        if delta_orientation.shape == (3,):
            delta_rot = quat_to_rotmat_wxyz(euler_deg_to_quat_wxyz(delta_orientation))
        elif delta_orientation.shape == (4,):
            delta_rot = quat_to_rotmat_wxyz(delta_orientation)
        else:
            raise ValueError(
                "move_relative_pose expects orientation to have shape (3,) for Euler XYZ degrees or (4,) for a WXYZ quaternion."
            )

    if frame == "world":
        target_pos = current_pos + delta_pos
        target_rot = delta_rot @ current_rot
    else:
        target_pos = current_pos + current_rot @ delta_pos
        target_rot = current_rot @ delta_rot
    target_quat = rotmat_to_quat_wxyz(target_rot)

    update_grasp_debug_frames(
        env,
        robot_target_pos=target_pos,
        robot_target_quat=target_quat,
    )
    env.step()

    attached_entity = None
    if grasped_object_name is not None:
        grasped_object = env.require_entity(grasped_object_name)
        attached_entity = env.resolve_backend_entity(grasped_object)

    if planner == "cartesian_push":
        path = robot_adapter.cartesian_push_to_pose(
            target_pos=target_pos,
            target_quat=target_quat,
            open_width=0.0,
            step_size=0.002,
        )
        control_mode = "position_velocity"
    else:
        path = robot_adapter.plan_to_pose(
            target_pos=target_pos,
            target_quat=target_quat,
            open_width=0.0,
            attached_entity=attached_entity,
        )
        control_mode = "position"

    execute_joint_path(
        env,
        path,
        control_mode=control_mode,
    )

    return {
        "path": path,
        "path_length": len(path),
        "frame": frame,
        "planner": planner,
        "grasped_object_name": grasped_object_name,
        "delta_pos": delta_pos,
        "delta_orientation": delta_orientation,
        "target_pos": target_pos,
        "target_quat": target_quat,
        "gripper_state": "unchanged",
    }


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
    approach_step_size = float(contact_kwargs.get("approach_step_size", 0.0025))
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
            target_object_pos=to_numpy(target_object.get_pos()).reshape(-1),
            target_object_quat_wxyz=to_numpy(target_object.get_quat()).reshape(-1),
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
        attached_entity=env.resolve_backend_entity(grasped_object),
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


def grasp_object(
    env: UnisisBaseEnv,
    name: str,
    grasp_kwargs: dict[str, Any] | None = None,
) -> Any:
    robot_adapter = env.require_robot_adapter()
    target_object = env.require_entity(name)
    scene = env.sim.get_scene()
    if scene is None:
        raise RuntimeError("Scene is not available. Call env.create_scene() first.")

    try:
        robot_adapter.get_ee_pose()
    except Exception:
        raise ValueError(
            f"End-effector link '{robot_adapter.get_ee_link_name()}' not found."
        )

    grasp_budget = robot_adapter.get_grasp_budget()
    target_pos = to_numpy(target_object.get_pos()).reshape(-1)
    target_quat = to_numpy(target_object.get_quat()).reshape(-1)
    grasp_kwargs = dict(grasp_kwargs or {})
    pregrasp_num_waypoints = int(grasp_kwargs.get("num_waypoints", 100))

    # TODO: The current grasp API mixes shared GraspContext fields at the top
    # level with engine-constructor args nested under `grasp_engine`. This works
    # for now, but the shape is awkward. Revisit this and introduce a cleaner
    # grasp config structure so callers do not need to know which parameters
    # belong to context vs. engine construction.
    object_mesh_local = extract_entity_trimesh(target_object, prefer_visual=True)
    engine_specs = grasp_kwargs.get("grasp_engine")
    if engine_specs is None:
        engine_specs = {"world_center_up": {}}
    if not isinstance(engine_specs, dict) or not engine_specs:
        raise ValueError(
            "grasp_kwargs['grasp_engine'] must be a non-empty mapping from engine name to engine parameters."
        )
    if len(engine_specs) != 1:
        raise ValueError(
            "grasp_kwargs['grasp_engine'] currently supports exactly one engine entry."
        )

    engine_name, engine_params = next(iter(engine_specs.items()))
    if engine_params is None:
        engine_params = {}
    if not isinstance(engine_params, dict):
        raise ValueError(
            "grasp_kwargs['grasp_engine'][engine_name] must be a mapping of engine-specific parameters."
        )

    engine_name = str(engine_name)
    engine_factory = {
        "obb": OBBGraspEngine,
        "surface_sampling": SurfaceSamplingGraspEngine,
        "center_up": CenterUpGraspEngine,
        "world_center_up": WorldCenterUpGraspEngine,
    }.get(engine_name)
    if engine_factory is None:
        raise ValueError(f"Unsupported grasp engine {engine_name!r}.")

    engines: list[BaseGraspEngine] = [engine_factory(**engine_params)]
    grasp_engine = GraspEngine(engines)
    use_world_frame = any(
        isinstance(engine, WorldCenterUpGraspEngine) for engine in engines
    )
    context_kwargs = dict(grasp_kwargs)
    context_kwargs.pop("grasp_engine", None)
    context_kwargs.pop("num_waypoints", None)
    candidates = grasp_engine.run(
        object_mesh_local,
        GraspContext(
            budget=int(context_kwargs.pop("budget", grasp_budget)),
            object_pos=target_pos if use_world_frame else np.zeros(3, dtype=np.float64),
            object_quat_wxyz=target_quat
            if use_world_frame
            else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            pregrasp_offset=float(context_kwargs.pop("pregrasp_offset", 0.08)),
            width_clearance=float(context_kwargs.pop("width_clearance", 0.01)),
            max_gripper_width=float(context_kwargs.pop("max_gripper_width", 0.078)),
            min_gripper_width=float(context_kwargs.pop("min_gripper_width", 0.005)),
            obb_surface_offset=float(context_kwargs.pop("obb_surface_offset", 0.012)),
            surface_sample_count=int(context_kwargs.pop("surface_sample_count", 200)),
            surface_candidate_count=int(
                context_kwargs.pop("surface_candidate_count", 64)
            ),
            surface_fixed_width=float(context_kwargs.pop("surface_fixed_width", 0.055)),
            surface_inset=float(context_kwargs.pop("surface_inset", 0.008)),
            world_top_inset=(
                None
                if context_kwargs.get("world_top_inset") is None
                else float(context_kwargs.pop("world_top_inset"))
            ),
            random_seed=int(context_kwargs.pop("random_seed", 0)),
            dedup_pos_tol=float(context_kwargs.pop("dedup_pos_tol", 0.008)),
            dedup_rot_tol_deg=float(context_kwargs.pop("dedup_rot_tol_deg", 12.0)),
            dedup_width_tol=float(context_kwargs.pop("dedup_width_tol", 0.006)),
            metadata=context_kwargs,
        ),
    )
    if not candidates:
        raise RuntimeError(f"No grasp candidates generated for '{name}'.")

    world_candidates = sync_candidates_to_world(candidates, target_object)
    candidate = world_candidates[0]
    hand_grasp_pos, hand_grasp_quat = robot_adapter.grasp_center_to_hand_pose(
        candidate.pos,
        candidate.rot,
    )
    hand_pregrasp_pos, hand_pregrasp_quat = robot_adapter.grasp_center_to_hand_pose(
        candidate.pregrasp_pos,
        candidate.rot,
    )
    update_grasp_debug_frames(
        env,
        grasp_pos=candidate.pos,
        grasp_quat=candidate.rot,
        pregrasp_pos=candidate.pregrasp_pos,
        pregrasp_quat=candidate.rot,
        robot_target_pos=hand_pregrasp_pos,
        robot_target_quat=hand_pregrasp_quat,
    )
    env.step()
    robot_adapter.open_gripper()
    pregrasp_path = robot_adapter.plan_to_pose(
        target_pos=hand_pregrasp_pos,
        target_quat=hand_pregrasp_quat,
        open_width=0.0,
        num_waypoints=pregrasp_num_waypoints,  # TODO:根据距离和速度自动计算步数，按照目标更新频率计算
    )
    execute_joint_path(env, pregrasp_path)
    grasp_path = robot_adapter.cartesian_push_to_pose(
        target_pos=hand_grasp_pos,
        target_quat=hand_grasp_quat,
        open_width=0.0,
        step_size=0.002,
    )
    update_grasp_debug_frames(
        env,
        grasp_pos=candidate.pos,
        grasp_quat=candidate.rot,
        pregrasp_pos=candidate.pregrasp_pos,
        pregrasp_quat=candidate.rot,
        robot_target_pos=hand_grasp_pos,
        robot_target_quat=hand_grasp_quat,
    )
    execute_joint_path(env, grasp_path, control_mode="position_velocity")

    return {
        "candidate": candidate,
        "grasp_engine": engine_name,
        "grasp_kwargs": grasp_kwargs,
        "pregrasp_path": pregrasp_path,
        "grasp_path": grasp_path,
        "pregrasp_pos": hand_pregrasp_pos,
        "pregrasp_quat": hand_pregrasp_quat,
        "grasp_pos": hand_grasp_pos,
        "grasp_quat": hand_grasp_quat,
        "gripper_state": "open",
    }


def grasp_object_link(env: UnisisBaseEnv, object_name: str, link_name: str) -> Any:
    not_implemented("grasp_object_link")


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
