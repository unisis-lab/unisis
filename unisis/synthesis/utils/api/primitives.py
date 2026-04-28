from __future__ import annotations

from typing import Any

import numpy as np

from ..base_env import UnisisBaseEnv
from ..contact import AxisToHoleContactEngine, ContactContext, ContactEngine
from ..debug import (
    build_contact_axis_debug_pose,
    build_live_contact_axis_debug_pose,
    hide_robot_target_debug_frame,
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
    candidate_to_finger_joint,
    execute_joint_path,
    grasp_center_to_hand_pose,
    measure_ee_pose_error,
    not_implemented,
    servo_to_ee_pose,
    sync_candidates_to_world,
)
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

    current_qpos = to_numpy(robot_adapter.get_current_qpos()).reshape(-1)
    open_width = float(current_qpos[-1]) if current_qpos.size >= 2 else 0.0
    attached_entity = None
    if grasped_object_name is not None:
        grasped_object = env.require_entity(grasped_object_name)
        attached_entity = env.resolve_backend_entity(grasped_object)
    path = robot_adapter.plan_to_pose(
        target_pos=target_pos,
        target_quat=target_quat,
        open_width=open_width,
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
        "open_width": open_width,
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

    current_qpos = to_numpy(robot_adapter.get_current_qpos()).reshape(-1)
    open_width = float(current_qpos[-1]) if current_qpos.size >= 2 else 0.0
    attached_entity = None
    if grasped_object_name is not None:
        grasped_object = env.require_entity(grasped_object_name)
        attached_entity = env.resolve_backend_entity(grasped_object)

    if planner == "cartesian_push":
        path = robot_adapter.cartesian_push_to_pose(
            target_pos=target_pos,
            target_quat=target_quat,
            open_width=open_width,
        )
    else:
        path = robot_adapter.plan_to_pose(
            target_pos=target_pos,
            target_quat=target_quat,
            open_width=open_width,
            attached_entity=attached_entity,
        )

    execute_joint_path(
        env,
        path,
        qpos_tol=0.1,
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
        "open_width": open_width,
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
    debug_set_object_contact_pose: bool = False,
) -> dict[str, Any]:
    if contact_mode != "axis_to_hole":
        raise NotImplementedError(
            f"move_to_contact currently only supports contact_mode='axis_to_hole', got {contact_mode!r}."
        )

    robot_adapter = env.require_robot_adapter()
    contact_kwargs = dict(contact_kwargs or {})
    ee_servo = bool(contact_kwargs.get("ee_servo", False))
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
    approach_step_size = float(contact_kwargs.get("approach_step_size", 0.005))
    if approach_step_size <= 0.0:
        raise ValueError("contact_kwargs['approach_step_size'] must be positive.")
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
            precontact_offset=min(0.5, max_approach_distance),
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
    current_qpos = to_numpy(robot_adapter.get_current_qpos()).reshape(-1)
    open_width = float(current_qpos[-1]) if current_qpos.size >= 2 else 0.0
    precontact_path = robot_adapter.plan_to_pose(
        target_pos=precontact_hand_pos,
        target_quat=precontact_hand_quat,
        open_width=open_width,
        attached_entity=env.resolve_backend_entity(grasped_object),
        num_waypoints=500,
    )
    execute_joint_path(env, precontact_path, final_steps=300)
    precontact_servo_result = None
    if ee_servo:
        precontact_servo_result = servo_to_ee_pose(
            env,
            phase="precontact",
            target_pos=precontact_hand_pos,
            target_quat=precontact_hand_quat,
            open_width=open_width,
            **ee_servo_kwargs,
        )
    precontact_error = measure_ee_pose_error(
        robot_adapter,
        target_pos=precontact_hand_pos,
        target_quat=precontact_hand_quat,
    )
    log_ee_pose_error(
        phase="precontact",
        target_pos=precontact_error["target_pos"],
        actual_pos=precontact_error["actual_pos"],
        pos_err=precontact_error["pos_err"],
        pos_err_norm=precontact_error["pos_err_norm"],
        rot_err_deg=precontact_error["rot_err_deg"],
    )
    precontact_result = {
        "path": precontact_path,
        "path_length": len(precontact_path),
        "grasped_object_name": grasped_object_name,
        "target_pos": precontact_hand_pos,
        "target_quat": precontact_hand_quat,
        "target_euler_deg": None,
        "open_width": open_width,
        "ee_servo_result": precontact_servo_result,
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
    current_qpos = to_numpy(robot_adapter.get_current_qpos()).reshape(-1)
    open_width = float(current_qpos[-1]) if current_qpos.size >= 2 else 0.0
    refined_precontact_path = robot_adapter.plan_to_pose(
        target_pos=refined_precontact_hand_pos,
        target_quat=refined_precontact_hand_quat,
        open_width=open_width,
        attached_entity=env.resolve_backend_entity(grasped_object),
        num_waypoints=80,
    )
    execute_joint_path(
        env,
        refined_precontact_path,
        qpos_tol=0.05,
    )
    precontact_refine_servo_result = None
    if ee_servo:
        precontact_refine_servo_result = servo_to_ee_pose(
            env,
            phase="precontact_refine",
            target_pos=refined_precontact_hand_pos,
            target_quat=refined_precontact_hand_quat,
            open_width=open_width,
            **ee_servo_kwargs,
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
        "path": refined_precontact_path,
        "path_length": len(refined_precontact_path),
        "grasped_object_name": grasped_object_name,
        "target_pos": refined_precontact_hand_pos,
        "target_quat": refined_precontact_hand_quat,
        "target_euler_deg": None,
        "open_width": open_width,
        "ee_servo_result": precontact_refine_servo_result,
    }
    current_object_to_hand = refined_object_to_hand

    total_approach_distance = min(
        max_approach_distance,
        float(
            np.linalg.norm(
                candidate.object_contact_pos - candidate.object_precontact_pos
            )
        ),
    )
    step_size = approach_step_size
    step_count = max(1, int(np.ceil(total_approach_distance / step_size)))
    current_qpos = to_numpy(robot_adapter.get_current_qpos()).reshape(-1)
    open_width = float(current_qpos[-1]) if current_qpos.size >= 2 else 0.0
    approach_results: list[dict[str, Any]] = []
    target_contact_detected = False
    for alpha in np.linspace(0.0, 1.0, step_count + 1)[1:]:
        # Interpolate the grasped object in task space, then map that object pose
        # back to a hand pose. Re-sample the current grasp relationship at each
        # step to compensate for small slip during the approach motion.
        object_pos = candidate.object_precontact_pos + alpha * (
            candidate.object_contact_pos - candidate.object_precontact_pos
        )
        current_object_to_hand = invert_transform(
            make_transform(grasped_object.get_pos(), grasped_object.get_quat())
        ) @ make_transform(*robot_adapter.get_ee_pose())
        hand_transform = (
            make_transform(object_pos, candidate.object_contact_quat)
            @ current_object_to_hand
        )
        hand_pos, hand_quat = pose_from_transform(hand_transform)
        step_axis_debug = build_contact_axis_debug_pose(
            candidate,
            object_pos,
            candidate.object_contact_quat,
        )
        live_axis_debug = build_live_contact_axis_debug_pose(candidate, grasped_object)
        hide_robot_target_debug_frame(env)
        update_contact_axis_debug_frames(
            env,
            object_axis_pos=(None if step_axis_debug is None else step_axis_debug[0]),
            object_axis_dir=(None if step_axis_debug is None else step_axis_debug[1]),
            live_object_axis_pos=(
                None if live_axis_debug is None else live_axis_debug[0]
            ),
            live_object_axis_dir=(
                None if live_axis_debug is None else live_axis_debug[1]
            ),
        )
        path = robot_adapter.cartesian_push_to_pose(
            target_pos=hand_pos,
            target_quat=hand_quat,
            open_width=open_width,
        )
        execute_joint_path(env, path, qpos_tol=0.1, steps=3, final_steps=0)
        approach_servo_result = None
        if ee_servo:
            approach_servo_result = servo_to_ee_pose(
                env,
                phase=f"approach step {len(approach_results) + 1}/{step_count}",
                target_pos=hand_pos,
                target_quat=hand_quat,
                open_width=open_width,
                **ee_servo_kwargs,
            )
        approach_error = measure_ee_pose_error(
            robot_adapter,
            target_pos=hand_pos,
            target_quat=hand_quat,
        )
        log_ee_pose_error(
            phase="approach",
            target_pos=approach_error["target_pos"],
            actual_pos=approach_error["actual_pos"],
            pos_err=approach_error["pos_err"],
            pos_err_norm=approach_error["pos_err_norm"],
            rot_err_deg=approach_error["rot_err_deg"],
            step_index=len(approach_results) + 1,
            step_count=step_count,
            alpha=float(alpha),
        )
        step_target_contact = is_in_contact(
            env,
            grasped_object_name,
            target_object_name,
        )
        target_contact_detected = target_contact_detected or step_target_contact
        approach_results.append(
            {
                "path": path,
                "path_length": len(path),
                "target_pos": hand_pos,
                "target_quat": hand_quat,
                "open_width": open_width,
                "target_contact_detected": step_target_contact,
                "ee_servo_result": approach_servo_result,
            }
        )
        if step_target_contact:
            break

    return {
        "candidate": candidate,
        "contact_mode": contact_mode,
        "precontact_result": precontact_result,
        "precontact_refine_result": precontact_refine_result,
        "approach_results": approach_results,
        "approach_steps": len(approach_results),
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

    hand_to_grasp_center_local = robot_adapter.get_hand_to_grasp_center_local()
    gripper_open_width = robot_adapter.get_default_open_width()
    grasp_budget = robot_adapter.get_grasp_budget()
    target_pos = to_numpy(target_object.get_pos()).reshape(-1)
    target_quat = to_numpy(target_object.get_quat()).reshape(-1)
    grasp_kwargs = dict(grasp_kwargs or {})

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
    hand_grasp_pos, hand_grasp_quat = grasp_center_to_hand_pose(
        candidate.pos,
        candidate.rot,
        hand_to_grasp_center_local,
    )
    hand_pregrasp_pos, hand_pregrasp_quat = grasp_center_to_hand_pose(
        candidate.pregrasp_pos,
        candidate.rot,
        hand_to_grasp_center_local,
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
    grasp_width = candidate_to_finger_joint(candidate.width)
    # TODO: Revisit the grasp opening strategy for very small objects such as
    # screws. The current width mapping and open-width policy are tuned for
    # larger objects and can leave the gripper too open before closing, which
    # makes thin-object grasps unstable.
    open_width = max(gripper_open_width, grasp_width)

    robot_adapter.open_gripper(open_width)
    pregrasp_path = robot_adapter.plan_to_pose(
        target_pos=hand_pregrasp_pos,
        target_quat=hand_pregrasp_quat,
        open_width=open_width,
        num_waypoints=300,
    )
    execute_joint_path(env, pregrasp_path)
    grasp_path = robot_adapter.cartesian_push_to_pose(
        target_pos=hand_grasp_pos,
        target_quat=hand_grasp_quat,
        open_width=open_width,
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
    execute_joint_path(env, grasp_path, qpos_tol=0.2, steps=2)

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
        "gripper_width": open_width,
    }


def grasp_object_link(env: UnisisBaseEnv, object_name: str, link_name: str) -> Any:
    not_implemented("grasp_object_link")


def open_gripper(env: UnisisBaseEnv) -> dict[str, Any]:
    robot_adapter = env.require_robot_adapter()
    target_width = robot_adapter.get_default_open_width()
    robot_adapter.open_gripper(target_width)
    env.step(80)
    return {"open_width": target_width}


def close_gripper(env: UnisisBaseEnv, grasp_force=None) -> dict[str, Any]:
    robot_adapter = env.require_robot_adapter()
    pre_force_steps = 500
    post_force_steps = 40

    robot_adapter.close_gripper()
    env.step(pre_force_steps)
    robot_adapter.apply_grasp_force(grasp_force)
    env.step(post_force_steps)
    return {
        "open_width": 0.0,
        "pre_force_steps": pre_force_steps,
        "post_force_steps": post_force_steps,
    }
