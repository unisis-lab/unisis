from __future__ import annotations

from typing import Any, Literal

import numpy as np

from ...debug import update_grasp_debug_frames
from ...engines.articulation import (
    ArticulationContext,
    HingeExecuteEngine,
    PushApproachEngine,
    PushExecuteEngine,
)
from ...engines.articulation.base import BaseApproachEngine, BaseExecuteEngine
from ...engines.articulation.geometry import (
    rotate_point_about_axis,
    rotation_matrix_about_axis,
)
from ...engines.grasp.geometry import quat_to_rotmat_wxyz, rotmat_to_quat_wxyz
from ...env.base_env import UnisisBaseEnv
from ..control import execute_joint_path

__all__ = ["approach_articulation", "execute_articulation"]

_TOP_LEVEL_KEYS = {"articulation_context", "articulation_engine"}
_CONTEXT_KEYS = {"budget", "num_waypoints", "gripper_width"}

_APPROACH_ENGINE_FACTORIES: dict[str, type[BaseApproachEngine]] = {
    "push": PushApproachEngine,
}
_EXECUTE_ENGINE_FACTORIES: dict[str, type[BaseExecuteEngine]] = {
    "hinge": HingeExecuteEngine,
    "push": PushExecuteEngine,
}


def _raise_unknown_keys(path: str, payload: dict[str, Any], allowed: set[str]) -> None:
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ValueError(
            f"Unknown keys under {path}: {unknown}. Allowed keys: {sorted(allowed)}."
        )


def _resolve_link_mesh_entity(entity: Any, object_name: str, link_name: str) -> Any:
    if not hasattr(entity, "get_link"):
        raise ValueError(f"Target object {object_name!r} does not support link lookup.")
    target_link = entity.get_link(link_name)
    if target_link is None:
        available = [
            str(link.get("name"))
            for link in entity.get_links()
            if link.get("name") is not None
        ]
        raise ValueError(
            f"Link {link_name!r} was not found on target object {object_name!r}. "
            f"Available links: {available}"
        )
    required_attrs = ("get_pos", "get_quat")
    missing_attrs = [attr for attr in required_attrs if not hasattr(target_link, attr)]
    if missing_attrs:
        raise ValueError(
            f"Link {object_name!r}.{link_name!r} does not expose {missing_attrs} "
            "required for articulation planning in this backend."
        )
    return target_link


def _require_link_name(
    env: UnisisBaseEnv, target: str, link: str | None
) -> tuple[Any, str, Any]:
    entity = env.require_entity(target)
    if link is None:
        available = [
            str(item.get("name"))
            for item in entity.get_links()
            if item.get("name") is not None
        ]
        raise ValueError(
            f"link is required for approach_articulation/execute_articulation on {target!r}. "
            f"Available links: {available}"
        )
    link_mesh_entity = _resolve_link_mesh_entity(entity, target, link)
    return entity, link, link_mesh_entity


def _parse_engine_config(
    engine_name: str,
    engine_config_raw: Any,
    *,
    engine_factory: type,
) -> tuple[Any, dict[str, Any]]:
    if engine_config_raw is None:
        engine_config_raw = {}
    if not isinstance(engine_config_raw, dict):
        raise ValueError(
            f"articulation_kwargs['articulation_engine'][{engine_name!r}] must be a mapping."
        )
    _raise_unknown_keys(
        f"articulation_kwargs.articulation_engine.{engine_name}",
        engine_config_raw,
        {"init", "context"},
    )
    engine_init = engine_config_raw.get("init", {})
    engine_context = engine_config_raw.get("context", {})
    if engine_init is None:
        engine_init = {}
    if engine_context is None:
        engine_context = {}
    if not isinstance(engine_init, dict):
        raise ValueError(
            f"articulation_kwargs['articulation_engine'][{engine_name!r}]['init'] must be a mapping."
        )
    if not isinstance(engine_context, dict):
        raise ValueError(
            f"articulation_kwargs['articulation_engine'][{engine_name!r}]['context'] must be a mapping."
        )
    _raise_unknown_keys(
        f"articulation_kwargs.articulation_engine.{engine_name}.init",
        engine_init,
        engine_factory.allowed_init_keys(),
    )
    _raise_unknown_keys(
        f"articulation_kwargs.articulation_engine.{engine_name}.context",
        engine_context,
        engine_factory.allowed_context_keys(),
    )
    return engine_factory(**engine_init), engine_context


def _parse_articulation_kwargs(
    articulation_kwargs: dict[str, Any] | None,
    *,
    phase: Literal["approach", "execute"],
) -> tuple[
    ArticulationContext, str, BaseApproachEngine | BaseExecuteEngine, dict[str, Any]
]:
    normalized = dict(articulation_kwargs or {})
    _raise_unknown_keys("articulation_kwargs", normalized, _TOP_LEVEL_KEYS)

    context_kwargs = normalized.get("articulation_context", {})
    if context_kwargs is None:
        context_kwargs = {}
    if not isinstance(context_kwargs, dict):
        raise ValueError(
            "articulation_kwargs['articulation_context'] must be a mapping."
        )
    _raise_unknown_keys(
        "articulation_kwargs.articulation_context", context_kwargs, _CONTEXT_KEYS
    )

    engine_specs = normalized.get("articulation_engine")
    if not isinstance(engine_specs, dict) or not engine_specs:
        raise ValueError(
            "articulation_kwargs['articulation_engine'] must be a non-empty mapping."
        )
    if len(engine_specs) != 1:
        raise ValueError(
            "articulation_kwargs['articulation_engine'] must contain exactly one engine in v1."
        )

    engine_name = str(next(iter(engine_specs)))
    registry = (
        _APPROACH_ENGINE_FACTORIES if phase == "approach" else _EXECUTE_ENGINE_FACTORIES
    )
    engine_factory = registry.get(engine_name)
    if engine_factory is None:
        raise ValueError(
            f"Unsupported articulation engine {engine_name!r} for {phase}."
        )

    engine, engine_context = _parse_engine_config(
        engine_name,
        engine_specs[engine_name],
        engine_factory=engine_factory,
    )
    context = ArticulationContext(
        budget=int(context_kwargs.get("budget", 1)),
        num_waypoints=int(context_kwargs.get("num_waypoints", 100)),
        gripper_width=context_kwargs.get("gripper_width"),
    )
    return context, engine_name, engine, engine_context


def _candidate_to_dict(
    candidate: Any,
    *,
    target: str,
    link: str,
    engine_name: str,
    robot_precontact_pos: Any,
    robot_precontact_quat: Any,
    robot_contact_pos: Any | None = None,
    robot_contact_quat: Any | None = None,
) -> dict[str, Any]:
    result = {
        "target": target,
        "link": link,
        "engine": engine_name,
        "push_center_pos": candidate.push_center_pos.tolist(),
        "precontact_hand_pos": np.asarray(robot_precontact_pos, dtype=np.float64)
        .reshape(3)
        .tolist(),
        "precontact_hand_quat": np.asarray(robot_precontact_quat, dtype=np.float64)
        .reshape(4)
        .tolist(),
        "push_direction": candidate.push_direction.tolist(),
        "contact_point": candidate.contact_point.tolist(),
        "metadata": dict(candidate.metadata),
    }
    if robot_contact_pos is not None and robot_contact_quat is not None:
        result["contact_hand_pos"] = (
            np.asarray(robot_contact_pos, dtype=np.float64).reshape(3).tolist()
        )
        result["contact_hand_quat"] = (
            np.asarray(robot_contact_quat, dtype=np.float64).reshape(4).tolist()
        )
        result["hand_pos"] = result["contact_hand_pos"]
        result["hand_quat"] = result["contact_hand_quat"]
    else:
        result["hand_pos"] = result["precontact_hand_pos"]
        result["hand_quat"] = result["precontact_hand_quat"]
    return result


def _sample_hinge_motion(
    *,
    start_push_center: Any,
    target_push_center: Any,
    start_hand_quat: Any,
    rotation_axis: Any,
    rotation_axis_point: Any,
    fallback_rotation_angle_rad: float,
    waypoint_count: int,
    hold_orientation: bool,
) -> list[tuple[np.ndarray, np.ndarray]]:
    axis = np.asarray(rotation_axis, dtype=np.float64).reshape(3)
    axis_point = np.asarray(rotation_axis_point, dtype=np.float64).reshape(3)
    start_push_center_arr = np.asarray(start_push_center, dtype=np.float64).reshape(3)
    target_push_center_arr = np.asarray(target_push_center, dtype=np.float64).reshape(3)
    start_hand_quat_arr = np.asarray(start_hand_quat, dtype=np.float64).reshape(4)
    count = max(1, int(waypoint_count))
    rotation_angle_rad = _signed_axis_angle_between_points(
        start_push_center_arr,
        target_push_center_arr,
        axis=axis,
        axis_point=axis_point,
        fallback_angle_rad=fallback_rotation_angle_rad,
    )

    samples: list[tuple[np.ndarray, np.ndarray]] = []
    for alpha in np.linspace(0.0, 1.0, count + 1)[1:]:
        angle_rad = float(rotation_angle_rad) * float(alpha)
        if abs(1.0 - float(alpha)) < 1e-8:
            waypoint_push_center = target_push_center_arr.copy()
        else:
            waypoint_push_center = rotate_point_about_axis(
                start_push_center_arr,
                axis_point=axis_point,
                axis=axis,
                angle_rad=angle_rad,
            )
        if hold_orientation:
            waypoint_hand_quat = start_hand_quat_arr.copy()
        else:
            waypoint_hand_rot = rotation_matrix_about_axis(
                axis, angle_rad
            ) @ quat_to_rotmat_wxyz(start_hand_quat_arr)
            waypoint_hand_quat = rotmat_to_quat_wxyz(waypoint_hand_rot)
        samples.append((waypoint_push_center, waypoint_hand_quat))
    return samples


def _signed_axis_angle_between_points(
    start_point: np.ndarray,
    target_point: np.ndarray,
    *,
    axis: np.ndarray,
    axis_point: np.ndarray,
    fallback_angle_rad: float,
) -> float:
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm < 1e-8:
        return float(fallback_angle_rad)
    axis_unit = axis / axis_norm
    start_vec = start_point - axis_point
    target_vec = target_point - axis_point
    start_perp = start_vec - axis_unit * float(np.dot(start_vec, axis_unit))
    target_perp = target_vec - axis_unit * float(np.dot(target_vec, axis_unit))
    start_norm = float(np.linalg.norm(start_perp))
    target_norm = float(np.linalg.norm(target_perp))
    if start_norm < 1e-8 or target_norm < 1e-8:
        return float(fallback_angle_rad)

    start_unit = start_perp / start_norm
    target_unit = target_perp / target_norm
    sin_angle = float(np.dot(axis_unit, np.cross(start_unit, target_unit)))
    cos_angle = float(np.clip(np.dot(start_unit, target_unit), -1.0, 1.0))
    return float(np.arctan2(sin_angle, cos_angle))


def approach_articulation(
    env: UnisisBaseEnv,
    target: str,
    link: str | None = None,
    *,
    articulation_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    entity, link_name, link_mesh_entity = _require_link_name(env, target, link)
    context, engine_name, engine, engine_context = _parse_articulation_kwargs(
        articulation_kwargs,
        phase="approach",
    )
    if engine_name != "push":
        raise ValueError(
            f"approach_articulation only supports engine 'push', got {engine_name!r}."
        )

    candidates = engine.run(
        entity=entity,
        link_name=link_name,
        link_mesh_entity=link_mesh_entity,
        common_context=context,
        private_context=engine_context,
    )
    if not candidates:
        raise RuntimeError(
            f"No approach candidates generated for {target!r}.{link_name!r}."
        )

    candidate = candidates[0]
    robot_adapter = env.require_robot_adapter()
    hand_quat = candidate.hand_quat
    precontact_hand_pos, precontact_hand_quat = robot_adapter.grasp_center_to_hand_pose(
        candidate.push_center_pos,
        hand_quat,
    )
    contact_hand_pos, contact_hand_quat = robot_adapter.grasp_center_to_hand_pose(
        candidate.contact_point,
        hand_quat,
    )
    open_width = (
        robot_adapter.get_max_opening_width()
        if context.gripper_width is None
        else float(context.gripper_width)
    )
    step_size = float(engine_context.get("step_size", 0.002))
    advance_distance = float(
        np.linalg.norm(
            np.asarray(candidate.contact_point, dtype=np.float64).reshape(3)
            - np.asarray(candidate.push_center_pos, dtype=np.float64).reshape(3)
        )
    )

    update_grasp_debug_frames(
        env,
        pregrasp_pos=candidate.push_center_pos,
        pregrasp_quat=hand_quat,
        grasp_pos=candidate.contact_point,
        grasp_quat=hand_quat,
        robot_target_pos=precontact_hand_pos,
        robot_target_quat=precontact_hand_quat,
    )
    env.step()

    precontact_path = robot_adapter.plan_to_pose(
        target_pos=precontact_hand_pos,
        target_quat=precontact_hand_quat,
        open_width=open_width,
        num_waypoints=context.num_waypoints,
    )
    precontact_execution = execute_joint_path(env, precontact_path)

    contact_path: list[Any] = []
    contact_execution: dict[str, Any] | None = None
    if advance_distance > 1e-6:
        contact_path = robot_adapter.cartesian_push_to_pose(
            target_pos=contact_hand_pos,
            target_quat=contact_hand_quat,
            open_width=open_width,
            step_size=step_size,
        )
        update_grasp_debug_frames(
            env,
            pregrasp_pos=candidate.push_center_pos,
            pregrasp_quat=hand_quat,
            grasp_pos=candidate.contact_point,
            grasp_quat=hand_quat,
            robot_target_pos=contact_hand_pos,
            robot_target_quat=contact_hand_quat,
        )
        contact_execution = execute_joint_path(
            env,
            contact_path,
            control_mode="position_velocity",
        )

    result = _candidate_to_dict(
        candidate,
        target=target,
        link=link_name,
        engine_name=engine_name,
        robot_precontact_pos=precontact_hand_pos,
        robot_precontact_quat=precontact_hand_quat,
        robot_contact_pos=contact_hand_pos if advance_distance > 1e-6 else None,
        robot_contact_quat=contact_hand_quat if advance_distance > 1e-6 else None,
    )
    result.update(
        {
            "advance_distance": advance_distance,
            "step_size": step_size,
            "precontact_path_length": len(precontact_path),
            "contact_path_length": len(contact_path),
            "precontact_execution": precontact_execution,
            "contact_execution": contact_execution,
            "path_length": len(precontact_path) + len(contact_path),
            "execution": {
                "precontact": precontact_execution,
                "contact": contact_execution,
            },
        }
    )
    return result


def execute_articulation(
    env: UnisisBaseEnv,
    target: str,
    link: str | None = None,
    *,
    articulation_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    entity, link_name, link_mesh_entity = _require_link_name(env, target, link)
    context, engine_name, engine, engine_context = _parse_articulation_kwargs(
        articulation_kwargs,
        phase="execute",
    )

    robot_adapter = env.require_robot_adapter()
    hand_pos, hand_quat = robot_adapter.get_ee_pose()
    push_center = robot_adapter.hand_pose_to_grasp_center(hand_pos, hand_quat)
    spec = engine.run(
        entity=entity,
        link_name=link_name,
        link_mesh_entity=link_mesh_entity,
        current_push_center=push_center,
        current_hand_quat=hand_quat,
        common_context=context,
        private_context=engine_context,
    )

    if (
        spec.rotation_axis is not None
        or spec.rotation_axis_point is not None
        or spec.rotation_angle_rad is not None
    ):
        if (
            spec.rotation_axis is None
            or spec.rotation_axis_point is None
            or spec.rotation_angle_rad is None
        ):
            raise ValueError(
                "Hinge articulation specs require rotation_axis, "
                "rotation_axis_point, and rotation_angle_rad."
            )

        hold_orientation = bool(spec.metadata.get("hold_orientation", True))
        samples = _sample_hinge_motion(
            start_push_center=push_center,
            target_push_center=spec.target_push_center,
            start_hand_quat=hand_quat,
            rotation_axis=spec.rotation_axis,
            rotation_axis_point=spec.rotation_axis_point,
            fallback_rotation_angle_rad=spec.rotation_angle_rad,
            waypoint_count=context.num_waypoints,
            hold_orientation=hold_orientation,
        )

        total_path_length = 0
        segment_executions: list[dict[str, Any]] = []
        target_hand_pos = target_hand_quat = None
        for sample_index, (waypoint_push_center, waypoint_hand_quat) in enumerate(
            samples,
            start=1,
        ):
            target_hand_pos, target_hand_quat = robot_adapter.grasp_center_to_hand_pose(
                waypoint_push_center,
                waypoint_hand_quat,
            )
            path = robot_adapter.cartesian_push_to_pose(
                target_pos=target_hand_pos,
                target_quat=target_hand_quat,
                open_width=0.0,
                step_size=spec.step_size,
            )
            execution = execute_joint_path(
                env,
                path,
                final_hold_ms=200 if sample_index == len(samples) else 0,
                control_mode=spec.control_mode,
            )
            total_path_length += len(path)
            segment_executions.append(execution)

        if target_hand_pos is None or target_hand_quat is None:
            target_hand_pos, target_hand_quat = robot_adapter.grasp_center_to_hand_pose(
                spec.target_push_center,
                spec.target_hand_quat,
            )

        return {
            "target": target,
            "link": link_name,
            "engine": engine_name,
            "push_direction": spec.push_direction.tolist(),
            "distance": spec.distance,
            "step_size": spec.step_size,
            "target_push_center": spec.target_push_center.tolist(),
            "target_pos": target_hand_pos.tolist(),
            "target_quat": target_hand_quat.tolist(),
            "path_length": total_path_length,
            "rotation_axis": spec.rotation_axis.tolist(),
            "rotation_axis_point": spec.rotation_axis_point.tolist(),
            "rotation_angle_rad": spec.rotation_angle_rad,
            "metadata": dict(spec.metadata),
            "execution": {
                "segments": segment_executions,
                "segment_count": len(segment_executions),
            },
        }

    target_hand_pos, target_hand_quat = robot_adapter.grasp_center_to_hand_pose(
        spec.target_push_center,
        spec.target_hand_quat,
    )
    path = robot_adapter.cartesian_push_to_pose(
        target_pos=target_hand_pos,
        target_quat=target_hand_quat,
        open_width=0.0,
        step_size=spec.step_size,
    )
    execution = execute_joint_path(
        env,
        path,
        control_mode=spec.control_mode,
    )

    return {
        "target": target,
        "link": link_name,
        "engine": engine_name,
        "push_direction": spec.push_direction.tolist(),
        "distance": spec.distance,
        "step_size": spec.step_size,
        "target_push_center": spec.target_push_center.tolist(),
        "target_pos": target_hand_pos.tolist(),
        "target_quat": target_hand_quat.tolist(),
        "path_length": len(path),
        "metadata": dict(spec.metadata),
        "execution": execution,
    }
