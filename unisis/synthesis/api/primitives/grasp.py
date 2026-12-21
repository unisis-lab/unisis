from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from ...debug import update_grasp_debug_frames
from ...engines.grasp import (
    CenterUpGraspEngine,
    LocalAABBGraspEngine,
    OBBGraspEngine,
    RimGraspEngine,
    SurfaceSamplingGraspEngine,
    WorldAABBGraspEngine,
    WorldCenterUpGraspEngine,
)
from ...engines.grasp.base import BaseGraspEngine
from ...engines.grasp.geometry import (
    extract_entity_trimesh,
    quat_to_rotmat_wxyz,
    rotmat_to_quat_wxyz,
    to_numpy,
)
from ...engines.grasp.models import GraspCandidate, GraspContext
from ...env.base_env import UnisisBaseEnv
from ..common import quat_angular_error_deg, sync_candidates_to_world
from ..control import execute_joint_path

__all__ = ["grasp_object", "grasp_object_link"]

_ENGINE_FACTORIES: dict[str, type[BaseGraspEngine]] = {
    "obb": OBBGraspEngine,
    "local_aabb": LocalAABBGraspEngine,
    "rim": RimGraspEngine,
    "surface_sampling": SurfaceSamplingGraspEngine,
    "center_up": CenterUpGraspEngine,
    "world_aabb": WorldAABBGraspEngine,
    "world_center_up": WorldCenterUpGraspEngine,
}
_TOP_LEVEL_KEYS = {
    "approach_step_size",
    "final_hold_ms",
    "num_waypoints",
    "grasp_context",
    "grasp_engine",
}
_CONTEXT_KEYS = {
    "budget",
    "pregrasp_offset",
    "width_clearance",
    "max_gripper_width",
    "min_gripper_width",
    "random_seed",
    "dedup_pos_tol",
    "dedup_rot_tol_deg",
    "dedup_width_tol",
}


def _raise_unknown_keys(path: str, payload: dict[str, Any], allowed: set[str]) -> None:
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ValueError(
            f"Unknown keys under {path}: {unknown}. Allowed keys: {sorted(allowed)}."
        )


def _normalize_grasp_kwargs(grasp_kwargs: dict[str, Any] | None) -> dict[str, Any]:
    normalized = dict(grasp_kwargs or {})
    _raise_unknown_keys("grasp_kwargs", normalized, _TOP_LEVEL_KEYS)
    return normalized


def _json_safe_debug_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _json_safe_debug_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe_debug_value(item) for item in value]
    return value


def _candidate_debug(candidate: GraspCandidate) -> dict[str, Any]:
    return {
        "label": candidate.label,
        "source": candidate.source,
        "score": float(candidate.score),
        "width": float(candidate.width),
        "pos": _json_safe_debug_value(candidate.pos),
        "rot": _json_safe_debug_value(candidate.rot),
        "pregrasp_pos": _json_safe_debug_value(candidate.pregrasp_pos),
        "approach_axis": _json_safe_debug_value(candidate.approach_axis),
        "closing_axis": _json_safe_debug_value(candidate.closing_axis),
        "metadata": _json_safe_debug_value(candidate.metadata),
    }


def _flip_grasp_around_approach(candidate: GraspCandidate) -> GraspCandidate:
    flipped_rot = quat_to_rotmat_wxyz(candidate.rot) @ np.diag([-1.0, -1.0, 1.0])
    metadata = dict(candidate.metadata)
    metadata["symmetric_approach_rotation_deg"] = 180.0
    closing_axis = (
        None if candidate.closing_axis is None else -np.asarray(candidate.closing_axis)
    )
    return replace(
        candidate,
        rot=rotmat_to_quat_wxyz(flipped_rot),
        closing_axis=closing_axis,
        metadata=metadata,
    )


def _resolve_symmetric_grasp_pose(
    robot_adapter: Any,
    candidate: GraspCandidate,
    current_ee_quat: np.ndarray,
) -> tuple[GraspCandidate, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    candidates = [candidate, _flip_grasp_around_approach(candidate)]
    hand_targets = [
        (
            grasp_candidate,
            *robot_adapter.grasp_center_to_hand_pose(
                grasp_candidate.pos,
                grasp_candidate.rot,
            ),
            *robot_adapter.grasp_center_to_hand_pose(
                grasp_candidate.pregrasp_pos,
                grasp_candidate.rot,
            ),
        )
        for grasp_candidate in candidates
    ]
    return min(
        hand_targets,
        key=lambda target: quat_angular_error_deg(target[2], current_ee_quat),
    )


def _grasp_entity(
    env: UnisisBaseEnv,
    target_entity: Any,
    *,
    target_name_for_error: str,
    grasp_kwargs: dict[str, Any] | None = None,
    preview: bool = False,
) -> dict[str, Any]:
    robot_adapter = env.require_robot_adapter()
    scene = env.sim.get_scene()
    if scene is None:
        raise RuntimeError("Scene is not available. Call env.create_scene() first.")

    try:
        _, current_ee_quat = robot_adapter.get_ee_pose()
    except Exception as exc:
        raise ValueError(
            f"End-effector link '{robot_adapter.get_ee_link_name()}' not found."
        ) from exc

    default_budget = robot_adapter.get_grasp_budget()
    target_pos = to_numpy(target_entity.get_pos()).reshape(-1)
    target_quat = to_numpy(target_entity.get_quat()).reshape(-1)
    grasp_kwargs = _normalize_grasp_kwargs(grasp_kwargs)
    pregrasp_num_waypoints = int(grasp_kwargs.get("num_waypoints", 100))
    approach_step_size = float(grasp_kwargs.get("approach_step_size", 0.002))
    grasp_context_kwargs = grasp_kwargs.get("grasp_context", {})
    if grasp_context_kwargs is None:
        grasp_context_kwargs = {}
    if not isinstance(grasp_context_kwargs, dict):
        raise ValueError("grasp_kwargs['grasp_context'] must be a mapping.")
    _raise_unknown_keys(
        "grasp_kwargs.grasp_context", grasp_context_kwargs, _CONTEXT_KEYS
    )

    # TODO: Decide whether grasp planning should use collision geoms by default.
    # The Genesis MJCF importer includes group 0/1/2 collision geoms in vgeoms,
    # so prefer_visual=True can still include collision boxes. For example,
    # white_yellow_mug.xml group=0 collision boxes affect the local AABB grasp
    # frame, while white_yellow_mug_unisis_visual.xml group=3 boxes do not.
    object_mesh_local = extract_entity_trimesh(target_entity, prefer_visual=True)
    engine_specs = grasp_kwargs.get(
        "grasp_engine",
        {"world_center_up": {"init": {}, "context": {}}},
    )
    if not isinstance(engine_specs, dict) or not engine_specs:
        raise ValueError(
            "grasp_kwargs['grasp_engine'] must be a non-empty mapping from engine name to engine config."
        )

    engines_with_context: list[tuple[str, BaseGraspEngine, dict[str, Any]]] = []
    use_world_frame = False
    for engine_name_raw, engine_config_raw in engine_specs.items():
        engine_name = str(engine_name_raw)
        engine_factory = _ENGINE_FACTORIES.get(engine_name)
        if engine_factory is None:
            raise ValueError(f"Unsupported grasp engine {engine_name!r}.")

        if engine_config_raw is None:
            engine_config_raw = {}
        if not isinstance(engine_config_raw, dict):
            raise ValueError(
                f"grasp_kwargs['grasp_engine'][{engine_name!r}] must be a mapping."
            )
        _raise_unknown_keys(
            f"grasp_kwargs.grasp_engine.{engine_name}",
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
                f"grasp_kwargs['grasp_engine'][{engine_name!r}]['init'] must be a mapping."
            )
        if not isinstance(engine_context, dict):
            raise ValueError(
                f"grasp_kwargs['grasp_engine'][{engine_name!r}]['context'] must be a mapping."
            )

        allowed_init = engine_factory.allowed_init_keys()
        allowed_call = engine_factory.allowed_call_keys()
        _raise_unknown_keys(
            f"grasp_kwargs.grasp_engine.{engine_name}.init",
            engine_init,
            allowed_init,
        )
        _raise_unknown_keys(
            f"grasp_kwargs.grasp_engine.{engine_name}.context",
            engine_context,
            allowed_call,
        )

        engine_instance = engine_factory(**engine_init)
        if isinstance(
            engine_instance, (WorldCenterUpGraspEngine, WorldAABBGraspEngine)
        ):
            use_world_frame = True
        engines_with_context.append(
            (engine_name, engine_instance, dict(engine_context))
        )

    common_context = GraspContext(
        budget=int(grasp_context_kwargs.get("budget", default_budget)),
        object_pos=target_pos if use_world_frame else np.zeros(3, dtype=np.float64),
        object_quat_wxyz=target_quat
        if use_world_frame
        else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        pregrasp_offset=float(grasp_context_kwargs.get("pregrasp_offset", 0.08)),
        width_clearance=float(grasp_context_kwargs.get("width_clearance", 0.01)),
        max_gripper_width=float(grasp_context_kwargs.get("max_gripper_width", 0.078)),
        min_gripper_width=float(grasp_context_kwargs.get("min_gripper_width", 0.005)),
        random_seed=int(grasp_context_kwargs.get("random_seed", 0)),
        dedup_pos_tol=float(grasp_context_kwargs.get("dedup_pos_tol", 0.008)),
        dedup_rot_tol_deg=float(grasp_context_kwargs.get("dedup_rot_tol_deg", 12.0)),
        dedup_width_tol=float(grasp_context_kwargs.get("dedup_width_tol", 0.006)),
    )

    candidates = []
    for _, engine, engine_private_context in engines_with_context:
        engine_context = common_context
        if isinstance(engine, LocalAABBGraspEngine):
            engine_context = replace(
                common_context,
                object_quat_wxyz=target_quat,
            )
        candidates.extend(
            engine.run(object_mesh_local, engine_context, engine_private_context)
        )
    if not candidates:
        raise RuntimeError(
            f"No grasp candidates generated for '{target_name_for_error}'."
        )
    candidates.sort(key=lambda candidate: candidate.score, reverse=True)
    if common_context.budget > 0:
        candidates = candidates[: common_context.budget]

    world_candidates = sync_candidates_to_world(candidates, target_entity)
    candidate = world_candidates[0]
    (
        candidate,
        hand_grasp_pos,
        hand_grasp_quat,
        hand_pregrasp_pos,
        hand_pregrasp_quat,
    ) = _resolve_symmetric_grasp_pose(robot_adapter, candidate, current_ee_quat)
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

    if preview:
        return {
            "candidate": candidate,
            "candidate_debug": _candidate_debug(candidate),
            "grasp_engine": [engine_name for engine_name, _, _ in engines_with_context],
            "grasp_kwargs": grasp_kwargs,
            "preview": True,
            "pregrasp_path": None,
            "grasp_path": None,
            "pregrasp_pos": hand_pregrasp_pos,
            "pregrasp_quat": hand_pregrasp_quat,
            "grasp_pos": hand_grasp_pos,
            "grasp_quat": hand_grasp_quat,
            "gripper_state": "open",
        }

    # robot_adapter.open_gripper()
    pregrasp_path = robot_adapter.plan_to_pose(
        target_pos=hand_pregrasp_pos,
        target_quat=hand_pregrasp_quat,
        open_width=0.0,
        num_waypoints=pregrasp_num_waypoints,  # TODO: Compute the waypoint count from distance, speed, and the target update rate.
    )
    final_hold_ms = grasp_kwargs.get("final_hold_ms")
    hold_ms = float(
        env.config.joint_path_final_hold_ms if final_hold_ms is None else final_hold_ms
    )
    execute_joint_path(env, pregrasp_path, final_hold_ms=hold_ms)
    grasp_path = robot_adapter.cartesian_push_to_pose(
        target_pos=hand_grasp_pos,
        target_quat=hand_grasp_quat,
        open_width=0.0,
        step_size=approach_step_size,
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
    execute_joint_path(
        env,
        grasp_path,
        final_hold_ms=hold_ms,
        control_mode=str(getattr(env.config, "grasp_descent_control_mode", "position")),
    )

    return {
        "candidate": candidate,
        "candidate_debug": _candidate_debug(candidate),
        "grasp_engine": [engine_name for engine_name, _, _ in engines_with_context],
        "grasp_kwargs": grasp_kwargs,
        "preview": False,
        "pregrasp_path": pregrasp_path,
        "grasp_path": grasp_path,
        "pregrasp_pos": hand_pregrasp_pos,
        "pregrasp_quat": hand_pregrasp_quat,
        "grasp_pos": hand_grasp_pos,
        "grasp_quat": hand_grasp_quat,
        "gripper_state": "open",
    }


def grasp_object(
    env: UnisisBaseEnv,
    name: str,
    grasp_kwargs: dict[str, Any] | None = None,
    *,
    preview: bool = False,
) -> Any:
    # Close separately with close_gripper(env); bound_object is a debug-only weld.
    target_object = env.require_entity(name)
    result = _grasp_entity(
        env,
        target_object,
        target_name_for_error=name,
        grasp_kwargs=grasp_kwargs,
        preview=preview,
    )
    result["grasped_object_name"] = name
    result["grasped_link_name"] = None
    return result


def grasp_object_link(
    env: UnisisBaseEnv,
    object_name: str,
    link_name: str,
    grasp_kwargs: dict[str, Any] | None = None,
    *,
    preview: bool = False,
) -> Any:
    target_object = env.require_entity(object_name)
    if not hasattr(target_object, "get_link"):
        raise ValueError(f"Target object {object_name!r} does not support link lookup.")
    target_link = target_object.get_link(link_name)
    if target_link is None:
        raise ValueError(
            f"Link {link_name!r} was not found on target object {object_name!r}."
        )
    required_attrs = ("get_pos", "get_quat")
    missing_attrs = [attr for attr in required_attrs if not hasattr(target_link, attr)]
    if missing_attrs:
        raise ValueError(
            f"Link {object_name!r}.{link_name!r} does not expose {missing_attrs} required for grasp planning in this backend."
        )

    result = _grasp_entity(
        env,
        target_link,
        target_name_for_error=f"{object_name}.{link_name}",
        grasp_kwargs=grasp_kwargs,
        preview=preview,
    )
    result["grasped_object_name"] = object_name
    result["grasped_link_name"] = link_name
    return result
