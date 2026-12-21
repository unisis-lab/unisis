from __future__ import annotations

from typing import Any

import numpy as np

from ...debug import update_placement_debug_frames
from ...engines.grasp.geometry import (
    extract_entity_trimesh,
    invert_transform,
    make_transform,
    pose_from_transform,
    quat_to_rotmat_wxyz,
    rotmat_to_quat_wxyz,
    to_numpy,
)
from ...engines.placement import (
    CompositePlacementRegionEngine,
    ContainerVolumeRegionEngine,
    PlacementContext,
    PointGoalRegionEngine,
    SitePlacementRegionEngine,
    SupportSurfaceRegionEngine,
)
from ...engines.placement.geometry import (
    compute_object_anchor_local,
    normalize_site_region_name,
    parse_axis_spec,
)
from ...env.base_env import UnisisBaseEnv
from ..control import execute_joint_path

_DEFAULT_PLACEMENT_KWARGS: dict[str, Any] = {
    "budget": 1,
    "preplace_offset": 0.15,
    "approach_step_size": 0.002,
    "num_waypoints": 100,
    "final_hold_ms": None,
    "settle_steps": 50,
    "clearance": 0.005,
    "bottom_clearance": 0.01,
    "xy_offset": (0.0, 0.0),
    "approach_axis": None,
    "object_anchor": "bottom_center",
    "object_orientation": None,
    "debug_set_object_goal_pose": False,
    "placement_engine": None,
}
_PLACEMENT_KWARG_KEYS = set(_DEFAULT_PLACEMENT_KWARGS)
_ENGINE_FACTORIES = {
    "site": SitePlacementRegionEngine,
    "support_surface": SupportSurfaceRegionEngine,
    "container_volume": ContainerVolumeRegionEngine,
    "point_goal": PointGoalRegionEngine,
}

__all__ = ["put_into_region", "put_on_region"]


def put_into_region(
    env: UnisisBaseEnv,
    grasped_object_name: str,
    target_object_name: str,
    *,
    region: str | None = None,
    target_link_name: str | None = None,
    placement_kwargs: dict[str, Any] | None = None,
    preview: bool = False,
) -> dict[str, Any]:
    return _place_entity(
        env,
        grasped_object_name,
        target_object_name,
        relation="in",
        region=region,
        target_link_name=target_link_name,
        placement_kwargs=placement_kwargs,
        preview=preview,
    )


def put_on_region(
    env: UnisisBaseEnv,
    grasped_object_name: str,
    target_object_name: str,
    *,
    region: str | None = None,
    target_link_name: str | None = None,
    placement_kwargs: dict[str, Any] | None = None,
    preview: bool = False,
) -> dict[str, Any]:
    return _place_entity(
        env,
        grasped_object_name,
        target_object_name,
        relation="on",
        region=region,
        target_link_name=target_link_name,
        placement_kwargs=placement_kwargs,
        preview=preview,
    )


def _place_entity(
    env: UnisisBaseEnv,
    grasped_object_name: str,
    target_object_name: str,
    *,
    relation: str,
    region: str | None = None,
    target_link_name: str | None = None,
    placement_kwargs: dict[str, Any] | None = None,
    preview: bool = False,
) -> dict[str, Any]:
    relation = relation.strip().lower()
    if relation not in {"in", "on"}:
        raise ValueError("relation must be 'in' or 'on'.")

    placement_kwargs = _normalize_placement_kwargs(placement_kwargs)
    region = normalize_site_region_name(
        region,
        target_object_name=target_object_name,
    )

    robot_adapter = env.require_robot_adapter()
    grasped_object = env.require_entity(grasped_object_name)
    target_object = env.require_entity(target_object_name)
    target_mesh_entity = _resolve_target_mesh_entity(
        target_object,
        target_object_name=target_object_name,
        target_link_name=target_link_name,
    )

    object_mesh = extract_entity_trimesh(grasped_object, prefer_visual=True)
    target_mesh = extract_entity_trimesh(target_mesh_entity, prefer_visual=True)
    target_pos = (
        target_mesh_entity.get_pos()
        if hasattr(target_mesh_entity, "get_pos")
        else target_object.get_pos()
    )
    target_quat = (
        target_mesh_entity.get_quat()
        if hasattr(target_mesh_entity, "get_quat")
        else target_object.get_quat()
    )

    engine, engine_contexts = _build_placement_engine(
        relation=relation,
        region=region,
        placement_kwargs=placement_kwargs,
    )
    context = PlacementContext(
        relation=relation,
        budget=int(placement_kwargs["budget"]),
        target_object_name=target_object_name,
        region=region,
        target_link_name=target_link_name,
        object_pos=to_numpy(grasped_object.get_pos()).reshape(-1),
        object_quat_wxyz=to_numpy(grasped_object.get_quat()).reshape(-1),
        target_pos=to_numpy(target_pos).reshape(-1),
        target_quat_wxyz=to_numpy(target_quat).reshape(-1),
        object_mesh_bounds=np.asarray(object_mesh.bounds, dtype=np.float64),
        metadata={
            "env": env,
            "target_entity": target_object,
            "target_mesh_entity": target_mesh_entity,
            "placement_kwargs": placement_kwargs,
            "placement_engine_contexts": engine_contexts,
        },
    )
    candidates = engine.run(object_mesh, target_mesh, context)
    if not candidates:
        engine_specs = placement_kwargs.get("placement_engine")
        if isinstance(engine_specs, dict) and "point_goal" in engine_specs:
            raise RuntimeError(
                "No placement region candidates from point_goal for "
                f"{grasped_object_name!r} -> {target_object_name!r}. "
                "Check placement_engine.point_goal.context.goal_point and that "
                f"target_object_name {target_object_name!r} has a valid support mesh."
            )
        region_hint = f" region={region!r}" if region else ""
        raise RuntimeError(
            "No placement region candidates generated for "
            f"{grasped_object_name!r} -> {target_object_name!r}{region_hint}. "
            "Use the MJCF site name (e.g. 'contain_region'), not the BDDL compound "
            f"name (e.g. '{target_object_name}_contain_region')."
        )
    candidate = candidates[0]

    computed = _compute_placement_hand_poses(
        env,
        grasped_object=grasped_object,
        candidate=candidate,
        placement_kwargs=placement_kwargs,
    )
    object_anchor_local = computed["object_anchor_local"]
    object_goal_quat = computed["object_goal_quat"]
    object_goal_pos = computed["object_goal_pos"]
    object_preplace_pos = computed["object_preplace_pos"]
    preplace_hand_pos = computed["preplace_hand_pos"]
    preplace_hand_quat = computed["preplace_hand_quat"]
    goal_hand_pos = computed["goal_hand_pos"]
    goal_hand_quat = computed["goal_hand_quat"]
    placement_point = computed["placement_point"]

    # Debug frames: yellow=anchor, blue=object_goal, cyan=object_preplace,
    # green=preplace_hand, red=goal_hand (see debug/placement.py).
    update_placement_debug_frames(
        env,
        placement_anchor_pos=placement_point,
        placement_anchor_quat=object_goal_quat,
        object_goal_pos=object_goal_pos,
        object_goal_quat=object_goal_quat,
        object_preplace_pos=object_preplace_pos,
        object_preplace_quat=object_goal_quat,
        preplace_hand_pos=preplace_hand_pos,
        preplace_hand_quat=preplace_hand_quat,
        goal_hand_pos=goal_hand_pos,
        goal_hand_quat=goal_hand_quat,
    )
    env.step()

    if preview:
        return _build_placement_preview_result(
            candidate=candidate,
            relation=relation,
            grasped_object_name=grasped_object_name,
            target_object_name=target_object_name,
            region=region,
            target_link_name=target_link_name,
            placement_kwargs=placement_kwargs,
            object_anchor_local=object_anchor_local,
            placement_point=placement_point,
            object_goal_pos=object_goal_pos,
            object_goal_quat=object_goal_quat,
            object_preplace_pos=object_preplace_pos,
            preplace_hand_pos=preplace_hand_pos,
            preplace_hand_quat=preplace_hand_quat,
            goal_hand_pos=goal_hand_pos,
            goal_hand_quat=goal_hand_quat,
        )

    if bool(placement_kwargs["debug_set_object_goal_pose"]):
        grasped_object.set_position(object_goal_pos.tolist())
        grasped_object.set_rotation(object_goal_quat.tolist())
        settle_steps = max(0, int(placement_kwargs["settle_steps"]))
        if settle_steps:
            env.step(settle_steps)
        else:
            env.step()
        return {
            "candidate": candidate,
            "relation": relation,
            "grasped_object_name": grasped_object_name,
            "target_object_name": target_object_name,
            "region": region,
            "target_link_name": target_link_name,
            "placement_kwargs": placement_kwargs,
            "object_anchor_local": object_anchor_local,
            "placement_point": placement_point,
            "object_goal_pos": object_goal_pos,
            "object_goal_quat": object_goal_quat,
            "object_preplace_pos": object_preplace_pos,
            "preplace_path": None,
            "preplace_path_length": 0,
            "preplace_execution": None,
            "approach_path": None,
            "approach_path_length": 0,
            "approach_execution": None,
            "preplace_hand_pos": None,
            "preplace_hand_quat": None,
            "goal_hand_pos": None,
            "goal_hand_quat": None,
            "target_pos": object_goal_pos,
            "target_quat": object_goal_quat,
            "gripper_state": "unchanged",
            "settle_steps": settle_steps,
            "debug_set_object_goal_pose": True,
        }

    attached_entity = env.resolve_backend_entity(grasped_object)
    path_waypoints = int(placement_kwargs["num_waypoints"])
    approach_step = float(placement_kwargs["approach_step_size"])
    final_hold_ms = placement_kwargs["final_hold_ms"]
    hold_ms = float(
        env.config.joint_path_final_hold_ms if final_hold_ms is None else final_hold_ms
    )
    preplace_path = robot_adapter.plan_to_pose(
        target_pos=preplace_hand_pos,
        target_quat=preplace_hand_quat,
        open_width=0.0,
        attached_entity=attached_entity,
        num_waypoints=path_waypoints,
    )
    preplace_execution = execute_joint_path(env, preplace_path, final_hold_ms=hold_ms)

    env.step()
    approach_path = robot_adapter.cartesian_push_to_pose(
        target_pos=goal_hand_pos,
        target_quat=goal_hand_quat,
        open_width=0.0,
        step_size=approach_step,
    )
    approach_execution = execute_joint_path(
        env,
        approach_path,
        final_hold_ms=hold_ms,
        control_mode="position_velocity",
    )
    settle_steps = max(0, int(placement_kwargs["settle_steps"]))
    if settle_steps:
        env.step(settle_steps)

    return {
        "candidate": candidate,
        "relation": relation,
        "grasped_object_name": grasped_object_name,
        "target_object_name": target_object_name,
        "region": region,
        "target_link_name": target_link_name,
        "placement_kwargs": placement_kwargs,
        "object_anchor_local": object_anchor_local,
        "placement_point": placement_point,
        "object_goal_pos": object_goal_pos,
        "object_goal_quat": object_goal_quat,
        "object_preplace_pos": object_preplace_pos,
        "preplace_path": preplace_path,
        "preplace_path_length": len(preplace_path),
        "preplace_execution": preplace_execution,
        "approach_path": approach_path,
        "approach_path_length": len(approach_path),
        "approach_execution": approach_execution,
        "preplace_hand_pos": preplace_hand_pos,
        "preplace_hand_quat": preplace_hand_quat,
        "goal_hand_pos": goal_hand_pos,
        "goal_hand_quat": goal_hand_quat,
        "target_pos": goal_hand_pos,
        "target_quat": goal_hand_quat,
        "gripper_state": "unchanged",
        "settle_steps": settle_steps,
    }


def _compute_placement_hand_poses(
    env: UnisisBaseEnv,
    *,
    grasped_object: Any,
    candidate: Any,
    placement_kwargs: dict[str, Any],
) -> dict[str, Any]:
    robot_adapter = env.require_robot_adapter()
    object_mesh = extract_entity_trimesh(grasped_object, prefer_visual=True)
    object_anchor_local = compute_object_anchor_local(
        object_mesh,
        object_anchor=str(placement_kwargs["object_anchor"]),
    )
    object_goal_quat = _resolve_object_goal_quat(
        current_object_quat=to_numpy(grasped_object.get_quat()).reshape(-1),
        orientation_spec=placement_kwargs["object_orientation"],
        region_quat_wxyz=to_numpy(candidate.quat_wxyz).reshape(-1),
    )
    object_goal_rot = make_transform([0.0, 0.0, 0.0], object_goal_quat)[:3, :3]
    object_goal_pos = candidate.placement_point - object_goal_rot @ object_anchor_local
    approach_dir = to_numpy(candidate.approach_dir).reshape(-1)
    approach_dir_norm = float(np.linalg.norm(approach_dir))
    if approach_dir_norm < 1.0e-8:
        raise RuntimeError("Placement candidate has a near-zero approach_dir.")
    approach_dir = approach_dir / approach_dir_norm
    object_preplace_pos = object_goal_pos - approach_dir * float(
        placement_kwargs["preplace_offset"]
    )

    current_object_to_hand = invert_transform(
        make_transform(grasped_object.get_pos(), grasped_object.get_quat())
    ) @ make_transform(*robot_adapter.get_ee_pose())
    preplace_hand_pos, preplace_hand_quat = pose_from_transform(
        make_transform(object_preplace_pos, object_goal_quat) @ current_object_to_hand
    )
    goal_hand_pos, goal_hand_quat = pose_from_transform(
        make_transform(object_goal_pos, object_goal_quat) @ current_object_to_hand
    )
    placement_point = to_numpy(candidate.placement_point).reshape(-1)
    return {
        "object_anchor_local": object_anchor_local,
        "object_goal_quat": object_goal_quat,
        "object_goal_pos": object_goal_pos,
        "object_preplace_pos": object_preplace_pos,
        "preplace_hand_pos": preplace_hand_pos,
        "preplace_hand_quat": preplace_hand_quat,
        "goal_hand_pos": goal_hand_pos,
        "goal_hand_quat": goal_hand_quat,
        "placement_point": placement_point,
    }


def _build_placement_preview_result(
    *,
    candidate: Any,
    relation: str,
    grasped_object_name: str,
    target_object_name: str,
    region: str | None,
    target_link_name: str | None,
    placement_kwargs: dict[str, Any],
    object_anchor_local: Any,
    placement_point: Any,
    object_goal_pos: Any,
    object_goal_quat: Any,
    object_preplace_pos: Any,
    preplace_hand_pos: Any,
    preplace_hand_quat: Any,
    goal_hand_pos: Any,
    goal_hand_quat: Any,
) -> dict[str, Any]:
    return {
        "candidate": candidate,
        "relation": relation,
        "grasped_object_name": grasped_object_name,
        "target_object_name": target_object_name,
        "region": region,
        "target_link_name": target_link_name,
        "placement_kwargs": placement_kwargs,
        "object_anchor_local": object_anchor_local,
        "placement_point": placement_point,
        "object_goal_pos": object_goal_pos,
        "object_goal_quat": object_goal_quat,
        "object_preplace_pos": object_preplace_pos,
        "preview": True,
        "preplace_path": None,
        "preplace_path_length": 0,
        "preplace_execution": None,
        "approach_path": None,
        "approach_path_length": 0,
        "approach_execution": None,
        "preplace_hand_pos": preplace_hand_pos,
        "preplace_hand_quat": preplace_hand_quat,
        "goal_hand_pos": goal_hand_pos,
        "goal_hand_quat": goal_hand_quat,
        "target_pos": goal_hand_pos,
        "target_quat": goal_hand_quat,
        "gripper_state": "unchanged",
        "settle_steps": 0,
    }


def _normalize_placement_kwargs(
    placement_kwargs: dict[str, Any] | None,
) -> dict[str, Any]:
    normalized = dict(_DEFAULT_PLACEMENT_KWARGS)
    if placement_kwargs:
        unknown = sorted(set(placement_kwargs) - _PLACEMENT_KWARG_KEYS)
        if unknown:
            raise ValueError(
                f"Unknown keys under placement_kwargs: {unknown}. Allowed keys: {sorted(_PLACEMENT_KWARG_KEYS)}."
            )
        normalized.update(placement_kwargs)
    return normalized


def _resolve_target_mesh_entity(
    target_object: Any,
    *,
    target_object_name: str,
    target_link_name: str | None,
) -> Any:
    if target_link_name is None:
        return target_object
    if not hasattr(target_object, "get_link"):
        raise ValueError(
            f"Target object {target_object_name!r} does not support link lookup."
        )
    target_link = target_object.get_link(target_link_name)
    if target_link is None:
        raise ValueError(
            f"Link {target_link_name!r} was not found on target object {target_object_name!r}."
        )
    return target_link


def _raise_unknown_placement_engine_keys(
    scope: str,
    payload: dict[str, Any],
    allowed: frozenset[str],
) -> None:
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ValueError(
            f"Unknown keys under {scope}: {unknown}. Allowed keys: {sorted(allowed)}."
        )


def _build_placement_engine(
    *,
    relation: str,
    region: str | None,
    placement_kwargs: dict[str, Any],
) -> tuple[CompositePlacementRegionEngine, dict[str, dict[str, Any]]]:
    engine_specs = placement_kwargs.get("placement_engine")
    if engine_specs is None:
        if region is not None:
            engine_specs = {"site": {"init": {}, "context": {}}}
        elif relation == "on":
            engine_specs = {"support_surface": {"init": {}, "context": {}}}
        else:
            engine_specs = {"container_volume": {"init": {}, "context": {}}}

    if not isinstance(engine_specs, dict) or not engine_specs:
        raise ValueError(
            "placement_kwargs['placement_engine'] must be a non-empty mapping from engine name to engine config."
        )

    engines = []
    engine_contexts: dict[str, dict[str, Any]] = {}
    for engine_name_raw, engine_config_raw in engine_specs.items():
        engine_name = str(engine_name_raw)
        engine_factory = _ENGINE_FACTORIES.get(engine_name)
        if engine_factory is None:
            raise ValueError(f"Unsupported placement engine {engine_name!r}.")
        engine_config = {} if engine_config_raw is None else dict(engine_config_raw)
        unknown = sorted(set(engine_config) - {"init", "context"})
        if unknown:
            raise ValueError(
                f"Unknown keys under placement_kwargs.placement_engine.{engine_name}: {unknown}."
            )
        engine_init = engine_config.get("init", {}) or {}
        engine_context = engine_config.get("context", {}) or {}
        if not isinstance(engine_init, dict):
            raise ValueError(
                f"placement_kwargs['placement_engine'][{engine_name!r}]['init'] must be a mapping."
            )
        if not isinstance(engine_context, dict):
            raise ValueError(
                f"placement_kwargs['placement_engine'][{engine_name!r}]['context'] must be a mapping."
            )
        allowed_init = getattr(engine_factory, "allowed_init_keys", None)
        if callable(allowed_init):
            _raise_unknown_placement_engine_keys(
                f"placement_kwargs.placement_engine.{engine_name}.init",
                engine_init,
                allowed_init(),
            )
        allowed_context = getattr(engine_factory, "allowed_context_keys", None)
        if callable(allowed_context):
            _raise_unknown_placement_engine_keys(
                f"placement_kwargs.placement_engine.{engine_name}.context",
                engine_context,
                allowed_context(),
            )
        engine_contexts[engine_name] = dict(engine_context)
        engines.append(engine_factory(**engine_init))
    return CompositePlacementRegionEngine(engines), engine_contexts


def _resolve_object_goal_quat(
    *,
    current_object_quat: np.ndarray,
    orientation_spec: Any,
    region_quat_wxyz: np.ndarray,
) -> np.ndarray:
    current_object_quat = to_numpy(current_object_quat).reshape(4)
    if orientation_spec is None:
        return current_object_quat

    object_axis_spec: Any = "+z"
    target_axis_spec: Any = orientation_spec
    secondary_object_axis_spec: Any = None
    secondary_target_axis_spec: Any = None
    if isinstance(orientation_spec, dict):
        allowed = {
            "object_axis",
            "target_axis",
            "secondary_object_axis",
            "secondary_target_axis",
        }
        unknown = sorted(set(orientation_spec) - allowed)
        if unknown:
            raise ValueError(
                f"Unknown keys under placement_kwargs.object_orientation: {unknown}. Allowed keys: {sorted(allowed)}."
            )
        object_axis_spec = orientation_spec.get("object_axis", "+z")
        target_axis_spec = orientation_spec.get("target_axis", "+z")
        secondary_object_axis_spec = orientation_spec.get("secondary_object_axis")
        secondary_target_axis_spec = orientation_spec.get("secondary_target_axis")
        if (secondary_object_axis_spec is None) != (secondary_target_axis_spec is None):
            raise ValueError(
                "placement_kwargs.object_orientation must provide both "
                "'secondary_object_axis' and 'secondary_target_axis', or neither."
            )

    object_axis_local = _parse_object_local_axis_spec(object_axis_spec)
    target_axis_world = parse_axis_spec(target_axis_spec, region_quat_wxyz)
    current_object_rot = quat_to_rotmat_wxyz(current_object_quat)
    current_axis_world = current_object_rot @ object_axis_local
    goal_rot = (
        _rotation_between_vectors(current_axis_world, target_axis_world)
        @ current_object_rot
    )
    if secondary_object_axis_spec is not None:
        secondary_object_axis_local = _parse_object_local_axis_spec(
            secondary_object_axis_spec
        )
        secondary_target_axis_world = parse_axis_spec(
            secondary_target_axis_spec, region_quat_wxyz
        )
        goal_rot = _align_secondary_axis_around_primary(
            goal_rot=goal_rot,
            primary_axis_world=target_axis_world,
            secondary_object_axis_local=secondary_object_axis_local,
            secondary_target_axis_world=secondary_target_axis_world,
        )
    return rotmat_to_quat_wxyz(goal_rot)


def _parse_object_local_axis_spec(axis_spec: Any) -> np.ndarray:
    if isinstance(axis_spec, str):
        key = axis_spec.strip().lower()
        sign = -1.0 if key.startswith("-") else 1.0
        key = key[1:] if key[:1] in {"+", "-"} else key
        axis_map = {
            "x": np.array([1.0, 0.0, 0.0], dtype=np.float64),
            "y": np.array([0.0, 1.0, 0.0], dtype=np.float64),
            "z": np.array([0.0, 0.0, 1.0], dtype=np.float64),
        }
        if key not in axis_map:
            raise ValueError(
                "placement_kwargs.object_orientation['object_axis'] must be one of "
                "['+x', '+y', '+z', '-x', '-y', '-z']."
            )
        return sign * axis_map[key]

    axis = to_numpy(axis_spec).reshape(-1)
    if axis.shape != (3,):
        raise ValueError(
            "placement_kwargs.object_orientation['object_axis'] vector must have shape (3,)."
        )
    return _normalize_vector(axis)


def _rotation_between_vectors(source: Any, target: Any) -> np.ndarray:
    source_vec = _normalize_vector(source)
    target_vec = _normalize_vector(target)
    cross = np.cross(source_vec, target_vec)
    cross_norm = float(np.linalg.norm(cross))
    dot = float(np.clip(np.dot(source_vec, target_vec), -1.0, 1.0))
    if cross_norm < 1.0e-8:
        if dot > 0.0:
            return np.eye(3, dtype=np.float64)
        helper = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(np.dot(source_vec, helper))) > 0.9:
            helper = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        axis = _normalize_vector(np.cross(source_vec, helper))
        return _rotation_matrix_from_axis_angle(axis, np.pi)
    axis = cross / cross_norm
    return _rotation_matrix_from_axis_angle(axis, float(np.arccos(dot)))


def _align_secondary_axis_around_primary(
    *,
    goal_rot: np.ndarray,
    primary_axis_world: Any,
    secondary_object_axis_local: Any,
    secondary_target_axis_world: Any,
) -> np.ndarray:
    primary_axis = _normalize_vector(primary_axis_world)
    current_secondary = goal_rot @ _normalize_vector(secondary_object_axis_local)
    target_secondary = _normalize_vector(secondary_target_axis_world)

    current_projected = _project_onto_plane(current_secondary, primary_axis)
    target_projected = _project_onto_plane(target_secondary, primary_axis)
    current_norm = float(np.linalg.norm(current_projected))
    target_norm = float(np.linalg.norm(target_projected))
    if current_norm < 1.0e-8 or target_norm < 1.0e-8:
        raise ValueError(
            "placement_kwargs.object_orientation secondary axes must not be parallel "
            "to the primary target axis."
        )
    current_projected /= current_norm
    target_projected /= target_norm

    cross = np.cross(current_projected, target_projected)
    sin_angle = float(np.dot(primary_axis, cross))
    cos_angle = float(np.clip(np.dot(current_projected, target_projected), -1.0, 1.0))
    angle = float(np.arctan2(sin_angle, cos_angle))
    return _rotation_matrix_from_axis_angle(primary_axis, angle) @ goal_rot


def _project_onto_plane(vector: Any, normal: Any) -> np.ndarray:
    vector_arr = to_numpy(vector).reshape(3)
    normal_arr = _normalize_vector(normal)
    return vector_arr - normal_arr * float(np.dot(vector_arr, normal_arr))


def _rotation_matrix_from_axis_angle(axis: Any, angle: float) -> np.ndarray:
    axis = _normalize_vector(axis)
    x, y, z = axis
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    one_c = 1.0 - c
    return np.array(
        [
            [c + x * x * one_c, x * y * one_c - z * s, x * z * one_c + y * s],
            [y * x * one_c + z * s, c + y * y * one_c, y * z * one_c - x * s],
            [z * x * one_c - y * s, z * y * one_c + x * s, c + z * z * one_c],
        ],
        dtype=np.float64,
    )


def _normalize_vector(vector: Any) -> np.ndarray:
    vec = to_numpy(vector).astype(np.float64).reshape(-1)
    if vec.shape != (3,):
        raise ValueError("Axis vector must have shape (3,).")
    norm = float(np.linalg.norm(vec))
    if norm < 1.0e-8:
        raise ValueError("Axis vector must be non-zero.")
    return vec / norm
