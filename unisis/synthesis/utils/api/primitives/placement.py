from __future__ import annotations

from typing import Any

import numpy as np

from ...base_env import UnisisBaseEnv
from ...debug import update_grasp_debug_frames
from ...engines.grasp.geometry import (
    extract_entity_trimesh,
    invert_transform,
    make_transform,
    pose_from_transform,
    to_numpy,
)
from ...engines.placement import (
    ContainerVolumeRegionEngine,
    PlacementContext,
    PlacementRegionEngine,
    SitePlacementRegionEngine,
    SupportSurfaceRegionEngine,
)
from ...engines.placement.geometry import compute_object_anchor_local
from ..control import execute_joint_path

_DEFAULT_PLACEMENT_KWARGS: dict[str, Any] = {
    "budget": 1,
    "preplace_offset": 0.15,
    "approach_step_size": 0.002,
    "num_waypoints": 100,
    "settle_steps": 50,
    "clearance": 0.005,
    "bottom_clearance": 0.01,
    "xy_offset": (0.0, 0.0),
    "approach_axis": None,
    "object_anchor": "bottom_center",
    "placement_engine": None,
}
_PLACEMENT_KWARG_KEYS = set(_DEFAULT_PLACEMENT_KWARGS)
_ENGINE_FACTORIES = {
    "site": SitePlacementRegionEngine,
    "support_surface": SupportSurfaceRegionEngine,
    "container_volume": ContainerVolumeRegionEngine,
}

__all__ = ["put_into_region", "put_on_region"]


def put_into_region(
    env: UnisisBaseEnv,
    grasped_object_name: str,
    target_object_name: str | None = None,
    *,
    region_name: str | None = None,
    target_site_name: str | None = None,
    target_link_name: str | None = None,
    placement_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return _place_entity(
        env,
        grasped_object_name,
        target_object_name,
        relation="in",
        region_name=region_name,
        target_site_name=target_site_name,
        target_link_name=target_link_name,
        placement_kwargs=placement_kwargs,
    )


def put_on_region(
    env: UnisisBaseEnv,
    grasped_object_name: str,
    target_object_name: str | None = None,
    *,
    region_name: str | None = None,
    target_site_name: str | None = None,
    target_link_name: str | None = None,
    placement_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return _place_entity(
        env,
        grasped_object_name,
        target_object_name,
        relation="on",
        region_name=region_name,
        target_site_name=target_site_name,
        target_link_name=target_link_name,
        placement_kwargs=placement_kwargs,
    )


def _place_entity(
    env: UnisisBaseEnv,
    grasped_object_name: str,
    target_object_name: str | None,
    *,
    relation: str,
    region_name: str | None = None,
    target_site_name: str | None = None,
    target_link_name: str | None = None,
    placement_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    relation = relation.strip().lower()
    if relation not in {"in", "on"}:
        raise ValueError("relation must be 'in' or 'on'.")

    placement_kwargs = _normalize_placement_kwargs(placement_kwargs)
    target_object_name, target_site_name = _resolve_target_and_site_names(
        env,
        target_object_name=target_object_name,
        region_name=region_name,
        target_site_name=target_site_name,
    )
    if target_object_name is None:
        raise ValueError(
            "target_object_name is required unless region_name can be resolved to a registered target object."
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

    engine = _build_placement_engine(
        relation=relation,
        target_site_name=target_site_name,
        region_name=region_name,
        placement_kwargs=placement_kwargs,
    )
    context = PlacementContext(
        relation=relation,
        budget=int(placement_kwargs["budget"]),
        target_object_name=target_object_name,
        target_site_name=target_site_name,
        target_link_name=target_link_name,
        region_name=region_name,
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
        },
    )
    candidates = engine.run(object_mesh, target_mesh, context)
    if not candidates:
        raise RuntimeError(
            f"No placement region candidates generated for {grasped_object_name!r} -> {target_object_name!r}."
        )
    candidate = candidates[0]

    object_anchor_local = compute_object_anchor_local(
        object_mesh,
        object_anchor=str(placement_kwargs["object_anchor"]),
    )
    object_goal_quat = to_numpy(grasped_object.get_quat()).reshape(-1)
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

    update_grasp_debug_frames(
        env,
        robot_target_pos=preplace_hand_pos,
        robot_target_quat=preplace_hand_quat,
    )
    env.step()

    attached_entity = env.resolve_backend_entity(grasped_object)
    preplace_path = robot_adapter.plan_to_pose(
        target_pos=preplace_hand_pos,
        target_quat=preplace_hand_quat,
        open_width=0.0,
        # attached_entity=attached_entity,
        num_waypoints=int(placement_kwargs["num_waypoints"]),
    )
    preplace_execution = execute_joint_path(env, preplace_path)

    update_grasp_debug_frames(
        env,
        robot_target_pos=goal_hand_pos,
        robot_target_quat=goal_hand_quat,
    )
    env.step()
    approach_path = robot_adapter.cartesian_push_to_pose(
        target_pos=goal_hand_pos,
        target_quat=goal_hand_quat,
        open_width=0.0,
        step_size=float(placement_kwargs["approach_step_size"]),
    )
    approach_execution = execute_joint_path(
        env,
        approach_path,
        final_hold_ms=0,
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
        "target_site_name": target_site_name,
        "target_link_name": target_link_name,
        "region_name": region_name,
        "placement_kwargs": placement_kwargs,
        "object_anchor_local": object_anchor_local,
        "object_goal_pos": object_goal_pos,
        "object_goal_quat": object_goal_quat,
        "object_preplace_pos": object_preplace_pos,
        "preplace_path": preplace_path,
        "preplace_path_length": len(preplace_path),
        "preplace_execution": preplace_execution,
        "approach_path": approach_path,
        "approach_path_length": len(approach_path),
        "approach_execution": approach_execution,
        "target_pos": goal_hand_pos,
        "target_quat": goal_hand_quat,
        "gripper_state": "unchanged",
        "settle_steps": settle_steps,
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


def _resolve_target_and_site_names(
    env: UnisisBaseEnv,
    *,
    target_object_name: str | None,
    region_name: str | None,
    target_site_name: str | None,
) -> tuple[str | None, str | None]:
    if region_name is None:
        return target_object_name, target_site_name

    entity_names = sorted(
        getattr(env, "entities_by_name", {}).keys(),
        key=len,
        reverse=True,
    )
    for entity_name in entity_names:
        prefix = f"{entity_name}_"
        if region_name == entity_name:
            return target_object_name or entity_name, target_site_name
        if region_name.startswith(prefix):
            inferred_site_name = region_name[len(prefix) :]
            return (
                target_object_name or entity_name,
                target_site_name or inferred_site_name,
            )
    return target_object_name, target_site_name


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


def _build_placement_engine(
    *,
    relation: str,
    target_site_name: str | None,
    region_name: str | None,
    placement_kwargs: dict[str, Any],
) -> PlacementRegionEngine:
    engine_specs = placement_kwargs.get("placement_engine")
    if engine_specs is None:
        if target_site_name is not None or region_name is not None:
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
        if not isinstance(engine_init, dict):
            raise ValueError(
                f"placement_kwargs['placement_engine'][{engine_name!r}]['init'] must be a mapping."
            )
        engines.append(engine_factory(**engine_init))
    return PlacementRegionEngine(engines)
