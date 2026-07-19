"""Atomic skill tools exposed to the task agent."""

from __future__ import annotations

import math
from copy import deepcopy
from typing import Any

from unisis.synthesis.agent.primitive_registry import (
    primitive_catalog,
    primitive_names,
)
from unisis.synthesis.utils import (
    UnisisBaseEnv,
    close_gripper,
    grasp_object,
    grasp_object_link,
    move_joint_relative_pose,
    move_relative_pose,
    open_gripper,
    put_into_region,
    put_on_region,
)

TOOL_NAMES: tuple[str, ...] = primitive_names()
TOOL_CATALOG: list[dict[str, Any]] = primitive_catalog()

AGENT_DEFAULT_NUM_WAYPOINTS = {
    "grasp_object": 150,
    "grasp_object_link": 150,
    "put_into_region": 180,
    "put_on_region": 180,
}


def _default_grasp_kwargs(
    *,
    grasp_engine: str = "world_center_up",
    pregrasp_offset: float = 0.0,
    world_top_inset: float = 0.0,
    closing_axis: str = "object_short_axis",
    width_clearance: float = 0.0,
    max_gripper_width: float = 0.0,
    local_aabb_approach_rotation_deg: float | None = None,
    local_aabb_center_offset: Any | None = None,
    local_aabb_direction: str | None = None,
    local_aabb_surface_offset: float | None = None,
    approach_axis: Any | None = None,
    approach_axis_frame: str | None = None,
    rim_depth: float | None = None,
    num_waypoints: int | None = AGENT_DEFAULT_NUM_WAYPOINTS["grasp_object"],
    approach_step_size: float | None = None,
    final_hold_ms: float | None = None,
) -> dict[str, Any]:
    grasp_engine = str(grasp_engine or "world_center_up")
    if grasp_engine not in {"world_center_up", "local_aabb", "rim"}:
        raise ValueError(
            "grasp_object params.grasp_engine must be 'world_center_up', "
            f"'local_aabb', or 'rim', got {grasp_engine!r}."
        )
    engine_context: dict[str, Any]
    if grasp_engine == "world_center_up":
        engine_context = {
            "world_top_inset": world_top_inset,
            "closing_axis": closing_axis,
        }
    elif grasp_engine == "local_aabb":
        engine_context = {}
        if local_aabb_approach_rotation_deg is not None:
            engine_context["local_aabb_approach_rotation_deg"] = (
                local_aabb_approach_rotation_deg
            )
        if local_aabb_center_offset is not None:
            engine_context["local_aabb_center_offset"] = local_aabb_center_offset
        if local_aabb_direction is not None:
            engine_context["local_aabb_direction"] = local_aabb_direction
        if local_aabb_surface_offset is not None:
            engine_context["local_aabb_surface_offset"] = local_aabb_surface_offset
        if approach_axis is not None:
            engine_context["approach_axis"] = approach_axis
        if approach_axis_frame is not None:
            engine_context["approach_axis_frame"] = approach_axis_frame
    else:
        engine_context = {
            "rim_axis": "+z",
            "rim_approach_mode": "top_down",
        }
        if rim_depth is not None:
            engine_context["rim_depth"] = rim_depth

    grasp_kwargs = {
        "grasp_context": {
            "pregrasp_offset": pregrasp_offset,
            "width_clearance": width_clearance,
            "max_gripper_width": max_gripper_width,
        },
        "grasp_engine": {
            grasp_engine: {
                "init": {},
                "context": engine_context,
            }
        },
    }
    grasp_kwargs["num_waypoints"] = int(num_waypoints)
    if approach_step_size is not None:
        grasp_kwargs["approach_step_size"] = approach_step_size
    if final_hold_ms is not None:
        grasp_kwargs["final_hold_ms"] = final_hold_ms
    return grasp_kwargs


def grasp_kwargs_from_params(params: dict[str, Any]) -> dict[str, Any]:
    return _default_grasp_kwargs(
        grasp_engine=str(params.get("grasp_engine") or "world_center_up"),
        pregrasp_offset=float(params.get("pregrasp_offset", 0.0)),
        world_top_inset=float(params.get("world_top_inset", 0.0)),
        closing_axis="object_short_axis",
        width_clearance=float(params.get("width_clearance", 0.0)),
        max_gripper_width=float(params.get("max_gripper_width", 0.0)),
        local_aabb_approach_rotation_deg=float(
            params["local_aabb_approach_rotation_deg"]
        )
        if params.get("local_aabb_approach_rotation_deg") is not None
        else None,
        local_aabb_center_offset=params.get("local_aabb_center_offset"),
        local_aabb_direction=str(params["local_aabb_direction"])
        if params.get("local_aabb_direction") is not None
        else None,
        local_aabb_surface_offset=float(params["local_aabb_surface_offset"])
        if params.get("local_aabb_surface_offset") is not None
        else None,
        approach_axis=params.get("approach_axis"),
        approach_axis_frame=str(params["approach_axis_frame"])
        if params.get("approach_axis_frame") is not None
        else None,
        rim_depth=float(params["rim_depth"])
        if params.get("rim_depth") is not None
        else None,
        num_waypoints=int(
            params.get(
                "num_waypoints",
                AGENT_DEFAULT_NUM_WAYPOINTS["grasp_object"],
            )
        ),
        approach_step_size=float(params["approach_step_size"])
        if params.get("approach_step_size") is not None
        else None,
        final_hold_ms=float(params["final_hold_ms"])
        if params.get("final_hold_ms") is not None
        else None,
    )


def _default_placement_kwargs(
    *,
    bottom_clearance: float = 0.0,
    preplace_offset: float = 0.0,
    num_waypoints: int | None = AGENT_DEFAULT_NUM_WAYPOINTS["put_into_region"],
    approach_step_size: float | None = None,
    final_hold_ms: float | None = None,
) -> dict[str, Any]:
    placement_kwargs = {
        "preplace_offset": preplace_offset,
        "approach_axis": "-z",
        "clearance": 0.0,
        "bottom_clearance": bottom_clearance,
        "settle_steps": 0,
    }
    placement_kwargs["num_waypoints"] = int(num_waypoints)
    if approach_step_size is not None:
        placement_kwargs["approach_step_size"] = approach_step_size
    if final_hold_ms is not None:
        placement_kwargs["final_hold_ms"] = final_hold_ms
    return placement_kwargs


def _parse_xy_offset(value: Any) -> tuple[float, float] | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        return (float(value[0]), float(value[1]))
    raise ValueError("xy_offset must be a length-2 list or tuple, e.g. [0.0, 0.0].")


def _point_goal_engine_from_params(
    params: dict[str, Any],
) -> dict[str, Any] | None:
    goal_point = params.get("goal_point")
    has_point_goal_options = any(
        params.get(key) is not None for key in ("goal_half_size", "snap_goal_to_mesh")
    )
    if goal_point is None:
        if has_point_goal_options:
            raise ValueError(
                "goal_half_size and snap_goal_to_mesh require params.goal_point"
            )
        return None

    engine_init: dict[str, Any] = {}
    if params.get("snap_goal_to_mesh") is not None:
        engine_init["snap_goal_to_mesh"] = bool(params["snap_goal_to_mesh"])

    engine_context: dict[str, Any] = {"goal_point": deepcopy(goal_point)}
    if params.get("goal_half_size") is not None:
        engine_context["goal_half_size"] = deepcopy(params["goal_half_size"])

    return {
        "point_goal": {
            "init": engine_init,
            "context": engine_context,
        }
    }


def placement_kwargs_from_params(params: dict[str, Any]) -> dict[str, Any]:
    placement_kwargs = _default_placement_kwargs(
        bottom_clearance=float(params.get("bottom_clearance", 0.0)),
        preplace_offset=float(params.get("preplace_offset", 0.0)),
        num_waypoints=int(
            params.get(
                "num_waypoints",
                AGENT_DEFAULT_NUM_WAYPOINTS["put_into_region"],
            )
        ),
        approach_step_size=float(params["approach_step_size"])
        if params.get("approach_step_size") is not None
        else None,
        final_hold_ms=float(params["final_hold_ms"])
        if params.get("final_hold_ms") is not None
        else None,
    )
    if "xy_offset" in params:
        xy_offset = _parse_xy_offset(params.get("xy_offset"))
        if xy_offset is not None:
            placement_kwargs["xy_offset"] = xy_offset
    if params.get("approach_axis") is not None:
        placement_kwargs["approach_axis"] = params["approach_axis"]
    if params.get("object_anchor") is not None:
        placement_kwargs["object_anchor"] = str(params["object_anchor"])
    if params.get("object_orientation") is not None:
        placement_kwargs["object_orientation"] = params["object_orientation"]
    placement_engine = params.get("placement_engine")
    point_goal_engine = _point_goal_engine_from_params(params)
    if placement_engine is not None:
        if not isinstance(placement_engine, dict) or not placement_engine:
            raise ValueError("placement_engine must be a non-empty mapping")
        if point_goal_engine is not None:
            raise ValueError(
                "Do not mix params.placement_engine with flat point-goal params; "
                "use one format only"
            )
        placement_kwargs["placement_engine"] = deepcopy(placement_engine)
    elif point_goal_engine is not None:
        placement_kwargs["placement_engine"] = point_goal_engine
    return placement_kwargs


def _parse_placement_region(params: dict[str, Any]) -> str | None:
    raw_region = params.get("region")
    if raw_region is not None and str(raw_region).strip():
        return str(raw_region).strip()
    return None


def _execute_placement_primitive(
    env: UnisisBaseEnv,
    *,
    tool: str,
    params: dict[str, Any],
    place_fn: Any,
) -> dict[str, Any]:
    grasped = params.get("grasped_object_name")
    target = params.get("target_object_name")
    if not grasped or not target:
        raise ValueError(f"{tool} requires grasped_object_name and target_object_name")
    placement_kwargs = placement_kwargs_from_params(params)
    region = _parse_placement_region(params)
    out = place_fn(
        env,
        grasped_object_name=str(grasped),
        target_object_name=str(target),
        region=region,
        placement_kwargs=deepcopy(placement_kwargs),
    )
    return {
        "tool": tool,
        "ok": True,
        "detail": {
            "grasped_object_name": grasped,
            "target_object_name": target,
            **out,
        },
    }


def execute_primitive(env: UnisisBaseEnv, primitive: dict[str, Any]) -> dict[str, Any]:
    """Run one agent primitive call. It must contain ``tool`` and optional ``params``."""
    tool = str(primitive.get("tool", "")).strip()
    params = (
        primitive.get("params") if isinstance(primitive.get("params"), dict) else {}
    )

    if tool not in TOOL_NAMES:
        raise ValueError(f"Unknown tool {tool!r}. Allowed: {TOOL_NAMES}")

    if tool == "open_gripper":
        out = open_gripper(env, settle_steps=int(params.get("settle_steps", 80)))
        return {"tool": tool, "ok": True, "detail": out}

    if tool == "close_gripper":
        out = close_gripper(
            env,
            grasp_force=params.get("grasp_force"),
            pre_force_steps=int(params.get("pre_force_steps", 500)),
            post_force_steps=int(params.get("post_force_steps", 200)),
            sustain_closed_steps=int(params.get("sustain_closed_steps", 400)),
        )
        return {"tool": tool, "ok": True, "detail": out}

    if tool == "grasp_object":
        object_name = params.get("object_name")
        if not object_name:
            raise ValueError("grasp_object requires params.object_name")
        grasp_kwargs = grasp_kwargs_from_params(params)
        out = grasp_object(env, str(object_name), grasp_kwargs=deepcopy(grasp_kwargs))
        return {
            "tool": tool,
            "ok": True,
            "detail": {
                "object_name": object_name,
                "grasp_engine": out.get("grasp_engine"),
                "candidate_points": _candidate_points(out),
                "pregrasp_pos": out.get("pregrasp_pos"),
                "grasp_pos": out.get("grasp_pos"),
                "gripper_state": out.get("gripper_state"),
            },
        }

    if tool == "grasp_object_link":
        object_name = params.get("object_name")
        link_name = params.get("link_name")
        if not object_name or not link_name:
            raise ValueError("grasp_object_link requires object_name and link_name")
        grasp_kwargs = _default_grasp_kwargs(
            grasp_engine=str(params.get("grasp_engine") or "world_center_up"),
            pregrasp_offset=float(params.get("pregrasp_offset", 0.0)),
            world_top_inset=float(params.get("world_top_inset", 0.0)),
            closing_axis=str(params.get("closing_axis") or "object_short_axis"),
            width_clearance=float(params.get("width_clearance", 0.0)),
            max_gripper_width=float(params.get("max_gripper_width", 0.0)),
            num_waypoints=int(
                params.get(
                    "num_waypoints",
                    AGENT_DEFAULT_NUM_WAYPOINTS["grasp_object_link"],
                )
            ),
            approach_step_size=float(params["approach_step_size"])
            if params.get("approach_step_size") is not None
            else None,
            final_hold_ms=float(params["final_hold_ms"])
            if params.get("final_hold_ms") is not None
            else None,
        )
        out = grasp_object_link(
            env,
            str(object_name),
            str(link_name),
            grasp_kwargs=deepcopy(grasp_kwargs),
        )
        return {
            "tool": tool,
            "ok": True,
            "detail": {
                "object_name": object_name,
                "link_name": link_name,
                "grasp_engine": out.get("grasp_engine"),
                "pregrasp_pos": out.get("pregrasp_pos"),
                "grasp_pos": out.get("grasp_pos"),
                "gripper_state": out.get("gripper_state"),
            },
        }

    if tool == "move_relative_pose":
        position = (
            float(params.get("dx", 0.0)),
            float(params.get("dy", 0.0)),
            float(params.get("dz", 0.0)),
        )
        grasped = params.get("grasped_object_name")
        orientation = params.get("orientation_deg")
        out = move_relative_pose(
            env,
            position=position,
            orientation=orientation,
            grasped_object_name=str(grasped) if grasped else None,
            cartesian_step_size=float(params.get("cartesian_step_size", 0.002)),
            num_waypoints=int(params.get("num_waypoints", 100)),
            final_hold_ms=float(params["final_hold_ms"])
            if params.get("final_hold_ms") is not None
            else None,
        )
        return {"tool": tool, "ok": True, "detail": {"position": position, **out}}

    if tool == "move_joint_relative_pose":
        joint_deltas_raw = params.get("joint_deltas")
        if isinstance(joint_deltas_raw, dict) and joint_deltas_raw:
            joint_deltas = {
                str(name): float(delta) for name, delta in joint_deltas_raw.items()
            }
        else:
            joint_name = params.get("joint_name")
            if not joint_name:
                raise ValueError(
                    "move_joint_relative_pose requires joint_deltas or joint_name"
                )
            if params.get("joint_delta_rad") is not None:
                delta = float(params["joint_delta_rad"])
            else:
                delta = math.radians(float(params.get("joint_delta_deg", 0.0)))
            joint_deltas = {str(joint_name): delta}
        out = move_joint_relative_pose(
            env,
            joint_deltas,
            num_waypoints=int(params.get("num_waypoints", 20)),
            control_mode=str(params.get("control_mode") or "position"),
        )
        return {
            "tool": tool,
            "ok": True,
            "detail": {"joint_deltas": joint_deltas, **out},
        }

    if tool == "put_into_region":
        return _execute_placement_primitive(
            env,
            tool=tool,
            params=params,
            place_fn=put_into_region,
        )

    if tool == "put_on_region":
        return _execute_placement_primitive(
            env,
            tool=tool,
            params=params,
            place_fn=put_on_region,
        )

    if tool == "settle":
        steps = int(params.get("steps", 0))
        env.step(steps)
        return {"tool": tool, "ok": True, "detail": {"steps": steps}}

    raise RuntimeError(f"Tool {tool!r} not implemented")


def _candidate_points(grasp_result: dict[str, Any]) -> dict[str, Any] | None:
    candidate_debug = grasp_result.get("candidate_debug")
    if not isinstance(candidate_debug, dict):
        return None
    return {
        "grasp_center_pos": candidate_debug.get("pos"),
        "pregrasp_center_pos": candidate_debug.get("pregrasp_pos"),
    }
