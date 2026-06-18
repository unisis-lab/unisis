"""Atomic skill tools exposed to the task agent."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from unisis.synthesis.utils import (
    UnisisBaseEnv,
    close_gripper,
    grasp_object,
    move_relative_pose,
    open_gripper,
    put_into_region,
)

TOOL_NAMES: tuple[str, ...] = (
    "open_gripper",
    "close_gripper",
    "grasp_object",
    "move_relative_pose",
    "put_into_region",
    "settle",
)

# JSON schema excerpt for LLM prompts (not enforced by a formal validator).
TOOL_CATALOG: list[dict[str, Any]] = [
    {
        "name": "open_gripper",
        "description": "Open gripper before a new grasp.",
        "params": {},
    },
    {
        "name": "grasp_object",
        "description": "Approach and grasp (top-down; closing axis auto from object short axis).",
        "params": {
            "object_name": "string, required",
            "pregrasp_offset": "float meters above grasp (code default 0; you must suggest a try value)",
            "world_top_inset": "float meters below object top (code default 0; you must suggest a try value)",
            "width_clearance": "float (code default 0; you must suggest a try value)",
            "max_gripper_width": "float meters (code default 0; you must suggest a try value)",
        },
    },
    {
        "name": "close_gripper",
        "description": "Close gripper after grasp_object (contact/friction only).",
        "params": {},
    },
    {
        "name": "move_relative_pose",
        "description": "Move end-effector by world-frame delta; optional orientation change.",
        "params": {
            "dx": "float meters",
            "dy": "float meters",
            "dz": "float meters",
            "orientation_deg": "optional [roll, pitch, yaw] Euler degrees in world frame",
            "grasped_object_name": "optional, for collision-aware lift while grasped",
        },
    },
    {
        "name": "put_into_region",
        "description": "Place grasped object into a container region; auto-opens gripper when done.",
        "params": {
            "grasped_object_name": "string, required",
            "target_object_name": "string, required (e.g. basket_1)",
            "region": "string, default contain_region",
            "bottom_clearance": "float (code default 0; you must suggest a try value)",
            "preplace_offset": "float (code default 0; you must suggest a try value)",
        },
    },
    {
        "name": "settle",
        "description": "Run simulation steps to let physics settle.",
        "params": {"steps": "int (code default 0; you must suggest a try value)"},
    },
]


def _default_grasp_kwargs(
    *,
    pregrasp_offset: float = 0.0,
    world_top_inset: float = 0.0,
    closing_axis: str = "object_short_axis",
    width_clearance: float = 0.0,
    max_gripper_width: float = 0.0,
) -> dict[str, Any]:
    return {
        "grasp_context": {
            "pregrasp_offset": pregrasp_offset,
            "width_clearance": width_clearance,
            "max_gripper_width": max_gripper_width,
        },
        "grasp_engine": {
            "world_center_up": {
                "init": {},
                "context": {
                    "world_top_inset": world_top_inset,
                    "closing_axis": closing_axis,
                },
            }
        },
    }


def _default_placement_kwargs(
    *,
    bottom_clearance: float = 0.0,
    preplace_offset: float = 0.0,
) -> dict[str, Any]:
    return {
        "preplace_offset": preplace_offset,
        "approach_axis": "-z",
        "clearance": 0.0,
        "bottom_clearance": bottom_clearance,
        "settle_steps": 0,
    }


def execute_tool(env: UnisisBaseEnv, step: dict[str, Any]) -> dict[str, Any]:
    """Run one agent plan step. ``step`` must contain ``tool`` and optional ``params``."""
    tool = str(step.get("tool", "")).strip()
    params = step.get("params") if isinstance(step.get("params"), dict) else {}

    if tool not in TOOL_NAMES:
        raise ValueError(f"Unknown tool {tool!r}. Allowed: {TOOL_NAMES}")

    if tool == "open_gripper":
        out = open_gripper(env)
        return {"tool": tool, "ok": True, "detail": out}

    if tool == "close_gripper":
        out = close_gripper(env)
        return {"tool": tool, "ok": True, "detail": out}

    if tool == "grasp_object":
        object_name = params.get("object_name")
        if not object_name:
            raise ValueError("grasp_object requires params.object_name")
        grasp_kwargs = _default_grasp_kwargs(
            pregrasp_offset=float(params.get("pregrasp_offset", 0.0)),
            world_top_inset=float(params.get("world_top_inset", 0.0)),
            closing_axis="object_short_axis",
            width_clearance=float(params.get("width_clearance", 0.0)),
            max_gripper_width=float(params.get("max_gripper_width", 0.0)),
        )
        out = grasp_object(env, str(object_name), grasp_kwargs=deepcopy(grasp_kwargs))
        return {
            "tool": tool,
            "ok": True,
            "detail": {
                "object_name": object_name,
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
        )
        return {"tool": tool, "ok": True, "detail": {"position": position, **out}}

    if tool == "put_into_region":
        grasped = params.get("grasped_object_name")
        target = params.get("target_object_name")
        if not grasped or not target:
            raise ValueError(
                "put_into_region requires grasped_object_name and target_object_name"
            )
        placement_kwargs = _default_placement_kwargs(
            bottom_clearance=float(params.get("bottom_clearance", 0.0)),
            preplace_offset=float(params.get("preplace_offset", 0.0)),
        )
        out = put_into_region(
            env,
            grasped_object_name=str(grasped),
            target_object_name=str(target),
            region=str(params.get("region", "contain_region")),
            placement_kwargs=deepcopy(placement_kwargs),
        )
        release = open_gripper(env)
        return {
            "tool": tool,
            "ok": True,
            "detail": {
                "grasped_object_name": grasped,
                "target_object_name": target,
                "auto_released": True,
                "release": release,
                **out,
            },
        }

    if tool == "settle":
        steps = int(params.get("steps", 0))
        env.step(steps)
        return {"tool": tool, "ok": True, "detail": {"steps": steps}}

    raise RuntimeError(f"Tool {tool!r} not implemented")
