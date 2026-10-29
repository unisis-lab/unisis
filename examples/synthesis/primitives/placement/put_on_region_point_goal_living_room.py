"""
Place an object onto an explicit world-space goal point using PointGoalRegionEngine.

Loads the generated living-room scene, grasps the remote control, and places it
on the coffee table at ``task.goal_point`` from the scene YAML.

Run from the repository root:

    uv run python examples/synthesis/primitives/placement/put_on_region_point_goal_living_room.py

    uv run python examples/synthesis/primitives/placement/put_on_region_point_goal_living_room.py \\
        --scene-yaml output/generate_scene/001_living_room/scene.yaml -v
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from unisis.engine.config import Device
from unisis.synthesis.utils import (
    BaseEnvConfig,
    UnisisBaseEnv,
    close_gripper,
    grasp_object,
    move_relative_pose,
    open_gripper,
    put_on_region,
)

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_SCENE_YAML = (
    REPO_ROOT / "output" / "generate_scene" / "001_living_room" / "scene.yaml"
)

_SUPPORT_SURFACE_SUFFIXES = ("_top", "_surface")


def resolve_scene_yaml_path(scene_yaml: str) -> Path:
    path = Path(scene_yaml).expanduser()
    if path.is_file():
        return path.resolve()
    candidate = (REPO_ROOT / path).resolve()
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(f"Scene YAML not found: {scene_yaml!r}")


def load_task_block(scene_yaml_path: Path) -> dict[str, Any]:
    with open(scene_yaml_path, encoding="utf-8") as f:
        doc = yaml.safe_load(f) or {}
    task = doc.get("task")
    if not isinstance(task, dict):
        raise ValueError(f"No task block in scene YAML: {scene_yaml_path}")
    return task


def resolve_support_entity(shared_support_surface: str) -> str:
    name = str(shared_support_surface or "").strip()
    for suffix in _SUPPORT_SURFACE_SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def build_point_goal_placement_kwargs(
    goal_point: list[float] | tuple[float, float, float],
    *,
    goal_half_size: list[float] | tuple[float, float, float] | None = None,
) -> dict[str, Any]:
    context: dict[str, Any] = {
        "goal_point": [float(x) for x in goal_point],
    }
    if goal_half_size is not None:
        context["goal_half_size"] = [float(x) for x in goal_half_size]
    return {
        "budget": 1,
        "preplace_offset": 0.12,
        "approach_step_size": 0.002,
        "num_waypoints": 120,
        "settle_steps": 80,
        "clearance": 0.004,
        "bottom_clearance": 0.004,
        "object_anchor": "bottom_center",
        "placement_engine": {
            "point_goal": {
                "init": {"snap_goal_to_mesh": True},
                "context": context,
            }
        },
    }


def move_remote_to_goal_point(
    env: UnisisBaseEnv, task: dict[str, Any]
) -> dict[str, Any]:
    grasped_object = str(task["target_id"])
    goal_point = task["goal_point"]
    support_surface = resolve_support_entity(
        str(task.get("shared_support_surface") or "coffee_table")
    )

    open_gripper(env, settle_steps=60)
    grasp_object(
        env,
        grasped_object,
        grasp_kwargs={
            "grasp_context": {"pregrasp_offset": 0.18},
            "grasp_engine": {
                "world_center_up": {
                    "init": {},
                    "context": {
                        "world_top_inset": 0.004,
                        "closing_axis": "object_short_axis",
                    },
                },
            },
            "num_waypoints": 120,
        },
    )
    close_gripper(
        env,
        bound_object=grasped_object,
        pre_force_steps=120,
        post_force_steps=60,
    )
    move_relative_pose(
        env,
        position=(0.0, 0.0, 0.08),
        grasped_object_name=grasped_object,
    )
    result = put_on_region(
        env,
        grasped_object,
        support_surface,
        placement_kwargs=build_point_goal_placement_kwargs(goal_point),
    )
    open_gripper(env, bound_object=grasped_object)
    move_relative_pose(env, position=(0.0, 0.0, 0.08))
    return result


def _print_placement_result(result: dict[str, Any], *, task: dict[str, Any]) -> None:
    candidate = result["candidate"]
    print("[point_goal] task:", task.get("name"))
    print("[point_goal] description:", task.get("description"))
    print("[point_goal] support_surface:", result["target_object_name"])
    print("[point_goal] candidate:", getattr(candidate, "label", candidate))
    print(
        "[point_goal] requested goal_point:",
        np.round(task["goal_point"], 4),
    )
    print(
        "[point_goal] placement_point:",
        np.round(getattr(candidate, "placement_point"), 4),
    )
    print(
        "[point_goal] object_goal_pos:",
        np.round(result["object_goal_pos"], 4),
    )
    print(
        "[point_goal] path lengths:",
        f"preplace={result['preplace_path_length']}",
        f"approach={result['approach_path_length']}",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Grasp the remote control and place it on coffee_table using "
            "PointGoalRegionEngine and task.goal_point from the scene YAML."
        )
    )
    parser.add_argument(
        "--scene-yaml",
        default=str(DEFAULT_SCENE_YAML),
        help="Path to the living-room scene YAML (default: generate_scene bundle).",
    )
    parser.add_argument(
        "-v",
        "--vis",
        action="store_true",
        help="Show Genesis viewer.",
    )
    parser.add_argument(
        "--post-steps",
        type=int,
        default=400,
        help="Simulation steps after releasing the object.",
    )
    parser.add_argument(
        "--settle-steps",
        type=int,
        default=200,
        help="Physics settle steps after scene load.",
    )
    args = parser.parse_args()

    scene_path = resolve_scene_yaml_path(args.scene_yaml)
    task = load_task_block(scene_path)
    if "target_id" not in task or "goal_point" not in task:
        raise ValueError(
            f"task block must include target_id and goal_point: {scene_path}"
        )

    env = UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU,
            genesis_precision="32",
            show_viewer=args.vis,
            enable_unity_sync=False,
            target_update_hz=50.0,
            joint_path_final_hold_ms=100.0,
            reset_settle_steps=120,
            run_start_settle_steps=80,
            grasp_descent_control_mode="position",
        )
    )
    try:
        print(f"Scene: {scene_path}")
        print(f"Task:  {task.get('description', task.get('name', ''))}")
        env.load_scene_from_yaml(scene_path)
        env.step(args.settle_steps)
        result = move_remote_to_goal_point(env, task)
        _print_placement_result(result, task=task)
        env.step(args.post_steps)
    finally:
        env.close()


if __name__ == "__main__":
    main()
