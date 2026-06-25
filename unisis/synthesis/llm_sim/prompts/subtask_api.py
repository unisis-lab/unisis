from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SUBTASK_API_SYSTEM_PROMPT = """
You write Python helper functions that execute one subtask using unisis synthesis APIs.
Return valid JSON only.
Prefer high-level APIs from unisis.synthesis.utils.api over low-level simulator code.
Generate a single Python function that can be dynamically loaded by the runtime.
""".strip()

API_REFERENCE = """
Available high-level APIs from unisis.synthesis.utils.api:
- grasp_object(env, name, grasp_kwargs=None)
- grasp_object_link(env, object_name, link_name, grasp_kwargs=None)
- move_to_contact(env, grasped_object_name, target_object_name, target_link_name=None, contact_mode="axis_to_hole", max_approach_distance=0.05, grasped_shape_engine=None, target_shape_engine=None, contact_kwargs=None)
- put_into_region(env, grasped_object_name, target_object_name, region=None, target_link_name=None, placement_kwargs=None)
- put_on_region(env, grasped_object_name, target_object_name, region=None, target_link_name=None, placement_kwargs=None)
- move_relative_pose(env, position=None, orientation=None, frame="world", planner="cartesian_push", grasped_object_name=None, cartesian_step_size=0.002, num_waypoints=100, final_hold_ms=None)
- move_to_pose(env, position=None, orientation=None, grasped_object_name=None)
- open_gripper(env, gripper_width=None, bound_object=None, settle_steps=80)
- close_gripper(env, gripper_width=None, bound_object=None, pre_force_steps=500, post_force_steps=200, sustain_closed_steps=400)
- put_into_region/put_on_region move a currently grasped object to a placement region but do not open the gripper; call open_gripper explicitly after placement.
- region is the MJCF site name on target_object_name (for example region="cook_region"); omit region to use mesh-based placement heuristics.
- placement_kwargs for put_into_region/put_on_region should usually be omitted. Supported keys: budget, preplace_offset, approach_step_size, num_waypoints, final_hold_ms, settle_steps, clearance, bottom_clearance, xy_offset, approach_axis, object_anchor, object_orientation, debug_set_object_goal_pose, placement_engine.
- grasp_kwargs for grasp_object/grasp_object_link must use strict schema:
  - top-level keys: num_waypoints, approach_step_size, final_hold_ms, grasp_context, grasp_engine
  - grasp_context keys: budget, pregrasp_offset, width_clearance, max_gripper_width, min_gripper_width, random_seed, dedup_pos_tol, dedup_rot_tol_deg, dedup_width_tol
  - grasp_engine is a non-empty mapping: {engine_name: {"init": {...}, "context": {...}}}
  - unknown keys cause errors; do not emit legacy fields.
- Only the primitives listed above are confirmed implemented right now.
- Many exported query helpers are still placeholders; do not rely on them unless explicitly provided in the prompt.
""".strip()


def _examples_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "examples" / "subtask_api"


def load_subtask_api_examples(limit: int | None = None) -> list[dict[str, str]]:
    examples: list[dict[str, str]] = []
    for example_path in sorted(_examples_dir().rglob("*.py")):
        examples.append(
            {
                "path": str(example_path),
                "source": example_path.read_text(encoding="utf-8"),
            }
        )
        if limit is not None and len(examples) >= limit:
            break
    return examples


def build_subtask_api_prompt(
    *,
    scene_payload: dict[str, Any],
    task_payload: dict[str, Any],
    subtask_payload: dict[str, Any],
    runtime_source: str | None = None,
    examples: list[dict[str, str]] | None = None,
) -> str:
    prompt_parts = [
        "Generate Python code that implements the given subtask using the runtime.",
        "Scene:",
        json.dumps(scene_payload, indent=2, ensure_ascii=True),
        "",
        "Task:",
        json.dumps(task_payload, indent=2, ensure_ascii=True),
        "",
        "Subtask:",
        json.dumps(subtask_payload, indent=2, ensure_ascii=True),
        "",
        API_REFERENCE,
    ]

    if runtime_source:
        prompt_parts.extend(
            [
                "",
                "Runtime loader/executor:",
                "```python",
                runtime_source,
                "```",
            ]
        )

    if examples:
        prompt_parts.append("")
        prompt_parts.append("Python examples:")
        for index, example in enumerate(examples, start=1):
            prompt_parts.extend(
                [
                    f"Example {index}: {example['path']}",
                    "```python",
                    example["source"],
                    "```",
                ]
            )

    prompt_parts.extend(
        [
            "",
            "Return a JSON object with keys:",
            "- function_name",
            "- summary",
            "- code",
            "- metadata",
            "",
            "The code should define exactly one Python function matching function_name.",
            "The generated function must accept a single argument: env.",
        ]
    )

    return "\n".join(prompt_parts)
