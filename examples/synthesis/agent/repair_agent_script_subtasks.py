"""修复没有保存 ``SUBTASKS_JSON`` 的旧版 Agent 生成脚本。

这个脚本只读取和重建 Python 文件，不会加载 Genesis 场景，也不会执行机器人
primitive。默认不会覆盖旧脚本，而是在旧脚本旁边生成 ``<文件名>_repaired.py``。

一、自动还原纯 pick/place 任务

    uv run python examples/synthesis/agent/repair_agent_script_subtasks.py \
        output/new_generate_scene/002_living_room/agent/20260711_180450/latest.py

上面的命令默认生成：

    output/new_generate_scene/002_living_room/agent/20260711_180450/\
latest_repaired.py

自动模式会读取旧脚本中的 ``PRIMITIVES_JSON``，根据 ``grasp_object``、
``put_on_region`` 和 ``put_into_region`` 还原一个或多个 ``pick_place`` subtask，
包括 source object、target container、target region 和 point goal。自动模式只接受
能够可靠判断为纯 pick/place 的 primitive 序列；遇到混合任务或不明确的工具时会
停止并提示使用 ``--subtasks-json``，不会猜测错误的 subtask 边界。

二、指定修复后的输出文件

    uv run python examples/synthesis/agent/repair_agent_script_subtasks.py \
        path/to/legacy.py \
        --output path/to/repaired.py

如果输出文件已经存在，需要显式允许覆盖：

    uv run python examples/synthesis/agent/repair_agent_script_subtasks.py \
        path/to/legacy.py \
        --output path/to/repaired.py \
        --force

三、为混合任务或无法自动推断的任务提供 subtask 元数据

    uv run python examples/synthesis/agent/repair_agent_script_subtasks.py \
        path/to/legacy.py \
        --subtasks-json path/to/subtasks.json

``subtasks.json`` 可以直接是列表，也可以是包含 ``subgoals`` 或 ``subtasks``
字段的对象。每个 subtask 至少要保存 Agent check 所需的信息，并且所有 subtask
的 ``primitives`` 按顺序展开后必须与旧脚本的 ``PRIMITIVES_JSON`` 完全一致：

    [
      {
        "id": "subtask_1",
        "instruction": "place the mug on the tray",
        "action": "pick_place",
        "resolved": {
          "source_object": "mug",
          "target_container": "tray",
          "target_region": ""
        },
        "depends_on": [],
        "primitives": [
          {"tool": "open_gripper", "params": {}}
        ]
      }
    ]

四、修复后的行为

修复脚本会使用当前 Agent script generator 重新生成标准脚本：

- 补充 ``SUBTASKS_JSON``，供最终态 subtask checker 使用；
- 让 ``run_task()`` 返回每个 primitive 的执行结果；
- 将 ``SCENE_YAML`` 重写为相对于修复后脚本目录的路径；
- 当旧绝对路径已经失效时，从旧脚本所在目录向上寻找同名 scene YAML；
- 保留原来的 ``TASK_TEXT``、``PRE_STEPS`` 和完整 primitive 序列。

五、运行修复后的最终态检查

    uv run python examples/synthesis/agent/check_agent_script.py \
        path/to/latest_repaired.py

需要显示 viewer 时：

    uv run python examples/synthesis/agent/check_agent_script.py \
        path/to/latest_repaired.py \
        --vis
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from unisis.synthesis.agent.runner_types import TaskAgentResult
from unisis.synthesis.agent.script import build_primitive_script

PLACEMENT_TOOLS = {"put_into_region", "put_on_region"}
AUTO_INFERENCE_TOOLS = {
    "open_gripper",
    "close_gripper",
    "grasp_object",
    "move_relative_pose",
    "put_into_region",
    "put_on_region",
    "settle",
}
REQUIRED_CONSTANTS = {"SCENE_YAML", "PRIMITIVES_JSON"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Restore subtask metadata in a legacy Agent-generated script."
    )
    parser.add_argument("script", type=Path, help="Legacy Agent-generated script.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Repaired script path. Defaults to <script>_repaired.py.",
    )
    parser.add_argument(
        "--subtasks-json",
        type=Path,
        default=None,
        help=(
            "Explicit subtask list for tasks that cannot be inferred. The file "
            "may contain a list or an object with a subgoals/subtasks field."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite --output if it already exists.",
    )
    return parser.parse_args()


def resolve_repo_path(path: str | Path) -> Path:
    resolved = Path(path).expanduser()
    if not resolved.is_absolute():
        resolved = REPO_ROOT / resolved
    return resolved.resolve()


def default_output_path(script_path: Path) -> Path:
    return script_path.with_name(f"{script_path.stem}_repaired.py")


def read_literal_constants(script_path: Path) -> dict[str, Any]:
    source = script_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(script_path))
    constants: dict[str, Any] = {}
    for node in tree.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        value_node = node.value
        if value_node is None:
            continue
        for target in targets:
            if not isinstance(target, ast.Name):
                continue
            try:
                constants[target.id] = ast.literal_eval(value_node)
            except (ValueError, TypeError):
                continue

    missing = sorted(REQUIRED_CONSTANTS - constants.keys())
    if missing:
        raise ValueError(
            f"Legacy script is missing literal constants: {', '.join(missing)}"
        )
    return constants


def load_json_list(raw: Any, *, name: str) -> list[Any]:
    value = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(value, list):
        raise ValueError(f"{name} must contain a JSON list.")
    return value


def primitive_params(primitive: dict[str, Any]) -> dict[str, Any]:
    params = primitive.get("params")
    return params if isinstance(params, dict) else {}


def extract_goal_point(params: dict[str, Any]) -> Any | None:
    direct = params.get("goal_point")
    if direct is not None:
        return direct
    placement_engine = params.get("placement_engine")
    if not isinstance(placement_engine, dict):
        return None
    point_goal = placement_engine.get("point_goal")
    if not isinstance(point_goal, dict):
        return None
    context = point_goal.get("context")
    if not isinstance(context, dict):
        return None
    return context.get("goal_point")


def infer_pick_place_subtasks(
    primitives: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    unsupported = sorted(
        {
            str(primitive.get("tool") or "")
            for primitive in primitives
            if str(primitive.get("tool") or "") not in AUTO_INFERENCE_TOOLS
        }
    )
    if unsupported:
        raise ValueError(
            "Automatic recovery only supports pure pick/place plans. "
            f"Ambiguous tools found: {', '.join(unsupported)}. "
            "Pass --subtasks-json instead."
        )

    placements = [
        (index, primitive)
        for index, primitive in enumerate(primitives)
        if str(primitive.get("tool") or "") in PLACEMENT_TOOLS
    ]
    if not placements:
        raise ValueError(
            "No placement primitive found, so subtask metadata cannot be "
            "recovered automatically. Pass --subtasks-json instead."
        )

    recovered: list[dict[str, Any]] = []
    starts: list[int] = []
    previous_placement_index = -1
    placement_details: list[tuple[str, str, str, dict[str, Any]]] = []
    for subtask_index, (placement_index, placement) in enumerate(placements, start=1):
        params = primitive_params(placement)
        source = str(params.get("grasped_object_name") or "").strip()
        target = str(params.get("target_object_name") or "").strip()
        if not source or not target:
            raise ValueError(
                f"Placement primitive {placement_index + 1} does not identify "
                "grasped_object_name and target_object_name."
            )

        matching_grasps = [
            index
            for index in range(previous_placement_index + 1, placement_index)
            if str(primitives[index].get("tool") or "") == "grasp_object"
            and str(primitive_params(primitives[index]).get("object_name") or "")
            == source
        ]
        if len(matching_grasps) != 1:
            raise ValueError(
                f"Could not uniquely match placement {placement_index + 1} "
                f"to one grasp_object({source!r}). Pass --subtasks-json instead."
            )

        starts.append(0 if subtask_index == 1 else matching_grasps[0])
        placement_details.append(
            (
                source,
                target,
                str(placement.get("tool") or ""),
                params,
            )
        )
        previous_placement_index = placement_index

    for index, (source, target, placement_tool, params) in enumerate(
        placement_details,
        start=1,
    ):
        start = starts[index - 1]
        end = starts[index] if index < len(starts) else len(primitives)
        resolved: dict[str, Any] = {
            "source_object": source,
            "target_container": target,
            "target_region": str(params.get("region") or ""),
        }
        goal_point = extract_goal_point(params)
        if goal_point is not None:
            resolved["goal_point"] = goal_point
        relation = "on" if placement_tool == "put_on_region" else "in"
        subtask_id = f"legacy_pick_place_{index}"
        recovered.append(
            {
                "id": subtask_id,
                "instruction": f"place {source} {relation} {target}",
                "action": "pick_place",
                "resolved": resolved,
                "depends_on": [] if index == 1 else [f"legacy_pick_place_{index - 1}"],
                "primitives": primitives[start:end],
            }
        )
    return recovered


def load_explicit_subtasks(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("subgoals", payload.get("subtasks"))
    if not isinstance(payload, list) or not all(
        isinstance(subtask, dict) for subtask in payload
    ):
        raise ValueError(
            "--subtasks-json must contain a subtask list or a subgoals/subtasks object."
        )
    return payload


def validate_subtasks(
    subtasks: list[dict[str, Any]],
    primitives: list[dict[str, Any]],
) -> None:
    flattened: list[Any] = []
    for index, subtask in enumerate(subtasks, start=1):
        subtask_primitives = subtask.get("primitives")
        if not isinstance(subtask_primitives, list):
            raise ValueError(f"Subtask {index}.primitives must be a list.")
        flattened.extend(subtask_primitives)
    if flattened != primitives:
        raise ValueError(
            "Flattened subtask primitives do not exactly match PRIMITIVES_JSON."
        )


def resolve_scene_path(scene_reference: str | Path, script_path: Path) -> Path:
    reference = Path(scene_reference).expanduser()
    candidates: list[Path] = []
    if reference.is_absolute():
        candidates.append(reference)
    else:
        candidates.extend((REPO_ROOT / reference, script_path.parent / reference))
    candidates.extend(parent / reference.name for parent in script_path.parent.parents)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"Could not resolve scene YAML {scene_reference!r} from {script_path}."
    )


def main() -> None:
    args = parse_args()
    script_path = resolve_repo_path(args.script)
    output_path = (
        resolve_repo_path(args.output)
        if args.output is not None
        else default_output_path(script_path)
    )
    if output_path.exists() and not args.force:
        raise FileExistsError(
            f"Output already exists: {output_path}. Pass --force to overwrite it."
        )

    constants = read_literal_constants(script_path)
    raw_primitives = load_json_list(
        constants["PRIMITIVES_JSON"],
        name="PRIMITIVES_JSON",
    )
    if not all(isinstance(primitive, dict) for primitive in raw_primitives):
        raise ValueError("PRIMITIVES_JSON entries must all be objects.")
    primitives: list[dict[str, Any]] = raw_primitives

    if args.subtasks_json is None:
        subtasks = infer_pick_place_subtasks(primitives)
        recovery_mode = "automatic pick_place inference"
    else:
        subtasks = load_explicit_subtasks(resolve_repo_path(args.subtasks_json))
        recovery_mode = f"explicit metadata from {args.subtasks_json}"
    validate_subtasks(subtasks, primitives)

    scene_path = resolve_scene_path(constants["SCENE_YAML"], script_path)
    task_text = str(constants.get("TASK_TEXT") or script_path.stem)
    pre_steps = int(constants.get("PRE_STEPS", 100))
    result = TaskAgentResult(
        success=True,
        attempts=0,
        last_plan={
            "task_summary": task_text,
            "subgoals": subtasks,
            "primitives": primitives,
        },
    )
    body = build_primitive_script(
        result,
        task_text=task_text,
        scene_yaml_path=scene_path,
        pre_steps=pre_steps,
        script_dir=output_path.parent,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(body, encoding="utf-8")

    print(f"Legacy script:  {script_path}")
    print(f"Recovery mode:  {recovery_mode}")
    print(f"Subtasks:       {len(subtasks)}")
    print(f"Repaired script: {output_path}")
    print("Check with:")
    print(f"uv run python examples/synthesis/agent/check_agent_script.py {output_path}")


if __name__ == "__main__":
    main()
