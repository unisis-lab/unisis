from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    from .llm_sim.generator import generate_subtask_api_code
    from .llm_sim.query import OpenAIClient
    from .llm_sim.schema import SceneSpec, SubtaskSpec, TaskSpec
except ImportError:
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from unisis.synthesis.llm_sim.generator import generate_subtask_api_code
    from unisis.synthesis.llm_sim.query import OpenAIClient
    from unisis.synthesis.llm_sim.schema import SceneSpec, SubtaskSpec, TaskSpec


def _default_scene() -> SceneSpec:
    return SceneSpec(
        name="tabletop_grasp_cube",
        summary="A Franka robot grasps a cube on a tabletop.",
        objects=[
            {
                "name": "cube",
                "type": "box",
                "position": [0.5, 0.0, 0.025],
            }
        ],
    )


def _default_task(scene_name: str) -> TaskSpec:
    return TaskSpec(
        name="grasp cube",
        goal="Grasp the cube with the Franka gripper.",
        scene_name=scene_name,
        success_criteria=["The robot grasps the cube stably."],
    )


def _default_subtask() -> SubtaskSpec:
    return SubtaskSpec(
        id="grasp_cube",
        title="Grasp the cube",
        description="Use the available synthesis APIs to grasp the cube.",
        required_objects=["cube"],
        success_criteria=["The cube is grasped by the gripper."],
    )


def _load_json_file(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load_scene(path: str | None) -> SceneSpec:
    if path is None:
        return _default_scene()
    payload = _load_json_file(path)
    return SceneSpec(
        name=payload["name"],
        summary=payload["summary"],
        objects=list(payload.get("objects", [])),
        constraints=list(payload.get("constraints", [])),
        metadata=dict(payload.get("metadata", {})),
    )


def _load_task(path: str | None, scene_name: str) -> TaskSpec:
    if path is None:
        return _default_task(scene_name)
    payload = _load_json_file(path)
    return TaskSpec(
        name=payload["name"],
        goal=payload["goal"],
        scene_name=payload.get("scene_name", scene_name),
        subtasks=[],
        success_criteria=list(payload.get("success_criteria", [])),
        metadata=dict(payload.get("metadata", {})),
    )


def _load_subtask(path: str | None) -> SubtaskSpec:
    if path is None:
        return _default_subtask()
    payload = _load_json_file(path)
    return SubtaskSpec(
        id=payload["id"],
        title=payload["title"],
        description=payload["description"],
        success_criteria=list(payload.get("success_criteria", [])),
        required_objects=list(payload.get("required_objects", [])),
        metadata=dict(payload.get("metadata", {})),
    )


def _default_runtime_path() -> Path:
    return Path(__file__).resolve().parent / "run.py"


def _default_output_path(subtask: SubtaskSpec) -> Path:
    safe_name = subtask.id.strip() or "generated_subtask"
    return _default_output_dir() / "code" / f"{safe_name}.py"


def _default_output_dir() -> Path:
    timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    return Path(__file__).resolve().parent / "generated" / timestamp


def _write_trace_artifacts(
    output_dir: Path,
    scene: SceneSpec,
    task: TaskSpec,
    subtask: SubtaskSpec,
    code_path: Path,
    trace: Any,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    inputs_dir = output_dir / "inputs"
    prompts_dir = output_dir / "prompts"
    responses_dir = output_dir / "responses"
    meta_dir = output_dir / "meta"
    code_dir = output_dir / "code"

    for directory in (inputs_dir, prompts_dir, responses_dir, meta_dir, code_dir):
        directory.mkdir(parents=True, exist_ok=True)

    (inputs_dir / "scene.json").write_text(
        json.dumps(scene.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (inputs_dir / "task.json").write_text(
        json.dumps(task.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (inputs_dir / "subtask.json").write_text(
        json.dumps(subtask.to_dict(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (prompts_dir / "system_prompt.txt").write_text(
        trace.system_prompt,
        encoding="utf-8",
    )
    (prompts_dir / "user_prompt.txt").write_text(trace.user_prompt, encoding="utf-8")
    (responses_dir / "raw_response.txt").write_text(
        trace.query_result.text,
        encoding="utf-8",
    )
    (responses_dir / "parsed_response.json").write_text(
        json.dumps(trace.parsed_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (meta_dir / "request.json").write_text(
        json.dumps(trace.query_result.request, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (meta_dir / "response_metadata.json").write_text(
        json.dumps(
            trace.query_result.response, indent=2, ensure_ascii=False, default=str
        ),
        encoding="utf-8",
    )
    (meta_dir / "artifacts.json").write_text(
        json.dumps(
            {
                "stage": trace.stage,
                "generated_code_path": str(code_path),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Python API code for a subtask using an LLM."
    )
    parser.add_argument(
        "--scene-file", type=str, help="Path to a JSON file describing the scene."
    )
    parser.add_argument(
        "--task-file", type=str, help="Path to a JSON file describing the task."
    )
    parser.add_argument(
        "--subtask-file", type=str, help="Path to a JSON file describing the subtask."
    )
    parser.add_argument(
        "--runtime-path",
        type=str,
        default=str(_default_runtime_path()),
        help="Path to the runtime Python file used as execution context.",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        help="Path to write the generated Python function file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        help="Directory to store prompts, metadata, and generated code artifacts.",
    )
    parser.add_argument("--model", type=str, help="Optional model override.")
    args = parser.parse_args()

    scene = _load_scene(args.scene_file)
    task = _load_task(args.task_file, scene.name)
    subtask = _load_subtask(args.subtask_file)
    output_dir = Path(args.output_dir) if args.output_dir else _default_output_dir()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = (
        Path(args.output_path)
        if args.output_path
        else output_dir / "code" / f"{subtask.id.strip() or 'generated_subtask'}.py"
    )

    client = OpenAIClient()
    code_spec, trace = generate_subtask_api_code(
        client,
        scene,
        task,
        subtask,
        runtime_path=args.runtime_path,
        save_path=output_path,
        model=args.model,
    )
    _write_trace_artifacts(output_dir, scene, task, subtask, output_path, trace)

    print(f"Generated function: {code_spec.function_name}")
    print(f"Saved to: {output_path}")
    print(f"Artifacts saved to: {output_dir}")
    if code_spec.summary:
        print(f"Summary: {code_spec.summary}")


if __name__ == "__main__":
    main()
