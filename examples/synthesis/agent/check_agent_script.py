"""Run an Agent-generated task and perform only the Agent subtask checks.

Example:
    uv run python examples/synthesis/agent/check_agent_script.py \
        output/new_generate_scene/002_living_room/agent/20260711_180450/latest.py \
        --vis

The generated primitive sequence is executed without primitive checks. After the
full task finishes, each recorded subtask is evaluated with the same
``evaluate_subtask`` dispatcher used by ``TaskAgentRunner``. LIBERO goal checks
are not run.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from unisis.engine.config import Device
from unisis.synthesis.agent import evaluate_final_subtasks
from unisis.synthesis.utils import BaseEnvConfig, UnisisBaseEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Execute an Agent-generated script, then run only its Agent subtask checks."
        )
    )
    parser.add_argument(
        "script",
        type=Path,
        help="Agent-generated Python script containing SUBTASKS_JSON.",
    )
    parser.add_argument(
        "-v",
        "--vis",
        action="store_true",
        help="Enable the simulator viewer.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Genesis random seed.",
    )
    parser.add_argument(
        "--settle-steps",
        type=int,
        default=10,
        help="Simulation steps before the final subtask checks. Defaults to 10.",
    )
    parser.add_argument(
        "--viewer-steps",
        type=int,
        default=1000,
        help="Extra viewer steps after checking when --vis is set. Defaults to 1000.",
    )
    return parser.parse_args()


def resolve_repo_path(path: str | Path) -> Path:
    resolved = Path(path).expanduser()
    if not resolved.is_absolute():
        resolved = REPO_ROOT / resolved
    return resolved.resolve()


def resolve_scene_path(scene_reference: str | Path, script_path: Path) -> Path:
    scene_path = Path(scene_reference).expanduser()
    if not scene_path.is_absolute():
        scene_path = script_path.parent / scene_path
    return scene_path.resolve()


def load_agent_script(script_path: Path) -> ModuleType:
    safe_stem = script_path.stem.replace(".", "_")
    module_name = f"_agent_subtask_check_{abs(hash(script_path))}_{safe_stem}"
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load Agent script: {script_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    for name in ("SCENE_YAML", "PRIMITIVES_JSON", "SUBTASKS_JSON"):
        if not hasattr(module, name):
            raise AttributeError(
                f"{script_path} does not define {name}. Regenerate the Agent "
                "script with the current script generator."
            )
    if not callable(getattr(module, "run_task", None)):
        raise AttributeError(f"{script_path} does not define callable run_task().")
    return module


def load_json_list(raw: Any, *, name: str) -> list[Any]:
    try:
        value = json.loads(str(raw))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{name} is not valid JSON: {exc}") from exc
    if not isinstance(value, list):
        raise ValueError(f"{name} must contain a JSON list.")
    return value


def validate_flattened_primitives(
    script_primitives: list[Any],
    subtasks: list[Any],
) -> None:
    subtask_primitives: list[Any] = []
    for index, subtask in enumerate(subtasks, start=1):
        if not isinstance(subtask, dict):
            raise ValueError(f"Subtask {index} must be a JSON object.")
        primitives = subtask.get("primitives") or []
        if not isinstance(primitives, list):
            raise ValueError(f"Subtask {index}.primitives must be a list.")
        subtask_primitives.extend(primitives)
    if script_primitives != subtask_primitives:
        raise ValueError(
            "PRIMITIVES_JSON does not match the flattened primitives in "
            "SUBTASKS_JSON. Regenerate the Agent script."
        )


def print_final_evaluation(final_evaluation: dict[str, Any]) -> None:
    for record in final_evaluation["subtasks"]:
        evaluation = record["evaluation"]
        status = "PASS" if record["success"] else "FAIL"
        print(
            f"[{status}] subtask {record['index']}/{final_evaluation['total']} "
            f"{record['action']} {record['instruction']}"
        )
        print(json.dumps(evaluation, ensure_ascii=False, indent=2))
    print(
        "Subtask checks: "
        f"{final_evaluation['passed']}/{final_evaluation['total']} passed"
    )


def main() -> int:
    args = parse_args()
    script_path = resolve_repo_path(args.script)
    module = load_agent_script(script_path)
    scene_path = resolve_scene_path(module.SCENE_YAML, script_path)
    script_primitives = load_json_list(module.PRIMITIVES_JSON, name="PRIMITIVES_JSON")
    subtasks = load_json_list(module.SUBTASKS_JSON, name="SUBTASKS_JSON")
    validate_flattened_primitives(script_primitives, subtasks)

    env = UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU,
            genesis_precision="32",
            genesis_init_kwargs={"seed": args.seed} if args.seed is not None else {},
            show_viewer=args.vis,
            enable_unity_sync=False,
            target_update_hz=50.0,
            joint_path_final_hold_ms=100.0,
            reset_settle_steps=280,
            run_start_settle_steps=180,
            post_perturb_settle_steps=80,
            grasp_descent_control_mode="position",
        )
    )
    try:
        print(f"Script: {script_path}")
        print(f"Scene:  {scene_path}")
        print(f"Task:   {getattr(module, 'TASK_TEXT', '')}")
        env.load_scene_from_yaml(scene_path)
        env.step(int(getattr(module, "PRE_STEPS", 100)))

        primitive_results = module.run_task(env)
        if not isinstance(primitive_results, list):
            raise TypeError(
                "Agent script run_task() must return primitive result list. "
                "Regenerate the Agent script with the current script generator."
            )
        if len(primitive_results) != len(script_primitives):
            raise ValueError(
                "run_task() returned an unexpected number of primitive results: "
                f"{len(primitive_results)} != {len(script_primitives)}."
            )

        final_evaluation = evaluate_final_subtasks(
            env,
            subtasks=subtasks,
            primitive_results=primitive_results,
            settle_steps=args.settle_steps,
        )
        print_final_evaluation(final_evaluation)
        if args.vis:
            env.step(max(0, args.viewer_steps))
        return 0 if final_evaluation["success"] else 1
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
