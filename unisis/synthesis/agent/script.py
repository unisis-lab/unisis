"""Write a standalone primitive execution script after an agent run."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from unisis.synthesis.agent.runner_types import TaskAgentResult

_DEFAULT_SCRIPT_DIR = Path(__file__).resolve().parents[3] / "output" / "agent_scripts"


def _safe_stem(text: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", text.strip())
    stem = stem.strip("._")
    return stem or "agent_primitives"


def _json_literal(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, indent=2, sort_keys=True)


def _json_literal_utf8(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)


def _multiline_string_literal(value: str) -> str:
    if '"""' not in value:
        return f'"""\n{value}\n"""'
    if "'''" not in value:
        return f"'''\n{value}\n'''"
    return repr(value)


def _scene_yaml_reference(scene_yaml_path: Path, script_dir: Path) -> str:
    """Return a portable scene path relative to the generated script directory."""
    scene_path = scene_yaml_path.expanduser().resolve()
    output_path = script_dir.expanduser().resolve()
    return Path(os.path.relpath(scene_path, output_path)).as_posix()


def build_primitive_script(
    result: TaskAgentResult,
    *,
    task_text: str,
    scene_yaml_path: Path,
    pre_steps: int,
    script_dir: Path | None = None,
) -> str:
    """Build a runnable Python script from the agent's final primitive plan."""
    primitives = (result.last_plan or {}).get("primitives") or []
    subtasks = (result.last_plan or {}).get("subgoals") or []
    primitives_json = _json_literal_utf8(primitives)
    subtasks_json = _json_literal_utf8(subtasks)
    scene_yaml_reference = (
        _scene_yaml_reference(scene_yaml_path, script_dir)
        if script_dir is not None
        else str(scene_yaml_path)
    )
    body = f"""from __future__ import annotations

import argparse
import json
from pathlib import Path

from unisis.engine.config import Device
from unisis.synthesis.agent.tools import execute_primitive
from unisis.synthesis.utils import BaseEnvConfig, UnisisBaseEnv
from unisis.synthesis.utils.libero_goal_checker import print_libero_goal_evaluation

SCENE_YAML = {_json_literal(scene_yaml_reference)}
TASK_TEXT = {_json_literal(task_text)}
PRE_STEPS = {int(pre_steps)}
PRIMITIVES_JSON = {_multiline_string_literal(primitives_json)}
SUBTASKS_JSON = {_multiline_string_literal(subtasks_json)}


def run_task(env: UnisisBaseEnv) -> list[dict]:
    primitives = json.loads(PRIMITIVES_JSON)
    primitive_results = []
    for index, primitive in enumerate(primitives, start=1):
        tool = primitive.get("tool", "?")
        print(f"[{{index}}/{{len(primitives)}}] {{tool}}")
        primitive_results.append(execute_primitive(env, primitive))
    return primitive_results


def main(show_viewer: bool = False, seed: int | None = None) -> None:
    scene_yaml_path = Path(SCENE_YAML).expanduser()
    if not scene_yaml_path.is_absolute():
        scene_yaml_path = Path(__file__).resolve().parent / scene_yaml_path
    scene_yaml_path = scene_yaml_path.resolve()
    env = UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU,
            genesis_precision="32",
            genesis_init_kwargs={{"seed": seed}} if seed is not None else {{}},
            show_viewer=show_viewer,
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
        print(f"Scene: {{scene_yaml_path}}")
        print(f"Task:  {{TASK_TEXT}}")
        env.load_scene_from_yaml(scene_yaml_path)
        env.step(PRE_STEPS)
        run_task(env)
        env.step(10)
        try:
            print_libero_goal_evaluation(env, scene_yaml_path)
        except Exception as exc:
            print(f"Goal evaluation skipped: {{exc}}")
        if show_viewer:
            env.step(1000)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--vis", action="store_true", help="Enable viewer.")
    parser.add_argument("--seed", type=int, default=None, help="Genesis random seed.")
    args = parser.parse_args()
    main(show_viewer=args.vis, seed=args.seed)
"""
    return body


def write_primitive_script(
    result: TaskAgentResult,
    *,
    task_text: str,
    scene_yaml_path: Path,
    pre_steps: int,
    output_dir: Path | None = None,
) -> Path:
    """Write a stamped primitive script and update ``latest.py`` in the directory."""
    out_dir = (output_dir or _DEFAULT_SCRIPT_DIR).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    body = build_primitive_script(
        result,
        task_text=task_text,
        scene_yaml_path=scene_yaml_path,
        pre_steps=pre_steps,
        script_dir=out_dir,
    )
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stem = _safe_stem(scene_yaml_path.name)
    stamped = out_dir / f"{stem}_{stamp}.py"
    latest = out_dir / "latest.py"

    stamped.write_text(body, encoding="utf-8")
    latest.write_text(body, encoding="utf-8")
    return stamped
