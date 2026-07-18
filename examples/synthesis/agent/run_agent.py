"""
LLM-driven basket pick-and-place demo.

The agent reads a natural-language task, maps it to scene objects, plans atomic
skills (grasp / lift / place), executes in simulation, and retries on failure.

Usage (from repo root):
  uv run python examples/synthesis/agent/run_agent.py \
    --task "pick_up_the_bbq_sauce_and_place_it_in_the_basket" \
    --scene-yaml examples/synthesis/scene_yaml/libero/libero_object/pick_up_the_bbq_sauce_and_place_it_in_the_basket.yaml \
    --report-output-dir output/agent_reports \
    --interactive-revise \
    --llm-output-language zh \
    -v \
    --seed 0

  Requires LLM config: copy unisis/ai.example.yaml -> unisis/ai.yaml or set UNISIS_LLM_*.

tested task:
--task "pick_up_the_bbq_sauce_and_place_it_in_the_basket"
--scene-yaml examples/synthesis/scene_yaml/libero/libero_object/pick_up_the_bbq_sauce_and_place_it_in_the_basket.yaml


--task "turn_on_the_stove_and_put_the_moka_pot_on_it"
--scene-yaml examples/synthesis/scene_yaml/libero/libero_10/KITCHEN_SCENE3_turn_on_the_stove_and_put_the_moka_pot_on_it.yaml

"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import yaml

from unisis.engine.config import Device, ServiceConfig, load_default
from unisis.synthesis.agent import (
    TaskAgentRunner,
    write_experiment_report,
    write_primitive_script,
    write_revise_stats_json,
)
from unisis.synthesis.agent.agent_log import normalize_log_level
from unisis.synthesis.utils import BaseEnvConfig, UnisisBaseEnv
from unisis.synthesis.utils.robot_telemetry_ui import install_unity_robot_telemetry
from unisis.utils.llm_config import LLMConfig

DEFAULT_SCENE_YAML = "franka_ketchup_basket.yaml"
DEFAULT_TASK = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LLM agent demo: dynamic atomic skills for LIBERO basket tasks."
    )
    parser.add_argument(
        "--task",
        default=DEFAULT_TASK,
        help="Natural-language manipulation goal. Defaults to the scene YAML language/task field.",
    )
    parser.add_argument(
        "--scene-yaml",
        default=DEFAULT_SCENE_YAML,
        help="Scene YAML under examples/lab/libero (or full path).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Unity sync TCP port when --unity-sync is enabled.",
    )
    parser.add_argument(
        "--unity-sync",
        action="store_true",
        help="Enable Unity sync and robot telemetry. Disabled by default.",
    )
    parser.add_argument(
        "--min-agent-successes",
        type=int,
        default=3,
        help="Agent must succeed this many times (new yaw each) before frozen validation.",
    )
    parser.add_argument(
        "--validation-runs",
        type=int,
        default=1,
        help="After Agent success, replay frozen plan N times (checks on, no LLM). 0=skip.",
    )
    parser.add_argument(
        "--max-subtask-retries",
        type=int,
        default=10,
        help=(
            "Max retries for one subtask. Each retry reruns the subtask primitive "
            "plan from the subtask initial state."
        ),
    )
    parser.add_argument(
        "--max-primitive-retries",
        type=int,
        default=20,
        help=(
            "Max execute-check-revise attempts for one primitive before returning "
            "failure to the subtask layer."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Genesis random seed.",
    )
    parser.add_argument(
        "-v",
        "--vis",
        action="store_true",
        help="Show Genesis viewer.",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Use CPU backend (recommended).",
    )
    parser.add_argument(
        "--add-floor",
        action="store_true",
        help=(
            "Add a default ground plane when the scene YAML has no plane entity. "
            "LIBERO scenes usually already include a floor fixture."
        ),
    )
    parser.add_argument(
        "--interactive-revise",
        action="store_true",
        help="Prompt for one-line human guidance before each primitive revise.",
    )
    parser.add_argument(
        "--vision-output-dir",
        type=Path,
        default=Path("output/agent_vision"),
        help="Directory for revise-time vision captures.",
    )
    parser.add_argument(
        "--disable-revise-vision-capture",
        action="store_true",
        help="Disable automatic image capture before primitive revise.",
    )
    parser.add_argument(
        "--enable-revise-visual-guidance",
        action="store_true",
        help=(
            "Call the configured vision LLM on revise captures and insert its "
            "visual_guidance into the revise prompt."
        ),
    )
    parser.add_argument(
        "--llm-transcript-dir",
        type=Path,
        default=None,
        help="Directory for raw LLM transcripts. Defaults to output/agent_llm.",
    )
    parser.add_argument(
        "--llm-transcript-run-dir",
        type=Path,
        default=None,
        help="Exact directory for this run's raw LLM transcripts.",
    )
    parser.add_argument(
        "--disable-llm-transcript",
        action="store_true",
        help="Disable saving raw LLM request/response transcripts.",
    )
    parser.add_argument(
        "--llm-output-language",
        choices=("zh", "en"),
        default="en",
        help=(
            "Language for LLM natural-language fields (e.g. scene_analysis). "
            "Also overridable via UNISIS_LLM_OUTPUT_LANGUAGE."
        ),
    )
    parser.add_argument(
        "--log-level",
        choices=("info", "debug"),
        default=None,
        help=(
            "Agent log detail level. debug includes LLM prompt and streaming output. "
            "Defaults to info or UNISIS_AGENT_LOG_LEVEL."
        ),
    )
    parser.add_argument(
        "--report-output-dir",
        type=Path,
        default=None,
        help="Directory for markdown reports. Defaults to output/agent_reports.",
    )
    parser.add_argument(
        "--script-output-dir",
        type=Path,
        default=None,
        help="Directory for generated primitive scripts. Defaults to output/agent_scripts.",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Agent run id used for vision captures and LLM transcripts.",
    )
    parser.add_argument(
        "--run-meta",
        type=Path,
        default=None,
        help="Write run metadata JSON to this path after the agent finishes.",
    )
    return parser.parse_args()


def resolve_scene_yaml_path(scene_yaml: str) -> Path:
    path = Path(scene_yaml).expanduser()
    if path.is_file():
        return path.resolve()

    repo_root = Path(__file__).resolve().parents[3]
    if len(path.parts) == 1:
        lab_libero = (repo_root / "examples" / "lab" / "libero" / path.name).resolve()
        if lab_libero.is_file():
            return lab_libero
        lab = (repo_root / "examples" / "lab" / path.name).resolve()
        if lab.is_file():
            return lab

    resolved = path.resolve()
    if resolved.is_file():
        return resolved
    raise FileNotFoundError(
        f"Scene YAML not found: {scene_yaml!r} "
        f"(tried examples/lab/libero and examples/lab)"
    )


def resolve_task_text(task: str | None, scene_yaml_path: Path) -> str:
    if task is not None and task.strip():
        return task

    with open(scene_yaml_path, "r", encoding="utf-8") as f:
        scene_doc = yaml.safe_load(f) or {}

    def extract_task_text_from_maybe_dict(task_value: object) -> list[str]:
        """Support multiple YAML task representations.

        Examples:
        - task: "some text"
        - task: {name: "...", description: "..."}
        - task: {language: "..."}
        """

        if isinstance(task_value, str):
            return [task_value]
        if not isinstance(task_value, dict):
            return []

        # Prefer task.name; fall back to longer prose fields if name is absent.
        for key in ("name", "description", "task_text", "language"):
            val = task_value.get(key)
            if isinstance(val, str) and val.strip():
                return [val]
        return []

    candidates: list[str] = []
    candidates.extend(extract_task_text_from_maybe_dict(scene_doc.get("task")))
    # Keep legacy top-level fields.
    for key in ("task_text", "language"):
        val = scene_doc.get(key)
        if isinstance(val, str) and val.strip():
            candidates.append(val)

    # Some scene YAMLs store task info under metadata.
    metadata = scene_doc.get("metadata")
    if isinstance(metadata, dict):
        candidates.extend(extract_task_text_from_maybe_dict(metadata.get("task")))
        for key in ("task_text", "language"):
            val = metadata.get(key)
            if isinstance(val, str) and val.strip():
                candidates.append(val)

    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip():
            return candidate

    raise ValueError(
        f"Task is empty and no task/language field was found in scene YAML: {scene_yaml_path}"
    )


def apply_unity_port(env: UnisisBaseEnv, port: int | None) -> None:
    cfg = load_default()
    base = cfg.get("service") or ServiceConfig()
    sync_port = int(port) if port is not None else int(base.port)
    mesh_http_port = int(port) + 200 if port is not None else base.mesh_http_port
    env.sim._service = ServiceConfig(
        host="0.0.0.0",
        port=sync_port,
        mesh_http_port=mesh_http_port,
        mesh_url_host=getattr(base, "mesh_url_host", None),
    )


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _cli_args_dict(args: argparse.Namespace) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, value in vars(args).items():
        if isinstance(value, Path):
            out[key] = str(value)
        else:
            out[key] = value
    return out


def write_run_meta(
    path: Path,
    *,
    run_id: str,
    scene_yaml_path: Path,
    task_text: str,
    result_success: bool,
    result_attempts: int,
    llm_transcript_dir: str,
    report_path: Path,
    script_path: Path,
    revise_stats_path: Path,
    revise_count: int,
    started_at: str,
    finished_at: str,
    cli_args: dict[str, object],
) -> Path:
    payload = {
        "run_id": run_id,
        "scene_dir": str(scene_yaml_path.parent),
        "scene_yaml": str(scene_yaml_path),
        "task_text": task_text,
        "success": result_success,
        "attempts": result_attempts,
        "llm_transcript_dir": llm_transcript_dir,
        "report_path": str(report_path),
        "script_path": str(script_path),
        "revise_stats_path": str(revise_stats_path),
        "revise_count": revise_count,
        "started_at": started_at,
        "finished_at": finished_at,
        "cli_args": cli_args,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def main() -> None:
    args = parse_args()
    started_at = _utc_now_iso()
    scene_path = resolve_scene_yaml_path(args.scene_yaml)
    task_text = resolve_task_text(args.task, scene_path)
    log_level = normalize_log_level(args.log_level)

    llm_config = LLMConfig.from_env()

    env = UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU if args.cpu else Device.GPU,
            genesis_precision="32",
            genesis_init_kwargs={"seed": args.seed} if args.seed is not None else {},
            show_viewer=args.vis,
            enable_unity_sync=args.unity_sync,
            target_update_hz=50.0,
            joint_path_final_hold_ms=100.0,
            reset_settle_steps=280,
            run_start_settle_steps=180,
            post_perturb_settle_steps=80,
            grasp_descent_control_mode="position",
            auto_add_ground=args.add_floor,
        )
    )
    if args.unity_sync:
        apply_unity_port(env, args.port)

    try:
        print(f"Scene: {scene_path}")
        print(f"Task:  {task_text}")
        print(f"LLM:   {llm_config.model}")
        print(f"Log:   {log_level}")
        print(f"Unity: {'enabled' if args.unity_sync else 'disabled'}")
        print(f"Floor: {'auto-add if missing' if args.add_floor else 'disabled'}")
        print(f"Seed:  {args.seed if args.seed is not None else '(default)'}")

        env.load_scene_from_yaml(scene_path)

        # Genesis plan_path retries (defaults: 5 free / 20 with attached object).
        # adapter = env.require_robot_adapter()
        # adapter.plan_path_max_retry = 2
        # adapter.plan_path_max_retry_with_attached = 3
        # adapter.plan_path_max_nodes = 3000
        # adapter.plan_path_max_nodes_with_attached = 12000

        if args.unity_sync:
            install_unity_robot_telemetry(env, log_prefix="agent_basket")

        agent = TaskAgentRunner(
            llm_config=llm_config,
            max_subtask_retries=args.max_subtask_retries,
            max_primitive_retries=args.max_primitive_retries,
            validation_run_count=args.validation_runs,
            min_agent_successes=args.min_agent_successes,
            interactive_revision_guidance=args.interactive_revise,
            vision_output_dir=args.vision_output_dir,
            enable_vision_capture_on_revise=(not args.disable_revise_vision_capture),
            enable_visual_guidance_on_revise=args.enable_revise_visual_guidance,
            llm_transcript_dir=args.llm_transcript_dir,
            llm_transcript_run_dir=args.llm_transcript_run_dir,
            enable_llm_transcript=(not args.disable_llm_transcript),
            llm_output_language=args.llm_output_language,
            log_level=log_level,
            verbose=True,
        )
        result = agent.run(
            env,
            scene_yaml_path=scene_path,
            task_text=task_text,
            run_id=args.run_id,
        )

        report_path = write_experiment_report(
            result,
            task_text=task_text,
            scene_yaml_path=scene_path,
            llm_model=llm_config.model,
            output_dir=args.report_output_dir,
        )
        script_path = write_primitive_script(
            result,
            task_text=task_text,
            scene_yaml_path=scene_path,
            pre_steps=100,
            output_dir=args.script_output_dir,
        )
        revise_stats_path = write_revise_stats_json(
            result,
            run_id=agent.run_id,
            task_text=task_text,
            scene_yaml_path=scene_path,
            output_path=report_path.parent / "revise_stats.json",
        )
        print("---")
        print(f"Agent finished: success={result.success} attempts={result.attempts}")
        if result.learning_successes:
            print(
                f"Agent learning successes: {len(result.learning_successes)} "
                f"(configured min {args.min_agent_successes}, currently not enforced)"
            )
        if result.validation_runs:
            v_ok = sum(1 for r in result.validation_runs if r.get("success"))
            print(
                f"Validation replays: {v_ok}/{len(result.validation_runs)} passed "
                "(frozen plan, no Agent)"
            )
        print(f"中文实验报告: {report_path}")
        print(f"最新报告副本: {report_path.parent / 'latest.md'}")
        print(f"Primitive script: {script_path}")
        print(f"Latest script copy: {script_path.parent / 'latest.py'}")
        print(f"Revise stats: {revise_stats_path} (count={len(result.revise_events)})")
        if result.llm_transcript_dir:
            print(f"LLM transcript: {result.llm_transcript_dir}")
        if args.run_meta is not None:
            meta_path = write_run_meta(
                args.run_meta,
                run_id=agent.run_id,
                scene_yaml_path=scene_path,
                task_text=task_text,
                result_success=result.success,
                result_attempts=result.attempts,
                llm_transcript_dir=result.llm_transcript_dir,
                report_path=report_path,
                script_path=script_path,
                revise_stats_path=revise_stats_path,
                revise_count=len(result.revise_events),
                started_at=started_at,
                finished_at=_utc_now_iso(),
                cli_args=_cli_args_dict(args),
            )
            print(f"Run meta: {meta_path}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
