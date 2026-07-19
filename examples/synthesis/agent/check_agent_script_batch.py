"""Batch-run saved Agent scripts, record one video per scene, and collect results.

Example:
    uv run python examples/synthesis/agent/check_agent_script_batch.py \
        --scenes-dir "output/111生成的场景/Codex-restriction/living_room" \
        --agent-run full-qwen3.7-max-qwen3.7-plus-sr10-pr20-s0-t20260719_ \
        --batch-dir "output/111生成的场景/Codex-restriction/living_room/agent_batch_full_seed0_20260719"

Each discovered ``scene.yaml`` contributes a script under ``<scene>/agent``.
``--agent-run`` accepts either an exact directory name or a shared prefix; when
several directories match a prefix, the lexicographically latest name is used.
Runs use fresh child processes because Genesis environments should not be reused
across independent scene tests.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
CHECK_SCRIPT = Path(__file__).with_name("check_agent_script.py").resolve()
_RESERVED_CHECKER_ARGS = ("--output", "--result-json", "--seed")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _discover_scenes(scenes_root: Path) -> list[Path]:
    """Match run_paper_experiment.discover_scenes without importing its runtime."""
    if not scenes_root.is_dir():
        return []
    scenes: list[Path] = []
    seen: set[Path] = set()
    for scene_yaml in sorted(scenes_root.rglob("scene.yaml")):
        scene_dir = scene_yaml.parent.resolve()
        if scene_dir not in seen:
            seen.add(scene_dir)
            scenes.append(scene_dir)
    return scenes


def _parse_scene_range(value: str) -> tuple[int, int]:
    raw = value.strip()
    try:
        start_text, end_text = raw.split("-", 1)
        start = int(start_text)
        end = int(end_text)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            "scene range must use X-Y format, for example 1-30"
        ) from exc
    if start < 1 or end < start:
        raise argparse.ArgumentTypeError("scene range must be 1-based with X <= Y")
    return start, end


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description=(
            "Find <scene>/agent/<agent-run>/latest.py under --scenes-dir, run "
            "each script, record videos, and write agent_check_results.json."
        )
    )
    parser.add_argument(
        "--scenes-dir",
        type=Path,
        required=True,
        help="Root directory searched recursively for scene.yaml files.",
    )
    parser.add_argument(
        "--agent-run",
        required=True,
        help=(
            "Exact directory name or shared prefix under <scene>/agent. The "
            "latest matching directory containing latest.py is selected."
        ),
    )
    parser.add_argument(
        "--batch-dir",
        type=Path,
        required=True,
        help=(
            "Existing experiment batch directory where videos, results, logs, and "
            "agent_check_results.json are written."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Genesis seed passed to every scene test. Defaults to 0.",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop after the first missing script, failed check, or process error.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print discovered scripts and commands without executing or writing files.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting artifacts from an earlier check batch.",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--max-scenes",
        type=int,
        default=None,
        help="Optional cap on the number of sorted scenes to test.",
    )
    selection.add_argument(
        "--scene-range",
        type=_parse_scene_range,
        default=None,
        metavar="X-Y",
        help="Test sorted scenes X through Y (1-based, inclusive).",
    )
    args, checker_args = parser.parse_known_args()
    if checker_args[:1] == ["--"]:
        checker_args = checker_args[1:]
    return args, checker_args


def _validate_args(args: argparse.Namespace, checker_args: list[str]) -> str:
    agent_run = args.agent_run.strip()
    if not agent_run or Path(agent_run).name != agent_run or agent_run in {".", ".."}:
        raise ValueError("--agent-run must be one directory name, not a path.")
    if args.max_scenes is not None and args.max_scenes < 1:
        raise ValueError("--max-scenes must be at least 1.")
    for token in checker_args:
        if any(
            token == reserved or token.startswith(f"{reserved}=")
            for reserved in _RESERVED_CHECKER_ARGS
        ):
            reserved_text = ", ".join(_RESERVED_CHECKER_ARGS)
            raise ValueError(
                f"Checker arguments cannot override {reserved_text}; configure them "
                "through the batch runner."
            )
    return agent_run


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _resolve_agent_script(
    scene_dir: Path,
    agent_run: str,
) -> tuple[Path, str | None, list[str]]:
    agent_root = scene_dir / "agent"
    exact_script = agent_root / agent_run / "latest.py"
    if exact_script.is_file():
        return exact_script, agent_run, [agent_run]

    matches = (
        sorted(
            child.name
            for child in agent_root.iterdir()
            if child.is_dir()
            and child.name.startswith(agent_run)
            and (child / "latest.py").is_file()
        )
        if agent_root.is_dir()
        else []
    )
    if not matches:
        return exact_script, None, []
    selected = matches[-1]
    return agent_root / selected / "latest.py", selected, matches


def _failed_subtasks(result: dict[str, Any] | None) -> list[dict[str, Any]]:
    if result is None:
        return []
    failures: list[dict[str, Any]] = []
    for record in result.get("subtasks") or []:
        if not isinstance(record, dict) or record.get("success") is True:
            continue
        evaluation = (
            record.get("evaluation")
            if isinstance(record.get("evaluation"), dict)
            else {}
        )
        failures.append(
            {
                "index": record.get("index"),
                "id": record.get("id"),
                "action": record.get("action"),
                "instruction": record.get("instruction"),
                "reason": evaluation.get("reason"),
                "message": evaluation.get("message"),
                "evaluation": evaluation,
            }
        )
    return failures


def _error(
    error_type: str,
    message: str,
    *,
    log_tail: list[str] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"type": error_type, "message": message}
    if log_tail:
        payload["log_tail"] = log_tail
    return payload


def _summary_payload(
    *,
    status: str,
    scenes_dir: Path,
    agent_run: str,
    batch_dir: Path,
    seed: int,
    started_at: str,
    selected_scenes: list[Path],
    runs: list[dict[str, Any]],
    checker_args: list[str],
) -> dict[str, Any]:
    processed = [run for run in runs if run.get("status") != "dry_run"]
    succeeded = sum(1 for run in processed if run.get("success") is True)
    failed = sum(1 for run in processed if run.get("success") is False)
    failures = [
        {
            "scene": run["scene"],
            "error": run.get("error"),
            "failed_subtasks": run.get("failed_subtasks") or [],
            "log_path": run.get("log_path"),
        }
        for run in processed
        if run.get("success") is False
    ]
    return {
        "status": status,
        "scenes_dir": str(scenes_dir),
        "agent_run_query": agent_run,
        "batch_dir": str(batch_dir),
        "seed": seed,
        "started_at": started_at,
        "updated_at": _utc_now_iso(),
        "finished_at": _utc_now_iso() if status == "completed" else None,
        "summary": {
            "selected": len(selected_scenes),
            "processed": len(processed),
            "succeeded": succeeded,
            "failed": failed,
            "not_run": len(selected_scenes) - len(runs),
        },
        "failures": failures,
        "runs": runs,
        "checker_args": checker_args,
    }


def _write_summary(summary_path: Path, payload: dict[str, Any]) -> None:
    summary_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _ensure_unique_scene_names(scene_dirs: list[Path]) -> None:
    names: set[str] = set()
    duplicates: set[str] = set()
    for scene_dir in scene_dirs:
        if scene_dir.name in names:
            duplicates.add(scene_dir.name)
        names.add(scene_dir.name)
    if duplicates:
        duplicate_text = ", ".join(sorted(duplicates))
        raise ValueError(
            "Scene directory names must be unique for video naming; duplicates: "
            f"{duplicate_text}"
        )


def main() -> int:
    args, checker_args = parse_args()
    agent_run = _validate_args(args, checker_args)
    scenes_dir = args.scenes_dir.expanduser().resolve()
    batch_dir = args.batch_dir.expanduser().resolve()
    if not scenes_dir.is_dir():
        raise SystemExit(f"error: scenes directory not found: {scenes_dir}")

    scene_dirs = _discover_scenes(scenes_dir)
    discovered_scene_count = len(scene_dirs)
    if args.scene_range is not None:
        start, end = args.scene_range
        if end > discovered_scene_count:
            raise SystemExit(
                f"error: --scene-range {start}-{end} exceeds the "
                f"{discovered_scene_count} discovered scenes"
            )
        scene_dirs = scene_dirs[start - 1 : end]
    elif args.max_scenes is not None:
        scene_dirs = scene_dirs[: args.max_scenes]
    if not scene_dirs:
        raise SystemExit(f"error: no scene.yaml found under {scenes_dir}")
    _ensure_unique_scene_names(scene_dirs)

    videos_dir = batch_dir / "videos"
    results_dir = batch_dir / "results"
    logs_dir = batch_dir / "logs"
    result_collection_path = batch_dir / "agent_check_results.json"
    managed_outputs_exist = result_collection_path.exists() or any(
        path.is_dir() and any(path.iterdir())
        for path in (videos_dir, results_dir, logs_dir)
    )
    if not args.dry_run and managed_outputs_exist and not args.overwrite:
        raise SystemExit(
            "error: this batch directory already contains check artifacts; "
            "use --overwrite to replace them"
        )
    if not args.dry_run:
        videos_dir.mkdir(parents=True, exist_ok=True)
        results_dir.mkdir(parents=True, exist_ok=True)
        logs_dir.mkdir(parents=True, exist_ok=True)

    print(f"Scenes dir:       {scenes_dir}")
    print(f"Agent run:        {agent_run}")
    print(f"Batch dir:        {batch_dir}")
    print(f"Seed:             {args.seed}")
    print(f"Discovered:       {discovered_scene_count}")
    print(f"Selected:         {len(scene_dirs)}")
    print(f"Check results:    {result_collection_path}")
    print("---")

    started_at = _utc_now_iso()
    runs: list[dict[str, Any]] = []
    for index, scene_dir in enumerate(scene_dirs, start=1):
        scene_name = scene_dir.name
        script_path, selected_agent_run, matching_agent_runs = _resolve_agent_script(
            scene_dir, agent_run
        )
        video_path = videos_dir / f"{scene_name}.mp4"
        result_path = results_dir / f"{scene_name}.json"
        log_path = logs_dir / f"{scene_name}.log"
        cmd = [
            sys.executable,
            str(CHECK_SCRIPT),
            str(script_path),
            "--output",
            str(video_path),
            "--result-json",
            str(result_path),
            "--seed",
            str(args.seed),
            *checker_args,
        ]

        print(f"[{index}/{len(scene_dirs)}] {scene_name}")
        print(f"  Agent run: {selected_agent_run or 'NOT FOUND'}")
        if len(matching_agent_runs) > 1:
            print(
                f"  Matches: {len(matching_agent_runs)}; selected latest: "
                f"{selected_agent_run}"
            )
        print("  Script: " + str(script_path))
        print("  Launching:")
        print("    " + " \\\n    ".join(shlex.quote(part) for part in cmd))

        if args.dry_run:
            runs.append(
                {
                    "scene": scene_name,
                    "scene_dir": str(scene_dir),
                    "agent_run": selected_agent_run,
                    "matching_agent_runs": matching_agent_runs,
                    "script_path": str(script_path),
                    "video_path": str(video_path),
                    "result_path": str(result_path),
                    "log_path": str(log_path),
                    "status": "dry_run",
                    "success": None,
                }
            )
            continue

        run_started = time.monotonic()
        if not script_path.is_file():
            run = {
                "scene": scene_name,
                "scene_dir": str(scene_dir),
                "agent_run": selected_agent_run,
                "matching_agent_runs": matching_agent_runs,
                "script_path": str(script_path),
                "video_path": str(video_path),
                "result_path": str(result_path),
                "log_path": str(log_path),
                "status": "missing_script",
                "success": False,
                "exit_code": None,
                "duration_seconds": 0.0,
                "passed": None,
                "total": None,
                "failed_subtasks": [],
                "error": _error(
                    "missing_agent_script",
                    f"no agent directory starting with {agent_run!r} contains latest.py",
                ),
            }
            runs.append(run)
            print(f"  Result: FAIL ({run['error']['message']})")
        else:
            if result_path.exists():
                result_path.unlink()
            child_env = os.environ.copy()
            child_env["PYTHONUNBUFFERED"] = "1"
            log_tail: deque[str] = deque(maxlen=40)
            exit_code = 1
            process_error: dict[str, Any] | None = None
            try:
                with log_path.open("w", encoding="utf-8") as log_file:
                    process = subprocess.Popen(
                        cmd,
                        cwd=REPO_ROOT,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        bufsize=1,
                        env=child_env,
                    )
                    if process.stdout is not None:
                        for line in process.stdout:
                            print(line, end="")
                            log_file.write(line)
                            stripped = line.rstrip()
                            if stripped:
                                log_tail.append(stripped)
                    exit_code = int(process.wait())
            except Exception as exc:
                process_error = _error(
                    "process_launch_error", str(exc), log_tail=list(log_tail)
                )

            result = _read_json(result_path)
            failed_subtasks = _failed_subtasks(result)
            success = bool(
                result is not None
                and result.get("success") is True
                and exit_code == 0
                and video_path.is_file()
                and process_error is None
            )
            if process_error is None and result is None:
                process_error = _error(
                    "result_json_missing",
                    f"process exited with code {exit_code} without a result JSON",
                    log_tail=list(log_tail),
                )
            elif process_error is None and result.get("success") is not True:
                process_error = _error(
                    "subtask_check_failed",
                    f"{len(failed_subtasks)} subtask check(s) failed",
                )
            elif process_error is None and exit_code != 0:
                process_error = _error(
                    "process_exit_error",
                    f"process exited with code {exit_code}",
                    log_tail=list(log_tail),
                )
            elif process_error is None and not video_path.is_file():
                process_error = _error(
                    "video_missing", f"video was not created: {video_path}"
                )

            run = {
                "scene": scene_name,
                "scene_dir": str(scene_dir),
                "agent_run": selected_agent_run,
                "matching_agent_runs": matching_agent_runs,
                "script_path": str(script_path),
                "video_path": str(video_path),
                "video_exists": video_path.is_file(),
                "result_path": str(result_path),
                "log_path": str(log_path),
                "status": "succeeded" if success else "failed",
                "success": success,
                "exit_code": exit_code,
                "duration_seconds": round(time.monotonic() - run_started, 3),
                "passed": result.get("passed") if result else None,
                "total": result.get("total") if result else None,
                "failed_subtasks": failed_subtasks,
                "error": process_error,
            }
            runs.append(run)
            status = "OK" if success else "FAIL"
            print(
                f"  Result: {status} (exit={exit_code}, "
                f"video={video_path.is_file()}, result={result is not None})"
            )

        running_payload = _summary_payload(
            status="running",
            scenes_dir=scenes_dir,
            agent_run=agent_run,
            batch_dir=batch_dir,
            seed=args.seed,
            started_at=started_at,
            selected_scenes=scene_dirs,
            runs=runs,
            checker_args=checker_args,
        )
        _write_summary(result_collection_path, running_payload)
        if args.stop_on_error and runs[-1].get("success") is False:
            print("Stopping batch due to --stop-on-error.")
            break

    if args.dry_run:
        print("---")
        print("Dry run only; no videos or check results were written.")
        return 0

    final_payload = _summary_payload(
        status="completed",
        scenes_dir=scenes_dir,
        agent_run=agent_run,
        batch_dir=batch_dir,
        seed=args.seed,
        started_at=started_at,
        selected_scenes=scene_dirs,
        runs=runs,
        checker_args=checker_args,
    )
    _write_summary(result_collection_path, final_payload)
    succeeded = int(final_payload["summary"]["succeeded"])
    failed = int(final_payload["summary"]["failed"])
    print("---")
    print(f"Batch finished: {succeeded} succeeded, {failed} failed")
    print(f"Videos:        {videos_dir}")
    print(f"Check results: {result_collection_path}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
