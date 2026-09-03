"""Batch-launch ``record_libero_task.py`` in one fresh process per task.

With no positional task scripts, all tasks in the four standard LIBERO suites
are recorded. Arguments after ``--`` are forwarded to the single-task recorder.

Examples:
    uv run python examples/paper_tools/record_libero_task_batch.py \
        --batch-dir output/Paper/libero_batch

    uv run python examples/paper_tools/record_libero_task_batch.py \
        examples/synthesis/libero/libero_object/*.yaml.py \
        --batch-dir output/Paper/libero_object_batch \
        -- --resolution 1920 1080 --fps 60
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

REPO_ROOT = Path(__file__).resolve().parents[2]
RECORD_SCRIPT = Path(__file__).with_name("record_libero_task.py").resolve()
LIBERO_ROOT = REPO_ROOT / "examples" / "synthesis" / "libero"
DEFAULT_SUITES = ("libero_object", "libero_spatial", "libero_goal", "libero_10")
DEFAULT_BATCH_DIR = Path("output") / "Paper" / "libero_batch"
_RESERVED_RECORDER_ARGS = (
    "--output",
    "--output-dir",
    "--seed",
    "--ray-tracer",
    "--RayTracer",
    "--no-ray-tracer",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description=(
            "Record LIBERO task scripts sequentially in fresh child processes. "
            "Ray tracing is enabled by default."
        )
    )
    parser.add_argument(
        "task_scripts",
        type=Path,
        nargs="*",
        help=(
            "Task scripts to record. When omitted, discovers every task in "
            "the suites selected by --suites."
        ),
    )
    parser.add_argument(
        "--suites",
        nargs="+",
        default=list(DEFAULT_SUITES),
        help="Suite directories used when no task scripts are provided.",
    )
    parser.add_argument(
        "--batch-dir",
        type=Path,
        default=DEFAULT_BATCH_DIR,
        help="Directory containing videos, logs, and the JSON summary.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Genesis seed passed to every task.",
    )
    parser.add_argument(
        "--ray-tracer",
        dest="ray_tracer",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use Genesis RayTracer. Defaults to enabled.",
    )
    parser.add_argument(
        "--max-tasks",
        type=int,
        default=None,
        help="Optional cap applied after sorting the selected tasks.",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop after the first failed recording.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing video and log files for selected tasks.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands without launching tasks or writing artifacts.",
    )
    argv = sys.argv[1:]
    if "--" in argv:
        separator = argv.index("--")
        batch_argv = argv[:separator]
        recorder_args = argv[separator + 1 :]
    else:
        batch_argv = argv
        recorder_args = []
    args = parser.parse_args(batch_argv)
    return args, recorder_args


def _validate_args(args: argparse.Namespace, recorder_args: list[str]) -> None:
    if args.max_tasks is not None and args.max_tasks < 1:
        raise ValueError("--max-tasks must be at least 1")
    for suite in args.suites:
        if Path(suite).name != suite or suite in {".", ".."}:
            raise ValueError(f"invalid suite directory name: {suite!r}")
    for token in recorder_args:
        if any(
            token == reserved or token.startswith(f"{reserved}=")
            for reserved in _RESERVED_RECORDER_ARGS
        ):
            reserved_text = ", ".join(_RESERVED_RECORDER_ARGS)
            raise ValueError(
                f"Recorder arguments cannot override {reserved_text}; use the "
                "corresponding batch option instead."
            )


def _resolve_task_scripts(args: argparse.Namespace) -> list[Path]:
    if args.task_scripts:
        tasks = [
            path.expanduser().resolve()
            if path.is_absolute()
            else (REPO_ROOT / path).resolve()
            for path in args.task_scripts
        ]
    else:
        tasks = [
            task.resolve()
            for suite in args.suites
            for task in (LIBERO_ROOT / suite).glob("*.yaml.py")
        ]
    tasks = sorted(dict.fromkeys(tasks))
    if args.max_tasks is not None:
        tasks = tasks[: args.max_tasks]
    return tasks


def _task_identity(task_script: Path) -> tuple[str, str]:
    suite = task_script.parent.name or "libero"
    name = task_script.name
    if name.endswith(".yaml.py"):
        name = name[: -len(".yaml.py")]
    elif name.endswith(".py"):
        name = name[:-3]
    return suite, name


def _write_summary(
    path: Path,
    *,
    status: str,
    args: argparse.Namespace,
    tasks: list[Path],
    runs: list[dict[str, Any]],
    recorder_args: list[str],
    started_at: str,
) -> None:
    processed = [run for run in runs if run["status"] != "dry_run"]
    payload = {
        "status": status,
        "batch_dir": str(args.batch_dir),
        "ray_tracer": bool(args.ray_tracer),
        "seed": args.seed,
        "started_at": started_at,
        "updated_at": _utc_now_iso(),
        "finished_at": _utc_now_iso() if status == "completed" else None,
        "summary": {
            "selected": len(tasks),
            "processed": len(processed),
            "succeeded": sum(run.get("success") is True for run in processed),
            "failed": sum(run.get("success") is False for run in processed),
            "not_run": len(tasks) - len(runs),
        },
        "runs": runs,
        "recorder_args": recorder_args,
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    args, recorder_args = parse_args()
    _validate_args(args, recorder_args)
    args.batch_dir = (
        args.batch_dir.expanduser().resolve()
        if args.batch_dir.is_absolute()
        else (REPO_ROOT / args.batch_dir).resolve()
    )
    tasks = _resolve_task_scripts(args)
    if not tasks:
        raise SystemExit("error: no LIBERO task scripts were selected")
    missing = [task for task in tasks if not task.is_file()]
    if missing:
        raise SystemExit(
            "error: task scripts not found: " + ", ".join(str(path) for path in missing)
        )

    videos_dir = args.batch_dir / "videos"
    logs_dir = args.batch_dir / "logs"
    summary_path = args.batch_dir / "record_libero_task_results.json"
    output_paths = [
        videos_dir / suite / f"{name}.mp4"
        for suite, name in (_task_identity(task) for task in tasks)
    ]
    existing = [path for path in output_paths if path.exists()]
    if existing and not args.overwrite and not args.dry_run:
        raise SystemExit(
            f"error: {len(existing)} selected video(s) already exist under "
            f"{videos_dir}; use --overwrite to replace them"
        )
    if not args.dry_run:
        videos_dir.mkdir(parents=True, exist_ok=True)
        logs_dir.mkdir(parents=True, exist_ok=True)

    print(f"Batch dir:  {args.batch_dir}")
    print(f"Renderer:   {'raytracer' if args.ray_tracer else 'rasterizer'}")
    print(f"Seed:       {args.seed}")
    print(f"Tasks:      {len(tasks)}")
    print("---")

    started_at = _utc_now_iso()
    runs: list[dict[str, Any]] = []
    for index, task_script in enumerate(tasks, start=1):
        suite, task_name = _task_identity(task_script)
        video_path = videos_dir / suite / f"{task_name}.mp4"
        log_path = logs_dir / suite / f"{task_name}.log"
        cmd = [
            sys.executable,
            str(RECORD_SCRIPT),
            str(task_script),
            "--output",
            str(video_path),
            "--seed",
            str(args.seed),
        ]
        if not args.ray_tracer:
            cmd.append("--no-ray-tracer")
        cmd.extend(recorder_args)

        print(f"[{index}/{len(tasks)}] {suite}/{task_name}")
        print("  " + " \\\n  ".join(shlex.quote(part) for part in cmd))
        if args.dry_run:
            runs.append(
                {
                    "task_script": str(task_script),
                    "video_path": str(video_path),
                    "log_path": str(log_path),
                    "status": "dry_run",
                    "success": None,
                }
            )
            continue

        video_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if video_path.exists():
            video_path.unlink()
        if log_path.exists():
            log_path.unlink()

        child_env = os.environ.copy()
        child_env["PYTHONUNBUFFERED"] = "1"
        log_tail: deque[str] = deque(maxlen=40)
        started = time.monotonic()
        exit_code = 1
        error: str | None = None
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
            error = str(exc)

        success = exit_code == 0 and video_path.is_file() and error is None
        if error is None and exit_code != 0:
            error = f"Recorder exited with code {exit_code}."
        elif error is None and not video_path.is_file():
            error = "Recorder exited without creating the video."
        runs.append(
            {
                "task_script": str(task_script),
                "video_path": str(video_path),
                "log_path": str(log_path),
                "status": "completed" if success else "failed",
                "success": success,
                "exit_code": exit_code,
                "duration_seconds": round(time.monotonic() - started, 3),
                "error": error,
                "log_tail": [] if success else list(log_tail),
            }
        )
        print(f"  Result: {'PASS' if success else 'FAIL'}")
        _write_summary(
            summary_path,
            status="running",
            args=args,
            tasks=tasks,
            runs=runs,
            recorder_args=recorder_args,
            started_at=started_at,
        )
        if args.stop_on_error and not success:
            break

    if not args.dry_run:
        _write_summary(
            summary_path,
            status="completed",
            args=args,
            tasks=tasks,
            runs=runs,
            recorder_args=recorder_args,
            started_at=started_at,
        )
        print(f"Summary: {summary_path}")

    return 1 if any(run.get("success") is False for run in runs) else 0


if __name__ == "__main__":
    raise SystemExit(main())
