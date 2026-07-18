"""
Batch runner: execute run_paper_experiment.py for every scene under a directory.

Writes a JSON summary with per-scene success stats after all runs finish.

Usage (from repo root):
  uv run python examples/synthesis/agent/run_paper_experiment_batch.py \\
    --scenes-dir output/new_generate_scene \\
    --batch-id paper_run_001

  # Forward extra flags to each run (e.g. headless, fixed seed):
  uv run python examples/synthesis/agent/run_paper_experiment_batch.py \\
    --scenes-dir output/new_generate_scene \\
    --batch-id paper_run_001 \\
    -- --seed 0
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from run_paper_experiment import _REPO_ROOT, discover_scenes

_PAPER_SCRIPT = Path(__file__).resolve().parent / "run_paper_experiment.py"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _discover_scene_dirs(scenes_dir: Path, *, recursive: bool) -> list[Path]:
    if recursive:
        return discover_scenes(scenes_dir)
    scenes: list[Path] = []
    for entry in sorted(scenes_dir.iterdir()):
        if entry.is_dir() and (entry / "scene.yaml").is_file():
            scenes.append(entry.resolve())
    return scenes


def _read_run_meta(path: Path) -> dict[str, object] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description=(
            "Run run_paper_experiment.py for each scene under --scenes-dir "
            "and write a batch summary JSON."
        )
    )
    parser.add_argument(
        "--scenes-dir",
        type=Path,
        required=True,
        help="Directory containing scene folders (each with scene.yaml).",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Discover scene.yaml recursively instead of only direct children.",
    )
    parser.add_argument(
        "--batch-id",
        default=None,
        help="Run id used for every scene under scene/agent/{batch_id}/.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help=(
            "Batch summary JSON path. Defaults to "
            "{scenes_dir}/agent_batch_{batch_id}/summary.json."
        ),
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop the batch when a scene run exits non-zero.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print commands only; do not execute runs or write summary.",
    )
    parser.add_argument(
        "--max-scenes",
        type=int,
        default=None,
        help="Optional cap on number of scenes to run (sorted by name).",
    )
    return parser.parse_known_args()


def main() -> None:
    load_dotenv(_REPO_ROOT / ".env")
    args, extra_argv = parse_args()
    scenes_dir = args.scenes_dir.expanduser().resolve()
    if not scenes_dir.is_dir():
        raise SystemExit(f"error: scenes directory not found: {scenes_dir}")

    batch_id = args.batch_id or time.strftime("%Y%m%d_%H%M%S")
    scene_dirs = _discover_scene_dirs(scenes_dir, recursive=args.recursive)
    if args.max_scenes is not None and args.max_scenes > 0:
        scene_dirs = scene_dirs[: args.max_scenes]
    if not scene_dirs:
        raise SystemExit(f"error: no scene.yaml found under {scenes_dir}")

    if args.output_json is not None:
        summary_path = args.output_json.expanduser().resolve()
    else:
        summary_path = (
            scenes_dir / f"agent_batch_{batch_id}" / "summary.json"
        ).resolve()
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    started_at = _utc_now_iso()
    runs: list[dict[str, object]] = []

    print(f"Scenes dir:   {scenes_dir}")
    print(f"Batch id:     {batch_id}")
    print(f"Scene count:  {len(scene_dirs)}")
    print(f"Summary JSON: {summary_path}")
    print("---")

    for index, scene_dir in enumerate(scene_dirs, start=1):
        run_dir = scene_dir / "agent" / batch_id
        meta_path = run_dir / "run_meta.json"
        cmd = [
            sys.executable,
            str(_PAPER_SCRIPT),
            "--scene",
            str(scene_dir),
            "--run-id",
            batch_id,
            *extra_argv,
        ]

        print(f"[{index}/{len(scene_dirs)}] {scene_dir.name}")
        print("  Launching:")
        print("    " + " \\\n    ".join(shlex.quote(part) for part in cmd))

        if args.dry_run:
            runs.append(
                {
                    "scene": scene_dir.name,
                    "scene_dir": str(scene_dir),
                    "run_id": batch_id,
                    "run_dir": str(run_dir),
                    "run_meta_path": str(meta_path),
                    "success": None,
                    "attempts": None,
                    "exit_code": None,
                    "error": "dry_run",
                }
            )
            continue

        proc_error: str | None = None
        exit_code = 0
        try:
            completed = subprocess.run(cmd, check=False)
            exit_code = int(completed.returncode)
            if exit_code != 0:
                proc_error = f"process exited with code {exit_code}"
        except Exception as exc:
            exit_code = 1
            proc_error = str(exc)

        meta = _read_run_meta(meta_path)
        success = bool(meta.get("success")) if meta is not None else False
        attempts = meta.get("attempts") if meta is not None else None
        if proc_error and meta is None:
            success = False

        runs.append(
            {
                "scene": scene_dir.name,
                "scene_dir": str(scene_dir),
                "run_id": batch_id,
                "run_dir": str(run_dir),
                "run_meta_path": str(meta_path),
                "success": success,
                "attempts": attempts,
                "exit_code": exit_code,
                "task_text": meta.get("task_text") if meta else None,
                "report_path": meta.get("report_path") if meta else None,
                "revise_stats_path": meta.get("revise_stats_path") if meta else None,
                "revise_count": meta.get("revise_count") if meta else None,
                "error": proc_error,
            }
        )

        status = "OK" if success else "FAIL"
        print(f"  Result: {status} (exit={exit_code}, meta={meta_path.is_file()})")
        if args.stop_on_error and exit_code != 0:
            print("Stopping batch due to --stop-on-error.")
            break

    finished_at = _utc_now_iso()
    executed = [run for run in runs if run.get("error") != "dry_run"]
    succeeded = sum(1 for run in executed if run.get("success") is True)
    failed = len(executed) - succeeded
    total_revises = sum(
        int(run.get("revise_count") or 0)
        for run in executed
        if run.get("revise_count") is not None
    )

    payload = {
        "batch_id": batch_id,
        "scenes_dir": str(scenes_dir),
        "recursive": bool(args.recursive),
        "started_at": started_at,
        "finished_at": finished_at,
        "summary": {
            "total": len(runs),
            "executed": len(executed),
            "succeeded": succeeded,
            "failed": failed,
            "revise_count": total_revises,
        },
        "runs": runs,
        "extra_argv": extra_argv,
    }

    if not args.dry_run:
        summary_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print("---")
        print(f"Batch finished: {succeeded}/{len(executed)} succeeded")
        print(f"Summary JSON:   {summary_path}")
    else:
        print("---")
        print("Dry run only; summary JSON was not written.")


if __name__ == "__main__":
    main()
