"""Batch-record Agent-generated scripts for paper figures.

Example:
    uv run python examples/paper_tools/record_agent_script_batch.py \
        --scenes-dir \
            output/new_generate_scene/living_room \
            output/new_generate_scene/meeting_room \
            output/new_generate_scene/office \
        --agent-run full-qwen3.7-plus \
        --batch-dir output/Paper/agent_videos \
        --ground-texture assets/textures/floor.png

Each discovered ``scene.yaml`` contributes ``<scene>/agent/<agent-run>/latest.py``.
``--agent-run`` accepts an exact directory name or a shared prefix; when several
directories match a prefix, the lexicographically latest one is used. Every scene
runs in a fresh child process because Genesis environments should not be reused
across independent recordings.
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
RECORD_SCRIPT = Path(__file__).with_name("record_agent_script.py").resolve()
_RESERVED_RECORDER_ARGS = (
    "--output",
    "--seed",
    "--add-ground",
    "--no-add-ground",
    "--ground-texture",
    "--RayTracer",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _discover_scenes(scenes_root: Path) -> list[Path]:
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
            "Find <scene>/agent/<agent-run>/latest.py under --scenes-dir paths and "
            "record one paper video per scene."
        )
    )
    parser.add_argument(
        "--scenes-dir",
        dest="scenes_dirs",
        type=Path,
        nargs="+",
        required=True,
        help="One or more root directories searched recursively for scene.yaml files.",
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
            "Directory where videos, logs, and "
            "record_agent_script_results.json are written."
        ),
    )
    parser.add_argument(
        "--ground-texture",
        type=Path,
        default=None,
        help="Optional image texture for each automatically added ground plane.",
    )
    parser.add_argument(
        "--RayTracer",
        dest="ray_tracer",
        action="store_true",
        help="Use Genesis RayTracer for recorded videos. Disabled by default.",
    )
    parser.add_argument(
        "--add-ground",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Add a ground plane when the scene YAML has no plane entity. "
            "Defaults to enabled."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Genesis seed passed to every recording. Defaults to 0.",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop after the first missing script or failed recording.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print discovered scripts and commands without executing or writing files.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting artifacts from an earlier recording batch.",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--max-scenes",
        type=int,
        default=None,
        help="Optional cap on the number of sorted scenes to record.",
    )
    selection.add_argument(
        "--scene-range",
        type=_parse_scene_range,
        default=None,
        metavar="X-Y",
        help="Record sorted scenes X through Y (1-based, inclusive).",
    )
    args, recorder_args = parser.parse_known_args()
    if recorder_args[:1] == ["--"]:
        recorder_args = recorder_args[1:]
    return args, recorder_args


def _validate_args(args: argparse.Namespace, recorder_args: list[str]) -> str:
    agent_run = args.agent_run.strip()
    if not agent_run or Path(agent_run).name != agent_run or agent_run in {".", ".."}:
        raise ValueError("--agent-run must be one directory name, not a path.")
    if args.max_scenes is not None and args.max_scenes < 1:
        raise ValueError("--max-scenes must be at least 1.")
    if args.ground_texture is not None and not args.add_ground:
        raise ValueError("--ground-texture requires --add-ground.")
    for token in recorder_args:
        if any(
            token == reserved or token.startswith(f"{reserved}=")
            for reserved in _RESERVED_RECORDER_ARGS
        ):
            reserved_text = ", ".join(_RESERVED_RECORDER_ARGS)
            raise ValueError(
                f"Recorder arguments cannot override {reserved_text}; configure "
                "them through the batch recorder."
            )
    return agent_run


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


def _write_summary(
    path: Path,
    *,
    status: str,
    args: argparse.Namespace,
    agent_run: str,
    selected_scenes: list[Path],
    runs: list[dict[str, Any]],
    recorder_args: list[str],
    started_at: str,
) -> None:
    processed = [run for run in runs if run.get("status") != "dry_run"]
    succeeded = sum(run.get("success") is True for run in processed)
    failed = sum(run.get("success") is False for run in processed)
    payload = {
        "status": status,
        "scenes_dir": (
            str(args.scenes_dirs[0]) if len(args.scenes_dirs) == 1 else None
        ),
        "scenes_dirs": [str(path) for path in args.scenes_dirs],
        "agent_run_query": agent_run,
        "batch_dir": str(args.batch_dir),
        "ground_texture": (
            str(args.ground_texture) if args.ground_texture is not None else None
        ),
        "add_ground": bool(args.add_ground),
        "ray_tracer": bool(args.ray_tracer),
        "seed": args.seed,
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
        "runs": runs,
        "recorder_args": recorder_args,
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    args, recorder_args = parse_args()
    agent_run = _validate_args(args, recorder_args)
    args.scenes_dirs = [
        scenes_dir.expanduser().resolve() for scenes_dir in args.scenes_dirs
    ]
    args.batch_dir = args.batch_dir.expanduser().resolve()
    if args.ground_texture is not None:
        args.ground_texture = args.ground_texture.expanduser().resolve()

    missing_scenes_dirs = [
        scenes_dir for scenes_dir in args.scenes_dirs if not scenes_dir.is_dir()
    ]
    if missing_scenes_dirs:
        missing_text = ", ".join(str(path) for path in missing_scenes_dirs)
        raise SystemExit(f"error: scenes directories not found: {missing_text}")
    if args.ground_texture is not None and not args.ground_texture.is_file():
        raise SystemExit(f"error: ground texture not found: {args.ground_texture}")

    scene_dirs = sorted(
        {
            scene_dir
            for scenes_root in args.scenes_dirs
            for scene_dir in _discover_scenes(scenes_root)
        }
    )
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
        roots_text = ", ".join(str(path) for path in args.scenes_dirs)
        raise SystemExit(f"error: no scene.yaml found under: {roots_text}")
    _ensure_unique_scene_names(scene_dirs)

    videos_dir = args.batch_dir / "videos"
    logs_dir = args.batch_dir / "logs"
    summary_path = args.batch_dir / "record_agent_script_results.json"
    managed_outputs_exist = summary_path.exists() or any(
        path.is_dir() and any(path.iterdir()) for path in (videos_dir, logs_dir)
    )
    if not args.dry_run and managed_outputs_exist and not args.overwrite:
        raise SystemExit(
            "error: this batch directory already contains recording artifacts; "
            "use --overwrite to replace them"
        )
    if not args.dry_run:
        videos_dir.mkdir(parents=True, exist_ok=True)
        logs_dir.mkdir(parents=True, exist_ok=True)

    print("Scenes dirs:")
    for scenes_dir in args.scenes_dirs:
        print(f"  - {scenes_dir}")
    print(f"Agent run:        {agent_run}")
    print(f"Batch dir:        {args.batch_dir}")
    print(f"Ground texture:   {args.ground_texture or 'default'}")
    print(f"Renderer:         {'raytracer' if args.ray_tracer else 'rasterizer'}")
    print(f"Seed:             {args.seed}")
    print(f"Discovered:       {discovered_scene_count}")
    print(f"Selected:         {len(scene_dirs)}")
    print("---")

    started_at = _utc_now_iso()
    runs: list[dict[str, Any]] = []
    for index, scene_dir in enumerate(scene_dirs, start=1):
        scene_name = scene_dir.name
        script_path, selected_agent_run, matching_agent_runs = _resolve_agent_script(
            scene_dir, agent_run
        )
        video_path = videos_dir / f"{scene_name}.mp4"
        log_path = logs_dir / f"{scene_name}.log"
        cmd = [
            sys.executable,
            str(RECORD_SCRIPT),
            str(script_path),
            "--output",
            str(video_path),
            "--seed",
            str(args.seed),
        ]
        if args.ray_tracer:
            cmd.append("--RayTracer")
        if args.add_ground:
            cmd.append("--add-ground")
        if args.ground_texture is not None:
            cmd.extend(("--ground-texture", str(args.ground_texture)))
        cmd.extend(recorder_args)

        print(f"[{index}/{len(scene_dirs)}] {scene_name}")
        print(f"  Agent run: {selected_agent_run or 'NOT FOUND'}")
        if len(matching_agent_runs) > 1:
            print(
                f"  Matches: {len(matching_agent_runs)}; selected latest: "
                f"{selected_agent_run}"
            )
        print(f"  Script: {script_path}")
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
                    "log_path": str(log_path),
                    "status": "dry_run",
                    "success": None,
                }
            )
            continue

        if video_path.exists():
            video_path.unlink()
        run_started = time.monotonic()
        if not script_path.is_file():
            run = {
                "scene": scene_name,
                "scene_dir": str(scene_dir),
                "agent_run": selected_agent_run,
                "matching_agent_runs": matching_agent_runs,
                "script_path": str(script_path),
                "video_path": str(video_path),
                "log_path": str(log_path),
                "status": "missing_script",
                "success": False,
                "exit_code": None,
                "duration_seconds": 0.0,
                "error": "No matching agent latest.py was found.",
            }
            runs.append(run)
            print(f"  Result: FAIL ({run['error']})")
        else:
            child_env = os.environ.copy()
            child_env["PYTHONUNBUFFERED"] = "1"
            log_tail: deque[str] = deque(maxlen=40)
            exit_code = 1
            process_error: str | None = None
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
                process_error = str(exc)

            success = exit_code == 0 and video_path.is_file() and process_error is None
            if process_error is None and exit_code != 0:
                process_error = f"Recorder exited with code {exit_code}."
            elif process_error is None and not video_path.is_file():
                process_error = "Recorder exited without creating the video."
            run = {
                "scene": scene_name,
                "scene_dir": str(scene_dir),
                "agent_run": selected_agent_run,
                "matching_agent_runs": matching_agent_runs,
                "script_path": str(script_path),
                "video_path": str(video_path),
                "log_path": str(log_path),
                "status": "completed" if success else "failed",
                "success": success,
                "exit_code": exit_code,
                "duration_seconds": round(time.monotonic() - run_started, 3),
                "error": process_error,
                "log_tail": list(log_tail) if not success else [],
            }
            runs.append(run)
            print(f"  Result: {'PASS' if success else 'FAIL'}")

        _write_summary(
            summary_path,
            status="running",
            args=args,
            agent_run=agent_run,
            selected_scenes=scene_dirs,
            runs=runs,
            recorder_args=recorder_args,
            started_at=started_at,
        )
        if args.stop_on_error and runs[-1].get("success") is False:
            break

    if not args.dry_run:
        _write_summary(
            summary_path,
            status="completed",
            args=args,
            agent_run=agent_run,
            selected_scenes=scene_dirs,
            runs=runs,
            recorder_args=recorder_args,
            started_at=started_at,
        )
        print(f"Summary: {summary_path}")

    failed = any(run.get("success") is False for run in runs)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
