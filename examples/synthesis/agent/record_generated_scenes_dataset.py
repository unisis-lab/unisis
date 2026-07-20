"""Discover generated Agent scripts and record one dataset per scene."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

RECORDER_SCRIPT = Path(__file__).with_name("record_agent_dataset_batch.py").resolve()
DEFAULT_ROOMS = ("living_room", "meeting_room", "office")


@dataclass(frozen=True, slots=True)
class SceneRecording:
    room: str
    scene_dir: Path
    run_dir: Path

    @property
    def script_path(self) -> Path:
        return self.run_dir / "latest.py"


class RecordingStatus:
    def __init__(
        self,
        path: Path,
        recordings: list[SceneRecording],
        output_dir: Path,
        agent_run_prefix: str,
    ) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._entries = {
            (recording.room, recording.scene_dir.name): {
                "scene": f"{recording.room}/{recording.scene_dir.name}",
                "script": str(recording.script_path),
                "dataset": str(
                    output_dir / agent_run_prefix / recording.scene_dir.name
                ),
                "status": "pending",
            }
            for recording in recordings
        }
        self._write()

    def update(
        self,
        recording: SceneRecording,
        status: str,
        *,
        returncode: int | None = None,
    ) -> None:
        with self._lock:
            entry = self._entries[(recording.room, recording.scene_dir.name)]
            entry["status"] = status
            entry["updated_at"] = datetime.now(timezone.utc).isoformat()
            if returncode is not None:
                entry["returncode"] = returncode
            self._write()

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self.path.with_suffix(".json.tmp")
        payload = {"scenes": list(self._entries.values())}
        temporary_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(self.path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Discover scenes, select the latest Agent run matching a prefix, and "
            "record a LeRobot dataset for every selected scene."
        )
    )
    parser.add_argument(
        "scenes_root",
        type=Path,
        help="Directory containing room folders such as living_room and office.",
    )
    parser.add_argument(
        "agent_run_prefix",
        help="Prefix matched against directories under each <scene>/agent directory.",
    )
    parser.add_argument(
        "--rooms",
        nargs="+",
        default=list(DEFAULT_ROOMS),
        help="Room folders to record. Defaults to living_room meeting_room office.",
    )
    parser.add_argument(
        "--scenes-per-room",
        type=int,
        default=30,
        help="Maximum sorted scenes recorded per room. Defaults to 30; use 0 for all.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("Dataset"),
        help="Dataset root. Data is stored under <root>/<prefix>/<room>/<scene>.",
    )
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Maximum scene recordings run concurrently. Defaults to 1.",
    )
    parser.add_argument("--record-hz", type=float, default=10.0)
    parser.add_argument("--camera-res", type=int, nargs=2, default=(256, 256))
    parser.add_argument("--cameras", default="front,wrist")
    parser.add_argument(
        "--camera-pos",
        type=float,
        nargs=3,
        default=(3.5, 0.0, 2.5),
        help="Fallback front-camera position when scene.yaml has no camera block.",
    )
    parser.add_argument(
        "--camera-lookat",
        type=float,
        nargs=3,
        default=(0.0, 0.0, 0.5),
        help="Fallback front-camera look-at when scene.yaml has no camera block.",
    )
    parser.add_argument(
        "--camera-fov",
        type=float,
        default=40.0,
        help="Fallback front-camera FOV when scene.yaml has no camera block.",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--vis", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--load-yaml-sensors", action="store_true")
    parser.add_argument(
        "--add-ground",
        action="store_true",
        help="Add the default Genesis ground plane to every recorded scene.",
    )
    parser.add_argument("--stop-on-error", action="store_true")
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Record even when a room has fewer matching scenes than requested.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print selected scripts and commands without recording.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.scenes_root.is_dir():
        raise ValueError(f"Scenes root does not exist: {args.scenes_root}")
    if not args.agent_run_prefix.strip():
        raise ValueError("agent_run_prefix cannot be empty.")
    if args.scenes_per_room < 0:
        raise ValueError("--scenes-per-room cannot be negative.")
    if args.episodes < 1:
        raise ValueError("--episodes must be at least 1.")
    if args.jobs < 1:
        raise ValueError("--jobs must be at least 1.")


def discover_recordings(
    args: argparse.Namespace,
) -> tuple[list[SceneRecording], list[str]]:
    recordings: list[SceneRecording] = []
    warnings: list[str] = []
    for room in args.rooms:
        room_recordings: list[SceneRecording] = []
        room_dir = args.scenes_root / room
        if not room_dir.is_dir():
            warnings.append(f"missing room directory: {room_dir}")
            continue
        scene_dirs = sorted(path.parent for path in room_dir.glob("*/scene.yaml"))
        for scene_dir in scene_dirs:
            agent_dir = scene_dir / "agent"
            matches = sorted(
                run_dir
                for run_dir in agent_dir.glob(f"{args.agent_run_prefix}*")
                if run_dir.is_dir() and (run_dir / "latest.py").is_file()
            )
            if not matches:
                warnings.append(
                    f"no matching Agent script: {agent_dir}/{args.agent_run_prefix}*/latest.py"
                )
                continue
            room_recordings.append(SceneRecording(room, scene_dir, matches[-1]))
        if args.scenes_per_room:
            room_recordings = room_recordings[: args.scenes_per_room]
        recordings.extend(room_recordings)
        if args.scenes_per_room and len(room_recordings) < args.scenes_per_room:
            warnings.append(
                f"room {room!r} has only {len(room_recordings)} matching scene(s); "
                f"requested {args.scenes_per_room}"
            )
    return recordings, warnings


def scene_camera(args: argparse.Namespace, scene_dir: Path) -> tuple[Any, Any, float]:
    payload = (
        yaml.safe_load((scene_dir / "scene.yaml").read_text(encoding="utf-8")) or {}
    )
    camera = payload.get("camera") if isinstance(payload, dict) else None
    camera = camera if isinstance(camera, dict) else {}
    return (
        camera.get("camera_pos", args.camera_pos),
        camera.get("camera_lookat", args.camera_lookat),
        float(camera.get("camera_fov", args.camera_fov)),
    )


def build_command(args: argparse.Namespace, recording: SceneRecording) -> list[str]:
    camera_pos, camera_lookat, camera_fov = scene_camera(args, recording.scene_dir)
    repo_id = f"{args.agent_run_prefix}/{recording.scene_dir.name}"
    command = [
        sys.executable,
        str(RECORDER_SCRIPT),
        str(recording.script_path),
        "--episodes",
        str(args.episodes),
        "--output-dir",
        str(args.output_dir),
        "--repo-id",
        repo_id,
        "--record-hz",
        str(args.record_hz),
        "--camera-res",
        *(str(value) for value in args.camera_res),
        "--cameras",
        args.cameras,
        "--camera-pos",
        *(str(value) for value in camera_pos),
        "--camera-lookat",
        *(str(value) for value in camera_lookat),
        "--camera-fov",
        str(camera_fov),
    ]
    if args.seed is not None:
        command.extend(("--seed", str(args.seed)))
    if args.vis:
        command.append("--vis")
    if args.resume:
        command.append("--resume")
    if args.load_yaml_sensors:
        command.append("--load-yaml-sensors")
    if args.add_ground:
        command.append("--add-ground")
    return command


def run_recording(
    recording: SceneRecording,
    command: list[str],
    status_file: RecordingStatus,
) -> tuple[SceneRecording, int]:
    status_file.update(recording, "running")
    try:
        returncode = subprocess.run(command, check=False).returncode
    except OSError:
        returncode = 127
    status_file.update(
        recording,
        "success" if returncode == 0 else "failed",
        returncode=returncode,
    )
    return recording, returncode


def main() -> int:
    args = parse_args()
    validate_args(args)
    recordings, warnings = discover_recordings(args)
    for warning in warnings:
        print(f"[record_generated_scenes_dataset] warning: {warning}")
    if not recordings:
        print(
            "[record_generated_scenes_dataset] no matching scripts found",
            file=sys.stderr,
        )
        return 1
    expected_count = args.scenes_per_room * len(args.rooms)
    if (
        args.scenes_per_room
        and len(recordings) != expected_count
        and not args.allow_incomplete
    ):
        print(
            f"[record_generated_scenes_dataset] expected {expected_count} scene(s), "
            f"but selected {len(recordings)}; use --allow-incomplete to continue",
            file=sys.stderr,
        )
        return 1

    print(
        f"[record_generated_scenes_dataset] selected {len(recordings)} scene(s); "
        f"dataset root={args.output_dir / args.agent_run_prefix}"
    )
    commands: list[tuple[SceneRecording, list[str]]] = []
    for index, recording in enumerate(recordings, start=1):
        command = build_command(args, recording)
        print(
            f"[{index}/{len(recordings)}] {recording.room}/{recording.scene_dir.name} "
            f"-> {recording.run_dir.name}"
        )
        print("  " + " ".join(command))
        commands.append((recording, command))
    if args.dry_run:
        return 0

    status_path = args.output_dir / args.agent_run_prefix / "recording_results.json"
    status_file = RecordingStatus(
        status_path,
        recordings,
        args.output_dir,
        args.agent_run_prefix,
    )
    print(f"[record_generated_scenes_dataset] status={status_path}")
    print(f"[record_generated_scenes_dataset] starting with jobs={args.jobs}")
    failures = 0
    first_failure_code = 1
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures: dict[Future[tuple[SceneRecording, int]], SceneRecording] = {
            executor.submit(run_recording, recording, command, status_file): recording
            for recording, command in commands
        }
        for future in as_completed(futures):
            recording, returncode = future.result()
            if returncode == 0:
                print(
                    f"[record_generated_scenes_dataset] finished: "
                    f"{recording.room}/{recording.scene_dir.name}"
                )
                continue
            failures += 1
            first_failure_code = returncode
            print(
                f"[record_generated_scenes_dataset] failed with exit code "
                f"{returncode}: {recording.script_path}",
                file=sys.stderr,
            )
            if args.stop_on_error:
                for pending in futures:
                    pending.cancel()
                break
    if args.stop_on_error and failures:
        return first_failure_code
    print(
        f"[record_generated_scenes_dataset] completed: "
        f"success={len(recordings) - failures}, failed={failures}"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
