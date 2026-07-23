"""Extract one frame from every agent-check video for Figure 4.

By default, videos are discovered under ``output/agent_check`` and frames at
1 second are written to::

    output/Paper/Figure4/agent_check/<scene>/<model>/<video_stem>.png

The experiment directory names are normalized to the short model names
``deepseek`` and ``qwen``.

Example:
    uv run python examples/paper_tools/extract_agent_check_frames.py
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_ROOT = REPO_ROOT / "output" / "agent_check"
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "output" / "Paper" / "Figure4" / "agent_check"


def parse_args() -> argparse.Namespace:
    """Parse frame extraction options."""
    parser = argparse.ArgumentParser(
        description="Extract a frame from each agent-check video with ffmpeg."
    )
    parser.add_argument(
        "--input-root",
        type=Path,
        default=DEFAULT_INPUT_ROOT,
        help=f"Agent-check input root (default: {DEFAULT_INPUT_ROOT}).",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help=f"Frame output root (default: {DEFAULT_OUTPUT_ROOT}).",
    )
    parser.add_argument(
        "--timestamp",
        type=float,
        default=1.0,
        metavar="SECONDS",
        help="Frame timestamp in seconds (default: 1.0).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace PNG files that already exist.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned input/output pairs without invoking ffmpeg.",
    )
    args = parser.parse_args()
    if args.timestamp < 0:
        parser.error("--timestamp must be greater than or equal to zero")
    return args


def short_model_name(experiment_name: str) -> str:
    """Convert an agent-check experiment directory name to a short model name."""
    if experiment_name.startswith("full-deepseek-"):
        return "deepseek"
    if experiment_name.startswith("full-qwen"):
        return "qwen"
    raise ValueError(f"Unrecognized experiment directory: {experiment_name}")


def discover_videos(input_root: Path) -> list[tuple[Path, Path]]:
    """Return ``(video, relative output)`` pairs in deterministic order."""
    if not input_root.is_dir():
        raise FileNotFoundError(f"Input root does not exist: {input_root}")

    discovered: list[tuple[Path, Path]] = []
    for videos_dir in sorted(input_root.glob("*/*/videos")):
        scene_name = videos_dir.parents[1].name
        model_name = short_model_name(videos_dir.parent.name)
        for video_path in sorted(videos_dir.glob("*.mp4")):
            relative_output = Path(scene_name) / model_name / f"{video_path.stem}.png"
            discovered.append((video_path, relative_output))

    if not discovered:
        raise FileNotFoundError(f"No MP4 videos found under: {input_root}")
    return discovered


def extract_frame(
    video_path: Path,
    output_path: Path,
    timestamp: float,
    *,
    overwrite: bool,
) -> None:
    """Use ffmpeg to extract one PNG frame at the requested timestamp."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{timestamp:g}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-y" if overwrite else "-n",
        str(output_path),
    ]
    subprocess.run(command, check=True)


def main() -> None:
    """Discover all videos and extract their frames."""
    args = parse_args()
    input_root = args.input_root.resolve()
    output_root = args.output_root.resolve()
    jobs = discover_videos(input_root)

    if not args.dry_run and shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg was not found on PATH")

    extracted = 0
    skipped = 0
    for video_path, relative_output in jobs:
        output_path = output_root / relative_output
        if output_path.exists() and not args.overwrite:
            print(f"SKIP {output_path}")
            skipped += 1
            continue

        print(f"{video_path} -> {output_path}")
        if not args.dry_run:
            extract_frame(
                video_path,
                output_path,
                args.timestamp,
                overwrite=args.overwrite,
            )
        extracted += 1

    action = "would extract" if args.dry_run else "extracted"
    print(f"Done: {action} {extracted} frame(s), skipped {skipped}.")


if __name__ == "__main__":
    main()
