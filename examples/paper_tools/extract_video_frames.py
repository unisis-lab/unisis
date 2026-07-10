"""Extract ordered frames from a video at specified timestamps.

Example:
    uv run python examples/paper_tools/extract_video_frames.py \
        /path/to/input.mp4
        /path/to/frames
        --times 0 1.5 3.25 10
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def parse_args() -> argparse.Namespace:
    """Parse the input video, output directory, and timestamps in seconds."""
    parser = argparse.ArgumentParser(
        description="Extract frames from a video at the given timestamps."
    )
    parser.add_argument("video_path", type=Path, help="Path to the input video.")
    parser.add_argument(
        "output_dir", type=Path, help="Directory in which to save extracted frames."
    )
    parser.add_argument(
        "--times",
        type=float,
        nargs="+",
        required=True,
        metavar="SECONDS",
        help="Timestamps in seconds. Frames are saved in this order.",
    )
    return parser.parse_args()


def extract_frames(
    video_path: Path,
    output_dir: Path,
    timestamps_seconds: list[float],
) -> list[Path]:
    """Extract one JPEG frame per timestamp and return the saved paths."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Video does not exist: {video_path}")
    if any(timestamp < 0 for timestamp in timestamps_seconds):
        raise ValueError("All timestamps must be greater than or equal to zero.")

    output_dir.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    saved_paths: list[Path] = []
    try:
        for index, timestamp in enumerate(timestamps_seconds, start=1):
            capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
            success, frame = capture.read()
            if not success:
                raise RuntimeError(f"Could not read a frame at {timestamp:g} seconds.")

            output_path = output_dir / f"frame_{index:04d}_{timestamp:010.3f}s.jpg"
            if not cv2.imwrite(str(output_path), frame):
                raise RuntimeError(f"Could not write frame: {output_path}")
            saved_paths.append(output_path)
    finally:
        capture.release()

    return saved_paths


def main() -> None:
    """Run frame extraction and print the generated files."""
    args = parse_args()
    saved_paths = extract_frames(args.video_path, args.output_dir, args.times)
    for path in saved_paths:
        print(path)


if __name__ == "__main__":
    main()
