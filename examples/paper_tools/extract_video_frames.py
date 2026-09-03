"""Extract ordered frames from a video at specified timestamps.

When a synchronized mask video is supplied, transparent PNGs are generated with
the mask stored in the alpha channel.

Example:
    uv run python examples/paper_tools/extract_video_frames.py \
        /path/to/input.mp4
        /path/to/frames
        --mask-video /path/to/mask.mp4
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
    parser.add_argument(
        "--mask-video",
        type=Path,
        default=None,
        help="Synchronized mask MP4. When set, output frames are transparent PNGs.",
    )
    parser.add_argument(
        "--mask-threshold",
        type=int,
        default=127,
        metavar="VALUE",
        help="Mask alpha threshold from 0 to 255. Defaults to 127.",
    )
    args = parser.parse_args()
    if not 0 <= args.mask_threshold <= 255:
        parser.error("--mask-threshold must be between 0 and 255")
    return args


def extract_frames(
    video_path: Path,
    output_dir: Path,
    timestamps_seconds: list[float],
    *,
    mask_video_path: Path | None = None,
    mask_threshold: int = 127,
) -> list[Path]:
    """Extract one frame per timestamp and return the saved paths."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Video does not exist: {video_path}")
    if any(timestamp < 0 for timestamp in timestamps_seconds):
        raise ValueError("All timestamps must be greater than or equal to zero.")
    if not 0 <= mask_threshold <= 255:
        raise ValueError("Mask threshold must be between 0 and 255.")
    if mask_video_path is not None and not mask_video_path.is_file():
        raise FileNotFoundError(f"Mask video does not exist: {mask_video_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    mask_capture = (
        cv2.VideoCapture(str(mask_video_path)) if mask_video_path is not None else None
    )
    if mask_capture is not None and not mask_capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open mask video: {mask_video_path}")

    saved_paths: list[Path] = []
    try:
        for index, timestamp in enumerate(timestamps_seconds, start=1):
            capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
            success, frame = capture.read()
            if not success:
                raise RuntimeError(f"Could not read a frame at {timestamp:g} seconds.")

            suffix = ".png" if mask_capture is not None else ".jpg"
            output_path = output_dir / (
                f"frame_{index:04d}_{timestamp:010.3f}s{suffix}"
            )
            output_frame = frame
            if mask_capture is not None:
                mask_capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
                mask_success, mask_frame = mask_capture.read()
                if not mask_success:
                    raise RuntimeError(
                        f"Could not read a mask frame at {timestamp:g} seconds."
                    )
                if mask_frame.shape[:2] != frame.shape[:2]:
                    raise ValueError(
                        "RGB and mask frame dimensions differ: "
                        f"{frame.shape[:2]} versus {mask_frame.shape[:2]}."
                    )
                mask_gray = cv2.cvtColor(mask_frame, cv2.COLOR_BGR2GRAY)
                alpha = (mask_gray >= mask_threshold).astype("uint8") * 255
                output_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2BGRA)
                output_frame[:, :, 3] = alpha

            if not cv2.imwrite(str(output_path), output_frame):
                raise RuntimeError(f"Could not write frame: {output_path}")
            saved_paths.append(output_path)
    finally:
        capture.release()
        if mask_capture is not None:
            mask_capture.release()

    return saved_paths


def main() -> None:
    """Run frame extraction and print the generated files."""
    args = parse_args()
    saved_paths = extract_frames(
        args.video_path,
        args.output_dir,
        args.times,
        mask_video_path=args.mask_video,
        mask_threshold=args.mask_threshold,
    )
    for path in saved_paths:
        print(path)


if __name__ == "__main__":
    main()
