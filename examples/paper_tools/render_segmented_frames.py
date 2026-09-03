"""Render a still image by alpha-compositing selected RGB/mask video frames.

Example:
    uv run python examples/paper_tools/render_segmented_frames.py \
        output/Paper/record_video/rgb.mp4 \
        output/Paper/record_video/mask.mp4 \
        output/Paper/record_video/figure.png \
        --frames 0 60 120 --opacities 0.35 0.35 0.6
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    """Parse input videos, frame indices, opacities, and output path."""
    parser = argparse.ArgumentParser(
        description="Render selected segmented video frames into one image."
    )
    parser.add_argument(
        "rgb_video", type=Path, help="RGB MP4 from the segment recorder."
    )
    parser.add_argument(
        "mask_video", type=Path, help="Mask MP4 from the segment recorder."
    )
    parser.add_argument("output_path", type=Path, help="Path of the rendered image.")
    parser.add_argument(
        "--frames",
        type=int,
        nargs="+",
        required=True,
        metavar="INDEX",
        help="Zero-based frame indices, composited in the specified order.",
    )
    parser.add_argument(
        "--opacities",
        type=float,
        nargs="+",
        required=True,
        metavar="OPACITY",
        help="One opacity from 0 to 1 per selected frame.",
    )
    parser.add_argument(
        "--background-frame",
        type=int,
        default=None,
        metavar="INDEX",
        help="Zero-based RGB frame used as the full background. Defaults to the first selected frame.",
    )
    return parser.parse_args()


def open_video(path: Path, label: str) -> cv2.VideoCapture:
    """Open a video file and fail with context when it cannot be decoded."""
    if not path.is_file():
        raise FileNotFoundError(f"{label} video does not exist: {path}")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open {label} video: {path}")
    return capture


def read_frame(capture: cv2.VideoCapture, frame_index: int, label: str) -> np.ndarray:
    """Read one zero-based frame index from an opened video capture."""
    if frame_index < 0:
        raise ValueError("Frame indices must be greater than or equal to zero.")
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    success, frame = capture.read()
    if not success:
        raise RuntimeError(f"Could not read {label} frame {frame_index}.")
    return frame


def render_segmented_frames(
    rgb_capture: cv2.VideoCapture,
    mask_capture: cv2.VideoCapture,
    frame_indices: list[int],
    opacities: list[float],
    background_frame_index: int,
) -> np.ndarray:
    """Composite selected masked RGB frames over one RGB background frame."""
    if len(frame_indices) != len(opacities):
        raise ValueError(
            f"Expected {len(frame_indices)} opacities for {len(frame_indices)} frames, "
            f"but received {len(opacities)}."
        )
    if any(not 0 <= opacity <= 1 for opacity in opacities):
        raise ValueError("All opacities must be between 0 and 1.")

    background = read_frame(rgb_capture, background_frame_index, "RGB")
    composite = background.astype(np.float32)

    for frame_index, opacity in zip(frame_indices, opacities, strict=True):
        rgb_frame = read_frame(rgb_capture, frame_index, "RGB")
        mask_frame = read_frame(mask_capture, frame_index, "mask")
        if rgb_frame.shape != background.shape:
            raise ValueError(
                f"RGB frame {frame_index} has shape {rgb_frame.shape}, "
                f"expected {background.shape}."
            )
        if mask_frame.shape[:2] != background.shape[:2]:
            raise ValueError(
                f"Mask frame {frame_index} has shape {mask_frame.shape[:2]}, "
                f"expected {background.shape[:2]}."
            )

        mask_gray = cv2.cvtColor(mask_frame, cv2.COLOR_BGR2GRAY)
        alpha = (mask_gray >= 127).astype(np.float32) * opacity
        composite = rgb_frame.astype(np.float32) * alpha[
            ..., np.newaxis
        ] + composite * (1 - alpha[..., np.newaxis])

    return np.clip(composite, 0, 255).astype(np.uint8)


def main() -> None:
    """Render and save one composited still image."""
    args = parse_args()
    background_frame_index = (
        args.frames[0] if args.background_frame is None else args.background_frame
    )

    rgb_capture = open_video(args.rgb_video, "RGB")
    mask_capture = open_video(args.mask_video, "mask")
    try:
        rendered = render_segmented_frames(
            rgb_capture,
            mask_capture,
            args.frames,
            args.opacities,
            background_frame_index,
        )
    finally:
        rgb_capture.release()
        mask_capture.release()

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output_path), rendered):
        raise RuntimeError(f"Could not write rendered image: {args.output_path}")

    print(f"Rendered frames {args.frames} into: {args.output_path}")


if __name__ == "__main__":
    main()
