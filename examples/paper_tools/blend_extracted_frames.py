"""Alpha-composite extracted video frames into one transparent PNG image.

Example:
    uv run python examples/paper_tools/blend_extracted_frames.py \
        /path/to/frames \
        /path/to/blended.png \
        --opacities 0.35 0.02 0.02 0.35
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

_IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    """Parse the extracted-frame directory, output path, and opacities."""
    parser = argparse.ArgumentParser(
        description="Alpha-composite all images in a directory into one PNG image."
    )
    parser.add_argument(
        "input_dir",
        type=Path,
        help="Directory containing extracted images; images are read by filename order.",
    )
    parser.add_argument("output_path", type=Path, help="Path of the output image.")
    parser.add_argument(
        "--opacities",
        type=float,
        nargs="+",
        metavar="OPACITY",
        default=None,
        help=(
            "One opacity from 0 to 1 per image. Images are composited in filename "
            "order; later images are drawn above earlier ones. Defaults to 0.5."
        ),
    )
    return parser.parse_args()


def image_paths_in_directory(input_dir: Path) -> list[Path]:
    """Return supported image files in lexicographic filename order."""
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Image directory does not exist: {input_dir}")

    image_paths = sorted(
        path for path in input_dir.iterdir() if path.suffix.lower() in _IMAGE_SUFFIXES
    )
    if not image_paths:
        raise FileNotFoundError(f"No supported images found in: {input_dir}")
    return image_paths


def blend_images(
    image_paths: list[Path],
    opacities: list[float] | None,
) -> np.ndarray:
    """Return a BGRA image produced by standard alpha compositing."""
    if opacities is None:
        opacities = [0.5] * len(image_paths)
    if len(opacities) != len(image_paths):
        raise ValueError(
            f"Expected {len(image_paths)} opacities for {len(image_paths)} images, "
            f"but received {len(opacities)}."
        )
    if any(not 0 <= opacity <= 1 for opacity in opacities):
        raise ValueError("All opacities must be between 0 and 1.")

    composite_bgr: np.ndarray | None = None
    composite_alpha: np.ndarray | None = None
    for image_path, opacity in zip(image_paths, opacities, strict=True):
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Could not read image: {image_path}")

        if composite_bgr is None:
            composite_bgr = np.zeros_like(image, dtype=np.float32)
            composite_alpha = np.zeros(image.shape[:2], dtype=np.float32)
        elif image.shape != composite_bgr.shape:
            raise ValueError(
                f"Image dimensions must match. {image_path} has shape {image.shape}, "
                f"expected {composite_bgr.shape}."
            )

        composite_bgr = image.astype(np.float32) * opacity + composite_bgr * (
            1 - opacity
        )
        composite_alpha = opacity + composite_alpha * (1 - opacity)

    bgr = np.divide(
        composite_bgr,
        composite_alpha[..., np.newaxis],
        out=np.zeros_like(composite_bgr),
        where=composite_alpha[..., np.newaxis] > 0,
    )
    alpha = np.clip(composite_alpha * 255, 0, 255).astype(np.uint8)
    return np.dstack((np.clip(bgr, 0, 255).astype(np.uint8), alpha))


def main() -> None:
    """Blend all extracted frames and save the resulting image."""
    args = parse_args()
    if args.output_path.suffix.lower() != ".png":
        raise ValueError("Alpha compositing requires a .png output path.")
    image_paths = image_paths_in_directory(args.input_dir)
    blended_image = blend_images(image_paths, args.opacities)

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output_path), blended_image):
        raise RuntimeError(f"Could not write blended image: {args.output_path}")

    print(f"Blended {len(image_paths)} images into: {args.output_path}")


if __name__ == "__main__":
    main()
