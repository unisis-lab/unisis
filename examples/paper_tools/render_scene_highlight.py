"""Render a Genesis scene and highlight selected entities from native masks.

Example:
    uv run python examples/paper_tools/render_scene_highlight.py \
        --scene-yaml output/new_generate_scene/004_living_room/scene.yaml \
        --entities remote_control ceramic_mug \
        --modes both box --colors 255 196 0 40 170 255 \
        --camera-pos 3.5 -4.0 2.6 --camera-lookat 0 0 0.6
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from unisis.engine.config import Device
from unisis.synthesis.utils import BaseEnvConfig, UnisisBaseEnv

DEFAULT_SCENE_YAML = "output/new_generate_scene/004_living_room/scene.yaml"
DEFAULT_OUTPUT_PATH = Path("output/new_generate_scene/004_living_room/highlight.png")


def parse_args() -> argparse.Namespace:
    """Parse scene, camera, target entity, and annotation settings."""
    parser = argparse.ArgumentParser(
        description="Render a Genesis scene with segmentation-based entity annotations."
    )
    parser.add_argument(
        "--scene-yaml",
        type=Path,
        default=Path(DEFAULT_SCENE_YAML),
        help="Scene YAML to render.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output image path.",
    )
    parser.add_argument(
        "--entities",
        nargs="+",
        default=["remote_control"],
        metavar="ENTITY",
        help="Scene entity IDs to highlight. Defaults to remote_control.",
    )
    parser.add_argument(
        "--modes",
        choices=("mask", "highlight", "box", "both"),
        nargs="+",
        default=None,
        metavar="MODE",
        help="One mode per entity: surface mask, outer glow, outline, or both. Defaults to both.",
    )
    parser.add_argument(
        "--colors",
        type=int,
        nargs="+",
        default=None,
        metavar="RGB",
        help=(
            "One RGB triplet per entity, flattened in entity order. Defaults to "
            "255 196 0 for every entity."
        ),
    )
    parser.add_argument(
        "--highlight-alpha",
        type=float,
        default=0.45,
        help="Surface-mask opacity and maximum outer-glow opacity. Defaults to 0.45.",
    )
    parser.add_argument(
        "--glow-radius",
        type=int,
        default=16,
        help="Outer-glow radius in pixels. Defaults to 16.",
    )
    parser.add_argument(
        "--box-thickness",
        type=int,
        default=3,
        help="Segmentation-outline thickness in pixels. Defaults to 3.",
    )
    parser.add_argument(
        "--camera-pos",
        type=float,
        nargs=3,
        default=(3.5, 0.0, 2.5),
        metavar=("X", "Y", "Z"),
        help="Genesis camera position.",
    )
    parser.add_argument(
        "--camera-lookat",
        type=float,
        nargs=3,
        default=(0.0, 0.0, 0.5),
        metavar=("X", "Y", "Z"),
        help="Genesis camera look-at point.",
    )
    parser.add_argument(
        "--camera-fov",
        type=float,
        default=40.0,
        help="Genesis camera field of view in degrees. Defaults to 40.",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        nargs=2,
        default=(1280, 720),
        metavar=("WIDTH", "HEIGHT"),
        help="Rendered image resolution. Defaults to 1280 720.",
    )
    parser.add_argument(
        "--add-ground",
        action="store_true",
        help="Add a default Genesis ground plane when the YAML has none.",
    )
    parser.add_argument(
        "--shadows",
        action="store_true",
        help="Enable rendered shadows. Shadows are disabled by default.",
    )
    return parser.parse_args()


def as_numpy(value: Any) -> np.ndarray:
    """Convert a Genesis tensor or array to a NumPy array."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def resolve_scene_path(path: Path) -> Path:
    """Resolve a scene path and report a useful error when it is missing."""
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Scene YAML does not exist: {resolved}")
    return resolved


def validate_args(args: argparse.Namespace) -> None:
    """Validate image annotation and camera values before initializing Genesis."""
    if not 0 <= args.highlight_alpha <= 1:
        raise ValueError("--highlight-alpha must be between 0 and 1.")
    if args.box_thickness <= 0:
        raise ValueError("--box-thickness must be positive.")
    if args.glow_radius <= 0:
        raise ValueError("--glow-radius must be positive.")
    if any(value <= 0 for value in args.resolution):
        raise ValueError("--resolution values must be positive.")
    if args.camera_fov <= 0:
        raise ValueError("--camera-fov must be positive.")


def annotation_styles(
    args: argparse.Namespace,
) -> dict[str, tuple[str, tuple[int, int, int]]]:
    """Build one mode and RGB color tuple for every requested entity."""
    modes = args.modes or ["both"] * len(args.entities)
    if len(modes) != len(args.entities):
        raise ValueError(
            f"Expected {len(args.entities)} --modes values, but received {len(modes)}."
        )

    flattened_colors = args.colors or [255, 196, 0] * len(args.entities)
    expected_color_values = len(args.entities) * 3
    if len(flattened_colors) != expected_color_values:
        raise ValueError(
            f"Expected {expected_color_values} --colors values (RGB per entity), "
            f"but received {len(flattened_colors)}."
        )
    if any(not 0 <= value <= 255 for value in flattened_colors):
        raise ValueError("--colors values must be between 0 and 255.")

    colors = [
        tuple(flattened_colors[index : index + 3])
        for index in range(0, expected_color_values, 3)
    ]
    return dict(zip(args.entities, zip(modes, colors, strict=True), strict=True))


def configure_shadows(env: UnisisBaseEnv, camera: Any, enabled: bool) -> None:
    """Apply the camera shadow option through the Genesis backend renderer."""
    backend = env.sim.get_backend()
    apply_shadow_config = getattr(backend, "_apply_rasterizer_shadow_config", None)
    if callable(apply_shadow_config):
        apply_shadow_config(camera, {"shadow": enabled})


def segmentation_ids_by_entity(
    env: UnisisBaseEnv, entity_names: list[str]
) -> dict[str, set[int]]:
    """Map requested Unisis entity IDs to native Genesis segmentation IDs."""
    available_names = sorted(
        entity.id for entity in env.sim.get_entity_manager().get_all_entities()
    )
    unknown = [name for name in entity_names if env.sim.get_entity(name) is None]
    if unknown:
        raise ValueError(
            f"Unknown entities: {', '.join(unknown)}. "
            f"Available entities: {', '.join(available_names)}"
        )

    backend_ids: dict[str, int] = {}
    for name in entity_names:
        entity = env.sim.get_entity(name)
        backend_id = entity.get_backend_index() if entity is not None else None
        if backend_id is None:
            raise RuntimeError(f"Entity {name!r} has no Genesis backend index.")
        backend_ids[name] = int(backend_id)
    native_scene = env.sim.get_scene()
    if native_scene is None:
        raise RuntimeError("Genesis scene is unavailable after build.")
    segmentation_map = native_scene.segmentation_idx_dict
    result = {
        name: {
            int(segmentation_id)
            for segmentation_id, entity_id in segmentation_map.items()
            if int(entity_id) == backend_id
        }
        for name, backend_id in backend_ids.items()
    }
    missing = [name for name, ids in result.items() if not ids]
    if missing:
        raise RuntimeError(
            f"Could not map entities to Genesis segmentation IDs: {', '.join(missing)}."
        )
    return result


def apply_outer_glow(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    color_bgr: tuple[int, int, int],
    *,
    radius: int,
    maximum_alpha: float,
) -> np.ndarray:
    """Blend a soft colored halo outside a mask without tinting its surface."""
    mask_u8 = mask.astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (radius * 2 + 1, radius * 2 + 1),
    )
    expanded = cv2.dilate(mask_u8, kernel)
    glow = cv2.GaussianBlur(expanded, (0, 0), sigmaX=max(radius / 2, 1))
    glow[mask] = 0
    alpha = (glow.astype(np.float32) / 255.0) * maximum_alpha
    color_layer = np.full_like(image_bgr, color_bgr)
    return np.clip(
        color_layer.astype(np.float32) * alpha[..., np.newaxis]
        + image_bgr.astype(np.float32) * (1 - alpha[..., np.newaxis]),
        0,
        255,
    ).astype(np.uint8)


def annotate_image(
    rgb: np.ndarray,
    segmentation: np.ndarray,
    segmentation_ids: dict[str, set[int]],
    *,
    styles: dict[str, tuple[str, tuple[int, int, int]]],
    highlight_alpha: float,
    glow_radius: int,
    box_thickness: int,
) -> np.ndarray:
    """Overlay selected entity masks and/or their visible segmentation outlines."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise RuntimeError(f"Expected an HxWx3 RGB frame, got {rgb.shape}.")
    if segmentation.shape[:2] != rgb.shape[:2]:
        raise RuntimeError(
            f"Segmentation shape {segmentation.shape[:2]} does not match RGB {rgb.shape[:2]}."
        )

    image_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    masks = {
        name: np.isin(segmentation, tuple(ids))
        for name, ids in segmentation_ids.items()
    }

    for entity_name, mask in masks.items():
        mode, color_rgb = styles[entity_name]
        color_bgr = tuple(reversed(color_rgb))
        if mode == "mask":
            overlay = image_bgr.copy()
            overlay[mask] = color_bgr
            image_bgr = cv2.addWeighted(
                overlay,
                highlight_alpha,
                image_bgr,
                1 - highlight_alpha,
                0,
            )

        if mode in {"highlight", "both"}:
            image_bgr = apply_outer_glow(
                image_bgr,
                mask,
                color_bgr,
                radius=glow_radius,
                maximum_alpha=highlight_alpha,
            )

        if mode in {"box", "both"}:
            contours, _ = cv2.findContours(
                mask.astype(np.uint8),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )
            if not contours:
                print(f"Warning: {entity_name!r} is not visible in this camera view.")
                continue
            cv2.drawContours(
                image_bgr,
                contours,
                -1,
                color_bgr,
                thickness=box_thickness,
                lineType=cv2.LINE_AA,
            )

    return image_bgr


def main() -> None:
    """Load one Genesis scene, render it once, and write an annotated image."""
    args = parse_args()
    validate_args(args)
    styles = annotation_styles(args)
    scene_yaml_path = resolve_scene_path(args.scene_yaml)
    width, height = (int(value) for value in args.resolution)

    env = UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU,
            genesis_precision="32",
            show_viewer=False,
            enable_unity_sync=False,
            auto_add_ground=args.add_ground,
            genesis_vis_options_kwargs={"segmentation_level": "entity"},
        )
    )
    try:
        env.load_scene_from_yaml(
            scene_yaml_path,
            auto_build=False,
            create_recording_camera=False,
        )
        camera_handle = env.sim.add_scene_camera(
            {
                "pos": tuple(args.camera_pos),
                "lookat": tuple(args.camera_lookat),
                "res": (width, height),
                "fov": float(args.camera_fov),
                "shadow": bool(args.shadows),
                "output": ("rgb",),
                "GUI": False,
            }
        )
        env.build_scene()

        stored = env.sim._sensor_handles.get(camera_handle)
        if not stored:
            raise RuntimeError(f"Scene camera handle {camera_handle!r} is unavailable.")
        camera = stored[0]
        configure_shadows(env, camera, enabled=args.shadows)
        ids_by_entity = segmentation_ids_by_entity(env, list(args.entities))

        rgb, _, segmentation, _ = camera.render(
            rgb=True,
            segmentation=True,
            colorize_seg=False,
        )
        if rgb is None or segmentation is None:
            raise RuntimeError(
                "Genesis camera did not return RGB and segmentation images."
            )
        rendered = annotate_image(
            as_numpy(rgb),
            as_numpy(segmentation),
            ids_by_entity,
            styles=styles,
            highlight_alpha=args.highlight_alpha,
            glow_radius=args.glow_radius,
            box_thickness=args.box_thickness,
        )
    finally:
        env.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), rendered):
        raise RuntimeError(f"Could not write image: {args.output}")
    print(f"Saved annotated scene image: {args.output}")


if __name__ == "__main__":
    main()
