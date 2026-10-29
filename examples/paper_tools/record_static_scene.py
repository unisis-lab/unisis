"""Record a static scene YAML as synchronized RGB and foreground-mask MP4s.

Example:
    uv run python examples/paper_tools/record_static_scene.py \
        output/new_generate_scene/002_living_room_Figure3.1/scene_blocks.yaml \
        --output output/new_generate_scene/002_living_room_Figure3.1/render/blocks/rgb.mp4 \
        --camera-pos 3.2552 3.2071 2.3801 \
        --camera-lookat 2.6237 2.5765 1.9288 \
        --camera-fov 40.00
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from examples.paper_tools.record_franka_segment_video import (
    SegmentVideoEnv,
    scene_camera_config,
)
from unisis.engine.config import Device
from unisis.synthesis.utils import BaseEnvConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Record a static Genesis scene YAML as synchronized RGB and "
            "foreground-mask MP4s."
        )
    )
    parser.add_argument("scene_yaml", type=Path, help="Scene YAML to load.")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output RGB MP4 path.",
    )
    parser.add_argument(
        "--mask-output",
        type=Path,
        default=None,
        help="Output mask MP4 path. Defaults to mask.mp4 beside the RGB video.",
    )
    parser.add_argument(
        "--foreground-entities",
        nargs="+",
        default=None,
        metavar="ENTITY",
        help=(
            "Entity IDs included in the foreground mask. Defaults to every "
            "non-plane entity declared in the scene YAML."
        ),
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=120,
        help="Simulation steps to record after the initial frame. Defaults to 120.",
    )
    parser.add_argument("--fps", type=float, default=60.0)
    parser.add_argument(
        "--resolution",
        type=int,
        nargs=2,
        default=(1280, 720),
        metavar=("WIDTH", "HEIGHT"),
    )
    parser.add_argument("--camera-pos", type=float, nargs=3, metavar=("X", "Y", "Z"))
    parser.add_argument("--camera-lookat", type=float, nargs=3, metavar=("X", "Y", "Z"))
    parser.add_argument("--camera-fov", type=float)
    parser.add_argument("--shadows", action="store_true")
    parser.add_argument("--add-ground", action="store_true")
    parser.add_argument("-v", "--vis", action="store_true")
    args = parser.parse_args()

    if not args.scene_yaml.expanduser().is_file():
        parser.error(f"scene YAML not found: {args.scene_yaml}")
    if args.steps < 0:
        parser.error("--steps must be greater than or equal to zero")
    if args.fps <= 0:
        parser.error("--fps must be positive")
    if any(value <= 0 for value in args.resolution):
        parser.error("--resolution values must be positive")
    return args


def default_foreground_entities(scene_yaml: Path) -> list[str]:
    """Return IDs of all non-plane entities declared in a scene YAML."""
    with scene_yaml.open(encoding="utf-8") as stream:
        document = yaml.safe_load(stream) or {}
    scene = document.get("scene", document)
    entities = scene.get("entities") or []
    result = [
        str(entity["id"])
        for entity in entities
        if isinstance(entity, dict)
        and entity.get("id") is not None
        and str(entity.get("type", "")).lower() != "plane"
    ]
    if not result:
        raise ValueError(f"No non-plane entities found in scene YAML: {scene_yaml}")
    return result


def main() -> None:
    args = parse_args()
    scene_yaml = args.scene_yaml.expanduser().resolve()
    rgb_path = args.output.expanduser().resolve()
    mask_path = (
        args.mask_output.expanduser().resolve()
        if args.mask_output is not None
        else rgb_path.with_name("mask.mp4")
    )
    foreground_entities = args.foreground_entities or default_foreground_entities(
        scene_yaml
    )
    camera_config = scene_camera_config(scene_yaml, args)

    env = SegmentVideoEnv(
        BaseEnvConfig(
            device=Device.CPU,
            genesis_precision="32",
            show_viewer=args.vis,
            enable_unity_sync=False,
            auto_add_ground=args.add_ground,
            genesis_vis_options_kwargs={"segmentation_level": "entity"},
        )
    )
    try:
        env.load_scene_from_yaml(
            scene_yaml,
            auto_build=False,
            create_recording_camera=False,
        )
        camera_handle = env.sim.add_scene_camera(camera_config)
        env.build_scene()
        env.configure_segment_camera(camera_handle)
        env.resolve_foreground_entities(list(foreground_entities))
        env.start_segment_recording(
            rgb_path=rgb_path,
            mask_path=mask_path,
            fps=args.fps,
        )
        try:
            for _ in range(args.steps):
                env.step()
        finally:
            env.stop_segment_recording()

        print(f"Saved {env.captured_frames} synchronized frames.")
        print(f"RGB video:  {rgb_path}")
        print(f"Mask video: {mask_path}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
