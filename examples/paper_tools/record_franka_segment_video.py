"""Record an alphabet-soup task with Genesis RGB and foreground-mask videos.

Example:
    uv run python examples/paper_tools/record_franka_segment_video.py \
        --foreground-entities franka alphabet_soup_1 \
        --output-dir output/Paper/record_video
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from unisis.engine.config import Device
from unisis.synthesis.utils import (
    BaseEnvConfig,
    UnisisBaseEnv,
    close_gripper,
    grasp_object,
    move_relative_pose,
    open_gripper,
    put_into_region,
)

ALPHABET_SOUP_NAME = "alphabet_soup_1"
BASKET_NAME = "basket_1"
BASKET_CONTAIN_REGION = "contain_region"
DEFAULT_SCENE_YAML = "franka_0_alphabet_soup_basket.yaml"
DEFAULT_OUTPUT_DIR = Path("output/Paper/record_video")
DEFAULT_RECORDING_RESOLUTION = (1280, 720)
DEFAULT_RECORDING_FPS = 60.0
PRE_TASK_SETTLE_MS = 200
POST_TASK_HOLD_MS = 1000

ALPHABET_SOUP_GRASP_KWARGS = {
    "grasp_context": {
        "pregrasp_offset": 0.08,
        "width_clearance": 0.005,
        "max_gripper_width": 0.078,
    },
    "grasp_engine": {
        "world_center_up": {
            "init": {},
            "context": {
                "world_top_inset": 0.03,
                "closing_axis": "world_x",
            },
        }
    },
}

BASKET_PLACEMENT_KWARGS = {
    "preplace_offset": 0.1,
    "approach_axis": "-z",
    "clearance": 0.005,
    "bottom_clearance": 0.15,
    "settle_steps": 80,
}


def parse_args() -> argparse.Namespace:
    """Parse scene, camera, foreground, and output options."""
    parser = argparse.ArgumentParser(
        description="Record a Genesis RGB video and entity foreground-mask video."
    )
    parser.add_argument(
        "--scene-yaml",
        default=DEFAULT_SCENE_YAML,
        help="Scene YAML under examples/lab, or a full path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for rgb.mp4 and mask.mp4.",
    )
    parser.add_argument(
        "--foreground-entities",
        nargs="+",
        default=["franka", ALPHABET_SOUP_NAME],
        metavar="ENTITY",
        help="Scene entity IDs included in the white foreground mask.",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        nargs=2,
        default=DEFAULT_RECORDING_RESOLUTION,
        metavar=("WIDTH", "HEIGHT"),
        help="Video resolution. Defaults to 1280 720.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=DEFAULT_RECORDING_FPS,
        help="Target recording frame rate. Defaults to 60.",
    )
    parser.add_argument(
        "--camera-pos",
        type=float,
        nargs=3,
        default=None,
        metavar=("X", "Y", "Z"),
        help="Override the scene YAML camera position.",
    )
    parser.add_argument(
        "--camera-lookat",
        type=float,
        nargs=3,
        default=None,
        metavar=("X", "Y", "Z"),
        help="Override the scene YAML camera look-at point.",
    )
    parser.add_argument(
        "--camera-fov",
        type=float,
        default=None,
        help="Override the scene YAML camera field of view in degrees.",
    )
    parser.add_argument(
        "--shadows",
        action="store_true",
        help="Enable rendered shadows. Shadows are disabled by default for recording.",
    )
    parser.add_argument(
        "-v", "--vis", action="store_true", help="Show the Genesis viewer."
    )
    return parser.parse_args()


def resolve_scene_yaml_path(scene_yaml: str) -> Path:
    """Resolve a supplied YAML path, falling back to examples/lab."""
    path = Path(scene_yaml).expanduser()
    if path.is_file():
        return path.resolve()

    repo_root = Path(__file__).resolve().parents[2]
    if len(path.parts) == 1:
        lab_path = (repo_root / "examples" / "lab" / path.name).resolve()
        if lab_path.is_file():
            return lab_path

    resolved = path.resolve()
    if resolved.is_file():
        return resolved
    raise FileNotFoundError(
        f"Scene YAML not found: {scene_yaml!r} (tried examples/lab and {resolved})"
    )


def scene_camera_config(
    scene_yaml_path: Path, args: argparse.Namespace
) -> dict[str, Any]:
    """Read the YAML camera defaults and apply command-line overrides."""
    with scene_yaml_path.open(encoding="utf-8") as stream:
        document = yaml.safe_load(stream) or {}
    scene = document.get("scene", document)
    camera = scene.get("camera") or {}

    position = args.camera_pos or camera.get("camera_pos") or (3.5, 0.0, 2.5)
    lookat = args.camera_lookat or camera.get("camera_lookat") or (0.0, 0.0, 0.5)
    fov = args.camera_fov or camera.get("camera_fov") or 40.0
    width, height = (int(value) for value in args.resolution)
    if width <= 0 or height <= 0:
        raise ValueError("--resolution values must be positive.")
    if args.fps <= 0:
        raise ValueError("--fps must be positive.")

    return {
        "pos": tuple(float(value) for value in position),
        "lookat": tuple(float(value) for value in lookat),
        "res": (width, height),
        "fov": float(fov),
        "shadow": bool(args.shadows),
        "output": ("rgb",),
        "GUI": False,
    }


def _as_numpy(value: Any) -> np.ndarray:
    """Convert a Genesis array or tensor to a NumPy array."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


class SegmentVideoEnv(UnisisBaseEnv):
    """Base environment that captures RGB and selected-entity masks while stepping."""

    def __init__(self, config: BaseEnvConfig) -> None:
        super().__init__(config)
        self._segment_camera: Any | None = None
        self._foreground_segmentation_ids: set[int] = set()
        self._recording_active = False
        self._recording_elapsed_seconds = 0.0
        self._next_capture_seconds = 0.0
        self._recording_fps = 0.0
        self._rgb_writer: cv2.VideoWriter | None = None
        self._mask_writer: cv2.VideoWriter | None = None
        self._frame_size: tuple[int, int] | None = None
        self.captured_frames = 0

    def configure_segment_camera(self, handle: str) -> None:
        """Bind the camera registered through ``sim.add_scene_camera``."""
        stored = self.sim._sensor_handles.get(handle)
        if not stored:
            raise RuntimeError(f"Segment camera handle {handle!r} is unavailable.")
        self._segment_camera = stored[0]
        config = stored[1]
        backend = self.sim.get_backend()
        apply_shadow_config = getattr(backend, "_apply_rasterizer_shadow_config", None)
        if callable(apply_shadow_config):
            apply_shadow_config(self._segment_camera, config)

    def resolve_foreground_entities(self, entity_names: list[str]) -> None:
        """Resolve scene entity IDs to native Genesis segmentation IDs."""
        available_names = sorted(
            entity.id for entity in self.sim.get_entity_manager().get_all_entities()
        )
        unknown = [name for name in entity_names if self.sim.get_entity(name) is None]
        if unknown:
            raise ValueError(
                f"Unknown foreground entities: {', '.join(unknown)}. "
                f"Available entities: {', '.join(available_names)}"
            )

        backend_ids: set[int] = set()
        for name in entity_names:
            entity = self.sim.get_entity(name)
            backend_id = entity.get_backend_index() if entity is not None else None
            if backend_id is None:
                raise RuntimeError(f"Entity {name!r} has no Genesis backend index.")
            backend_ids.add(int(backend_id))

        native_scene = self.sim.get_scene()
        if native_scene is None:
            raise RuntimeError("Genesis scene is unavailable after build.")
        segmentation_map = native_scene.segmentation_idx_dict
        foreground_ids = {
            int(segmentation_id)
            for segmentation_id, entity_id in segmentation_map.items()
            if int(entity_id) in backend_ids
        }
        if not foreground_ids:
            raise RuntimeError(
                "Could not map foreground entities to Genesis segmentation IDs. "
                f"Backend IDs: {sorted(backend_ids)}; segmentation map: {segmentation_map}"
            )
        self._foreground_segmentation_ids = foreground_ids

    def start_segment_recording(
        self,
        *,
        rgb_path: Path,
        mask_path: Path,
        fps: float,
    ) -> None:
        """Start synchronized RGB and black/white mask recording."""
        if self._segment_camera is None:
            raise RuntimeError("Segment camera has not been configured.")
        if not self._foreground_segmentation_ids:
            raise RuntimeError("Foreground segmentation IDs have not been resolved.")
        if self._recording_active:
            raise RuntimeError("Segment recording is already active.")

        rgb_path.parent.mkdir(parents=True, exist_ok=True)
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        self._rgb_path = rgb_path
        self._mask_path = mask_path
        self._recording_fps = float(fps)
        self._recording_elapsed_seconds = 0.0
        self._next_capture_seconds = 1.0 / self._recording_fps
        self.captured_frames = 0
        self._recording_active = True
        try:
            self._capture_frame()
        except Exception:
            self._recording_active = False
            self._release_writers()
            raise

    def stop_segment_recording(self) -> None:
        """Release both video writers after the final captured frame."""
        self._recording_active = False
        self._release_writers()

    def _release_writers(self) -> None:
        for writer in (self._rgb_writer, self._mask_writer):
            if writer is not None:
                writer.release()
        self._rgb_writer = None
        self._mask_writer = None

    def _create_writers(
        self, width: int, height: int, rgb_path: Path, mask_path: Path
    ) -> None:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._rgb_writer = cv2.VideoWriter(
            str(rgb_path), fourcc, self._recording_fps, (width, height)
        )
        self._mask_writer = cv2.VideoWriter(
            str(mask_path), fourcc, self._recording_fps, (width, height)
        )
        if not self._rgb_writer.isOpened() or not self._mask_writer.isOpened():
            self._release_writers()
            raise RuntimeError(
                f"Could not open MP4 writers for {rgb_path} and {mask_path}."
            )

    def _capture_frame(self) -> None:
        if self._segment_camera is None:
            raise RuntimeError("Segment camera has not been configured.")
        rgb, _, segmentation, _ = self._segment_camera.render(
            rgb=True,
            segmentation=True,
            colorize_seg=False,
        )
        if rgb is None or segmentation is None:
            raise RuntimeError(
                "Genesis camera did not return both RGB and segmentation frames."
            )

        rgb_array = _as_numpy(rgb)
        segmentation_array = _as_numpy(segmentation)
        if rgb_array.ndim != 3 or rgb_array.shape[2] != 3:
            raise RuntimeError(f"Expected an HxWx3 RGB frame, got {rgb_array.shape}.")
        if segmentation_array.shape[:2] != rgb_array.shape[:2]:
            raise RuntimeError(
                "RGB and segmentation dimensions differ: "
                f"{rgb_array.shape[:2]} versus {segmentation_array.shape[:2]}."
            )

        if rgb_array.dtype != np.uint8:
            rgb_array = np.clip(
                rgb_array * 255 if rgb_array.max() <= 1 else rgb_array, 0, 255
            )
            rgb_array = rgb_array.astype(np.uint8)
        height, width = rgb_array.shape[:2]
        if self._frame_size is None:
            self._frame_size = (width, height)
            self._create_writers(
                width,
                height,
                self._rgb_path,
                self._mask_path,
            )
        elif self._frame_size != (width, height):
            raise RuntimeError(
                f"Camera frame size changed from {self._frame_size} to {(width, height)}."
            )

        mask = np.isin(segmentation_array, tuple(self._foreground_segmentation_ids))
        mask_bgr = cv2.cvtColor((mask.astype(np.uint8) * 255), cv2.COLOR_GRAY2BGR)
        self._rgb_writer.write(cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR))
        self._mask_writer.write(mask_bgr)
        self.captured_frames += 1

    def step(self, duration_ms: float | int | None = None) -> None:
        """Step physics and sample both videos at the target wall-clock simulation rate."""
        steps = 1 if duration_ms is None else self.milliseconds_to_steps(duration_ms)
        for _ in range(steps):
            super().step()
            if not self._recording_active:
                continue
            self._recording_elapsed_seconds += self.get_sim_dt_seconds()
            if self._recording_elapsed_seconds + 1e-9 >= self._next_capture_seconds:
                self._capture_frame()
                self._next_capture_seconds += 1.0 / self._recording_fps


def put_alphabet_soup_in_basket(env: UnisisBaseEnv) -> None:
    """Execute the original demo's primitive sequence once."""
    grasp_object(env, ALPHABET_SOUP_NAME, grasp_kwargs=ALPHABET_SOUP_GRASP_KWARGS)
    close_gripper(env)
    move_relative_pose(env, position=(0.0, 0.0, 0.2))
    put_into_region(
        env,
        grasped_object_name=ALPHABET_SOUP_NAME,
        target_object_name=BASKET_NAME,
        region=BASKET_CONTAIN_REGION,
        placement_kwargs=BASKET_PLACEMENT_KWARGS,
    )
    open_gripper(env)
    move_relative_pose(env, position=(0.0, 0.0, 0.08), planner="cartesian_push")


def main() -> None:
    """Load one scene, record one primitive run, and save RGB/mask videos."""
    args = parse_args()
    scene_yaml_path = resolve_scene_yaml_path(args.scene_yaml)
    camera_config = scene_camera_config(scene_yaml_path, args)
    output_dir = args.output_dir.expanduser()
    rgb_path = output_dir / "rgb.mp4"
    mask_path = output_dir / "mask.mp4"

    env = SegmentVideoEnv(
        BaseEnvConfig(
            device=Device.CPU,
            genesis_precision="32",
            show_viewer=args.vis,
            enable_unity_sync=False,
            genesis_vis_options_kwargs={"segmentation_level": "entity"},
        )
    )
    try:
        env.load_scene_from_yaml(
            scene_yaml_path,
            auto_build=False,
            create_recording_camera=False,
        )
        camera_handle = env.sim.add_scene_camera(camera_config)
        env.build_scene()
        env.configure_segment_camera(camera_handle)
        env.resolve_foreground_entities(list(args.foreground_entities))

        open_gripper(env)
        env.step(PRE_TASK_SETTLE_MS)
        env.start_segment_recording(
            rgb_path=rgb_path, mask_path=mask_path, fps=args.fps
        )
        try:
            put_alphabet_soup_in_basket(env)
            env.step(POST_TASK_HOLD_MS)
        finally:
            env.stop_segment_recording()

        print(f"Saved {env.captured_frames} synchronized frames.")
        print(f"RGB video:  {rgb_path}")
        print(f"Mask video: {mask_path}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
