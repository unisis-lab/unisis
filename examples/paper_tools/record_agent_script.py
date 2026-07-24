"""Run an Agent-generated primitive script and record it as an MP4 video.

Example:
    uv run python examples/paper_tools/record_agent_script.py \
        output/agent_scripts/scene.yaml_20260710_155119.py \
        --output output/Paper/record_video/agent_task.mp4
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
from pathlib import Path
from types import ModuleType
from typing import Any

import cv2
import numpy as np
import yaml

import unisis.synthesis.utils as synthesis_utils
from unisis.engine.config import Device
from unisis.synthesis.utils import BaseEnvConfig, UnisisBaseEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run an Agent-generated script and record its native Genesis camera."
    )
    parser.add_argument("script", type=Path, help="Agent-generated Python script.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/Paper/record_video/agent_script.mp4"),
        help="Output MP4 path.",
    )
    parser.add_argument("--fps", type=float, default=60.0, help="Video frame rate.")
    parser.add_argument(
        "--resolution",
        type=int,
        nargs=2,
        default=(1280, 720),
        metavar=("WIDTH", "HEIGHT"),
        help="Recording resolution.",
    )
    parser.add_argument("--camera-pos", type=float, nargs=3, metavar=("X", "Y", "Z"))
    parser.add_argument("--camera-lookat", type=float, nargs=3, metavar=("X", "Y", "Z"))
    parser.add_argument("--camera-fov", type=float, help="Camera FOV in degrees.")
    parser.add_argument(
        "--shadows", action="store_true", help="Enable shadows (disabled by default)."
    )
    parser.add_argument(
        "--RayTracer",
        dest="ray_tracer",
        action="store_true",
        help=(
            "Use Genesis RayTracer for the recorded camera. The interactive "
            "viewer remains rasterized. Disabled by default."
        ),
    )
    parser.add_argument(
        "--add-ground",
        action="store_true",
        help="Add a default ground plane when the scene YAML has no plane entity.",
    )
    parser.add_argument(
        "--ground-texture",
        type=Path,
        default=None,
        help=(
            "Optional image texture for the automatically added ground plane. "
            "The default ground is unchanged when omitted."
        ),
    )
    parser.add_argument("--seed", type=int, default=None, help="Genesis random seed.")
    parser.add_argument("-v", "--vis", action="store_true", help="Show the viewer.")
    args = parser.parse_args()
    if args.fps <= 0:
        parser.error("--fps must be positive")
    if any(value <= 0 for value in args.resolution):
        parser.error("--resolution values must be positive")
    if not args.script.expanduser().is_file():
        parser.error(f"script not found: {args.script}")
    if (
        args.ground_texture is not None
        and not args.ground_texture.expanduser().is_file()
    ):
        parser.error(f"ground texture not found: {args.ground_texture}")
    return args


def _as_uint8_rgb(frame: Any) -> np.ndarray:
    if hasattr(frame, "detach"):
        frame = frame.detach()
    if hasattr(frame, "cpu"):
        frame = frame.cpu()
    if hasattr(frame, "numpy"):
        frame = frame.numpy()
    array = np.asarray(frame)
    if array.ndim != 3 or array.shape[2] != 3:
        raise RuntimeError(f"Expected an HxWx3 RGB frame, got {array.shape}.")
    if array.dtype != np.uint8:
        array = np.clip(array * 255 if array.max() <= 1 else array, 0, 255)
        array = array.astype(np.uint8)
    return array


class AgentVideoEnv(UnisisBaseEnv):
    """Environment injected into a generated script to capture every physics step."""

    recording_args: argparse.Namespace

    def __init__(self, config: BaseEnvConfig) -> None:
        args = self.recording_args
        if args.ray_tracer:
            config.device = Device.GPU
        config.auto_add_ground = bool(args.add_ground)
        config.recording_camera_res = tuple(args.resolution)
        config.recording_fps = float(args.fps)
        if args.camera_pos is not None:
            config.recording_camera_pos = tuple(args.camera_pos)
        if args.camera_lookat is not None:
            config.recording_camera_lookat = tuple(args.camera_lookat)
        if args.camera_fov is not None:
            config.recording_camera_fov = float(args.camera_fov)
        super().__init__(config)
        self._video_camera: Any | None = None
        self._video_writer: cv2.VideoWriter | None = None
        self._record_elapsed = 0.0
        self._next_frame_time = 0.0
        self._captured_frames = 0
        self._video_frame_size: tuple[int, int] | None = None

    def _get_recording_camera_config(self) -> dict[str, Any]:
        config = super()._get_recording_camera_config()
        config["shadow"] = bool(self.recording_args.shadows)
        return config

    def _merge_genesis_scene_option_kwargs(
        self,
        create_kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        merged = super()._merge_genesis_scene_option_kwargs(create_kwargs)
        if not self.recording_args.ray_tracer:
            return merged

        import genesis as gs

        merged["renderer"] = gs.renderers.RayTracer(
            env_surface=gs.surfaces.Emission(
                emissive_texture=gs.textures.ImageTexture(
                    image_path="textures/indoor_bright.png",
                ),
            ),
            env_radius=15.0,
            env_euler=(0.0, 0.0, 180.0),
            lights=[
                {
                    "pos": (0.0, 0.0, 10.0),
                    "radius": 3.0,
                    "color": (15.0, 15.0, 15.0),
                },
            ],
        )
        return merged

    def add_ground(self) -> Any:
        ground_config = {
            "type": "plane",
            "position": [0.0, 0.0, 0.0],
            "tile_size": [2.0, 2.0],
        }

        ground_texture = self.recording_args.ground_texture
        if ground_texture is not None:
            ground_config["surface_texture"] = str(ground_texture)

        return self.sim.add_entity(ground_config)

    def load_scene_from_yaml(self, yaml_path: str | Path, **kwargs: Any) -> Any:
        self._apply_yaml_camera_defaults(Path(yaml_path))
        kwargs["create_recording_camera"] = True
        result = super().load_scene_from_yaml(yaml_path, **kwargs)
        if not kwargs.get("auto_build", True):
            raise RuntimeError(
                "The generated script requested auto_build=False; this recorder expects "
                "load_scene_from_yaml() to build the scene."
            )
        self._start_video_recording()
        return result

    def _apply_yaml_camera_defaults(self, yaml_path: Path) -> None:
        with yaml_path.expanduser().resolve().open(encoding="utf-8") as stream:
            document = yaml.safe_load(stream) or {}
        scene = document.get("scene", document)
        camera = scene.get("camera") or {}
        args = self.recording_args
        if args.camera_pos is None and camera.get("camera_pos") is not None:
            self.config.recording_camera_pos = tuple(camera["camera_pos"][:3])
        if args.camera_lookat is None and camera.get("camera_lookat") is not None:
            self.config.recording_camera_lookat = tuple(camera["camera_lookat"][:3])
        if args.camera_fov is None and camera.get("camera_fov") is not None:
            self.config.recording_camera_fov = float(camera["camera_fov"])

    def _start_video_recording(self) -> None:
        handle = self._recording_camera_handle
        stored = self.sim._sensor_handles.get(handle) if handle is not None else None
        if not stored:
            raise RuntimeError("The native Genesis recording camera is unavailable.")
        self._video_camera = stored[0]
        backend = self.sim.get_backend()
        apply_shadows = getattr(backend, "_apply_rasterizer_shadow_config", None)
        if callable(apply_shadows):
            apply_shadows(self._video_camera, stored[1])
        self.recording_args.output.expanduser().parent.mkdir(
            parents=True, exist_ok=True
        )
        self._capture_frame()
        self._next_frame_time = 1.0 / self.recording_args.fps

    def _capture_frame(self) -> None:
        if self._video_camera is None:
            raise RuntimeError("Recording camera is not configured.")
        rendered = self._video_camera.render(rgb=True)
        rgb = rendered[0] if isinstance(rendered, tuple) else rendered
        if rgb is None:
            raise RuntimeError("Genesis camera returned no RGB frame.")
        rgb_array = _as_uint8_rgb(rgb)
        height, width = rgb_array.shape[:2]
        if self._video_writer is None:
            self._video_frame_size = (width, height)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._video_writer = cv2.VideoWriter(
                str(self.recording_args.output.expanduser()),
                fourcc,
                self.recording_args.fps,
                (width, height),
            )
            if not self._video_writer.isOpened():
                self._video_writer.release()
                self._video_writer = None
                raise RuntimeError(
                    f"Could not open video: {self.recording_args.output}"
                )
        elif self._video_frame_size != (width, height):
            raise RuntimeError(
                f"Camera size changed from {self._video_frame_size} to {(width, height)}."
            )
        self._video_writer.write(cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR))
        self._captured_frames += 1

    def step(self, duration_ms: float | int | None = None) -> None:
        steps = 1 if duration_ms is None else self.milliseconds_to_steps(duration_ms)
        for _ in range(steps):
            super().step()
            if self._video_camera is None:
                continue
            self._record_elapsed += self.get_sim_dt_seconds()
            while self._record_elapsed + 1e-9 >= self._next_frame_time:
                self._capture_frame()
                self._next_frame_time += 1.0 / self.recording_args.fps

    def close(self) -> None:
        if self._video_writer is not None:
            self._video_writer.release()
            self._video_writer = None
            print(f"Saved {self._captured_frames} frames: {self.recording_args.output}")
        super().close()


def _load_generated_script(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("unisis_recorded_agent_script", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load generated script: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    args = parse_args()
    script_path = args.script.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    if args.ground_texture is not None:
        args.ground_texture = args.ground_texture.expanduser().resolve()
    AgentVideoEnv.recording_args = args

    original_env_class = synthesis_utils.UnisisBaseEnv
    synthesis_utils.UnisisBaseEnv = AgentVideoEnv
    try:
        module = _load_generated_script(script_path)
        script_main = getattr(module, "main", None)
        if not callable(script_main):
            raise RuntimeError(
                f"Generated script has no callable main(): {script_path}"
            )
        parameters = inspect.signature(script_main).parameters
        main_kwargs: dict[str, Any] = {}
        if "show_viewer" in parameters:
            main_kwargs["show_viewer"] = args.vis
        if "seed" in parameters:
            main_kwargs["seed"] = args.seed
        script_main(**main_kwargs)
    finally:
        synthesis_utils.UnisisBaseEnv = original_env_class


if __name__ == "__main__":
    main()
