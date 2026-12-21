"""Shared helpers for LIBERO policy evaluation in Unisis synthesis scenes."""

from __future__ import annotations

import json
import os

os.environ.setdefault("UNISIS_DISABLE_UNITY", "1")

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from examples.synthesis.libero.libero_common import load_libero_scene_spec
from examples.synthesis.libero.record_libero_dataset import (
    DEFAULT_CAMERA_KEYS,
    dataset_camera_configs,
    libero_agentview_camera_for_fixtures,
)
from unisis.engine.config import CameraConfig, Device
from unisis.policies.output import policy_action
from unisis.synthesis import BaseEnvConfig, ReplayEnv
from unisis.synthesis.libero_goal_checker import check_libero_success

BACKEND = "genesis"
DEFAULT_CAMERA_RES = (256, 256)
DEFAULT_REPLAY_HZ = 20.0
DEFAULT_NUM_STEPS_WAIT = 10
DEFAULT_RENAME_MAP = {
    "observation.images.image": "observation.images.camera1",
    "observation.images.image2": "observation.images.camera2",
}

TASK_SUITE_MAX_STEPS: dict[str, int] = {
    "libero_spatial": 280,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}


@dataclass(frozen=True)
class TaskSpec:
    suite: str
    task_script: Path
    scene_yaml: Path
    task_text: str
    pre_task_settle_steps: int


@dataclass
class EpisodeResult:
    episode_index: int
    success: bool
    steps: int
    error: str | None = None
    video_path: str | None = None


@dataclass
class TaskEvalResult:
    suite: str
    task_name: str
    task_script: Path
    scene_yaml: Path
    task_text: str
    episodes: list[EpisodeResult] = field(default_factory=list)

    @property
    def pc_success(self) -> float:
        if not self.episodes:
            return 0.0
        return sum(episode.success for episode in self.episodes) / len(self.episodes)


class PolicyEvalEnv(ReplayEnv):
    """ReplayEnv with front/wrist cameras for LeRobot policy observations."""

    def __init__(
        self,
        config: BaseEnvConfig | None = None,
        *,
        scene_yaml_path: str | Path | None = None,
        camera_res: tuple[int, int] = DEFAULT_CAMERA_RES,
        libero_y_flip: bool = False,
    ) -> None:
        super().__init__(
            config,
            scene_yaml_path=scene_yaml_path,
            libero_y_flip=libero_y_flip,
        )
        self.camera_res = camera_res
        self._policy_camera_handles: dict[str, str] = {}
        self.overview_camera_handle: str | None = None

    def attach_policy_cameras(self) -> None:
        """Attach front/wrist cameras using the same merge path as dataset recording."""
        if self._scene_built:
            raise RuntimeError("Policy cameras must be attached before build_scene().")
        if not self._scene_created:
            raise RuntimeError("Scene has not been created yet.")
        if not self.config.dataset_camera_configs:
            raise RuntimeError(
                "PolicyEvalEnv.config.dataset_camera_configs must be set before "
                "attach_policy_cameras()."
            )

        scene_camera_configs, entity_handles = (
            self._resolve_dataset_camera_recording_inputs(
                self.config.dataset_camera_configs
            )
        )
        self._policy_camera_handles = dict(entity_handles)
        for config in scene_camera_configs:
            key = str(config["key"])
            cam_cfg = {
                key_name: value
                for key_name, value in config.items()
                if key_name not in {"key", "kind"}
            }
            cam_cfg.setdefault("type", "camera")
            self._policy_camera_handles[key] = self.sim.add_scene_camera(cam_cfg)

        if "front" not in self._policy_camera_handles:
            raise RuntimeError("Front policy camera was not registered.")
        if "wrist" not in self._policy_camera_handles:
            raise RuntimeError("Wrist policy camera was not registered.")

    def _camera_config_from_yaml(self, raw: dict[str, Any]) -> CameraConfig:
        """Force viewer/camera res to policy size (work around Genesis vis bug)."""
        cfg = super()._camera_config_from_yaml(raw)
        if cfg.res is not None:
            return cfg
        return CameraConfig(
            camera_pos=cfg.camera_pos,
            camera_lookat=cfg.camera_lookat,
            camera_fov=cfg.camera_fov,
            max_FPS=cfg.max_FPS,
            res=self.camera_res,
            show_fps=cfg.show_fps,
        )

    def build_for_policy_eval(self, *, replay_hz: float = DEFAULT_REPLAY_HZ) -> None:
        if not self._scene_created:
            raise RuntimeError("Scene has not been created yet.")
        if self._scene_built:
            return
        self.build_scene()
        self.configure_action_frequency(replay_hz=replay_hz)

    def reset_episode(
        self,
        *,
        settle_steps: int,
        num_steps_wait: int = DEFAULT_NUM_STEPS_WAIT,
    ) -> None:
        self.sim.reset_scene()
        self.sync_action_state()
        if settle_steps > 0:
            self.step(settle_steps)
        # Official LIBERO gripper semantics: positive closes and non-positive
        # opens. Keep the arm still while holding the gripper open.
        wait_action = np.array(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0],
            dtype=np.float64,
        )
        for _ in range(num_steps_wait):
            self.step_action(wait_action)

    def get_raw_observation(self) -> dict[str, Any]:
        front_rgb = self._read_camera_rgb("front")
        wrist_rgb = self._read_camera_rgb("wrist")
        return {
            "pixels": {
                "image": front_rgb,
                "image2": wrist_rgb,
            },
            "robot_state": self._build_libero_robot_state(),
        }

    def _read_camera_rgb(self, camera_key: str) -> np.ndarray:
        handle_id = self._policy_camera_handles[camera_key]
        sensor_output = self.sim.get_sensor_output(handle_id)
        rgb = sensor_output.get("rgb")
        if rgb is None:
            raise RuntimeError(f"Camera {camera_key!r} did not return RGB output.")
        return _rgb_to_uint8_hwc(rgb)

    def _build_libero_robot_state(self) -> dict[str, np.ndarray]:
        adapter = self.require_robot_adapter()
        ee_pos, ee_quat_wxyz = adapter.get_ee_pose()
        gripper_qpos = self._get_dataset_gripper_qpos(dim=2)

        ee_pos_np = np.asarray(ee_pos, dtype=np.float64).reshape(1, 3)
        quat = np.asarray(ee_quat_wxyz, dtype=np.float64).reshape(4)
        ee_quat_xyzw = np.array(
            [quat[1], quat[2], quat[3], quat[0]],
            dtype=np.float64,
        ).reshape(1, 4)

        return {
            "eef": {
                "pos": np.ascontiguousarray(ee_pos_np),
                "quat": np.ascontiguousarray(ee_quat_xyzw),
            },
            "gripper": {
                "qpos": np.ascontiguousarray(
                    np.asarray(gripper_qpos, dtype=np.float64).reshape(1, 2)
                ),
            },
        }


@dataclass(frozen=True)
class InferResult:
    action: np.ndarray
    re_inferred: bool


@dataclass
class PolicyBundle:
    policy: Any
    preprocess: Any
    postprocess: Any
    env_preprocessor: Any
    device: torch.device

    @classmethod
    def load(
        cls,
        *,
        policy_path: str | Path,
        device: str,
        rename_map: dict[str, str],
        empty_cameras: int | None = None,
        chunk_size: int | None = None,
        n_action_steps: int | None = None,
        local_files_only: bool = False,
    ) -> "PolicyBundle":
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors
        from lerobot.processor.env_processor import LiberoProcessorStep
        from lerobot.processor.pipeline import PolicyProcessorPipeline

        from unisis.workflows.policies.lerobot import _validate_processors

        directory = Path(policy_path).expanduser()
        if not directory.is_dir():
            from huggingface_hub import snapshot_download

            directory = Path(
                snapshot_download(
                    str(policy_path),
                    allow_patterns=["config.json", "model.safetensors", "policy_*"],
                    local_files_only=local_files_only,
                )
            )
        _validate_processors(directory)
        if not (directory / "model.safetensors").is_file():
            raise ValueError("Missing model.safetensors in checkpoint")

        cli_overrides = [f"--device={device}"]
        if empty_cameras is not None:
            cli_overrides.append(f"--empty_cameras={empty_cameras}")
        if chunk_size is not None:
            cli_overrides.append(f"--chunk_size={chunk_size}")
        if n_action_steps is not None:
            cli_overrides.append(f"--n_action_steps={n_action_steps}")

        policy_cfg = PreTrainedConfig.from_pretrained(
            str(directory),
            local_files_only=local_files_only,
            cli_overrides=cli_overrides,
        )
        if policy_cfg.type != "smolvla":
            raise ValueError(
                "Synthesis evaluation requires a SmolVLA checkpoint; "
                "use workflow adapters for other policies"
            )
        # The full policy checkpoint supplies the backbone weights.
        policy_cfg.load_vlm_weights = False
        policy_cls = get_policy_class(policy_cfg.type)
        dev = torch.device(device)
        policy = policy_cls.from_pretrained(
            str(directory),
            config=policy_cfg,
            local_files_only=True,
            strict=True,
        ).to(dev)
        policy.eval()

        preprocess, postprocess = make_pre_post_processors(
            policy_cfg,
            str(directory),
            preprocessor_overrides={
                "device_processor": {"device": str(dev)},
                "rename_observations_processor": {"rename_map": rename_map},
            },
        )
        env_preprocessor = PolicyProcessorPipeline(steps=[LiberoProcessorStep()])
        return cls(
            policy=policy,
            preprocess=preprocess,
            postprocess=postprocess,
            env_preprocessor=env_preprocessor,
            device=dev,
        )

    def prepare_batch(
        self, raw_observation: dict[str, Any], task_text: str
    ) -> dict[str, Any]:
        from lerobot.envs.utils import preprocess_observation

        observation = preprocess_observation(raw_observation)
        observation = self.env_preprocessor.process_observation(observation)
        # LiberoProcessorStep converts robot_state to observation.state but also
        # rotates LIBERO images by 180 degrees. Unisis-recorded training data is
        # already upright, so undo only the image rotation here.
        for key in list(observation.keys()):
            if key.startswith("observation.images.") and hasattr(
                observation[key], "flip"
            ):
                observation[key] = torch.flip(observation[key], dims=[2, 3])
        observation["task"] = task_text
        batch = self.preprocess(observation)
        return self._move_tensors_to_device(batch)

    def _move_tensors_to_device(self, value: Any) -> Any:
        """Recursively align policy inputs with the policy device."""
        if isinstance(value, torch.Tensor):
            return value.to(self.device)
        if isinstance(value, dict):
            return {
                key: self._move_tensors_to_device(item) for key, item in value.items()
            }
        if isinstance(value, list):
            return [self._move_tensors_to_device(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self._move_tensors_to_device(item) for item in value)
        return value

    @staticmethod
    def _policy_action_queue_size(policy: Any) -> int | None:
        queues = getattr(policy, "_queues", None)
        if not isinstance(queues, dict):
            return None
        from lerobot.utils.constants import ACTION

        action_queue = queues.get(ACTION)
        if action_queue is None:
            return None
        return len(action_queue)

    @torch.inference_mode()
    def infer(self, batch: dict[str, Any]) -> InferResult:
        queue_size = self._policy_action_queue_size(self.policy)
        re_inferred = queue_size == 0 if queue_size is not None else False

        action = policy_action(self.policy.select_action(batch))
        action = self.postprocess(action)
        if hasattr(action, "detach"):
            action = action.detach().cpu().numpy()
        action_np = np.asarray(action, dtype=np.float64)
        if action_np.shape not in {(7,), (1, 7)} or not np.isfinite(action_np).all():
            raise ValueError(
                "Policy action must be a finite 7-vector or a single (1, 7) batch"
            )
        return InferResult(action=action_np.reshape(7), re_inferred=re_inferred)


def resolve_repo_path(path: str | Path, *, repo_root: Path) -> Path:
    resolved = Path(path).expanduser()
    if not resolved.is_absolute():
        resolved = repo_root / resolved
    return resolved.resolve()


def build_policy_eval_env(
    *,
    scene_yaml: Path,
    show_viewer: bool,
    camera_res: tuple[int, int],
    libero_y_flip: bool,
    replay_hz: float,
    seed: int | None = None,
    capture_overview: bool = False,
    enable_unity_sync: bool = False,
    env_class: type[PolicyEvalEnv] = PolicyEvalEnv,
    backend: str = BACKEND,
    scene_kwargs: dict[str, Any] | None = None,
    camera_options: dict[str, Any] | None = None,
) -> PolicyEvalEnv:
    scene_spec = load_libero_scene_spec(scene_yaml)
    libero_camera = libero_agentview_camera_for_fixtures(scene_spec.fixture_ids)
    policy_camera_configs = dataset_camera_configs(
        scene_camera=scene_spec.camera,
        fixture_ids=scene_spec.fixture_ids,
        camera_keys=DEFAULT_CAMERA_KEYS,
        camera_res=camera_res,
    )
    if camera_options:
        for camera_config in policy_camera_configs:
            camera_config.update(camera_options)
    env = env_class(
        BaseEnvConfig(
            backend=backend,
            scene_kwargs=dict(scene_kwargs or {}),
            device=Device.CPU,
            genesis_precision="32",
            genesis_init_kwargs={"seed": seed} if seed is not None else {},
            genesis_vis_options_kwargs={"shadow": False},
            show_viewer=show_viewer,
            enable_unity_sync=enable_unity_sync,
            auto_add_ground=False,
            recording_camera_pos=libero_camera["pos"],
            recording_camera_lookat=libero_camera["lookat"],
            recording_camera_fov=libero_camera["fov"],
            recording_camera_res=camera_res,
            dataset_camera_configs=policy_camera_configs,
        ),
        scene_yaml_path=scene_yaml,
        camera_res=camera_res,
        libero_y_flip=libero_y_flip,
    )
    try:
        env.load_scene_from_yaml(
            scene_yaml,
            auto_build=False,
            load_sensors=False,
            create_recording_camera=False,
        )
        env.attach_policy_cameras()
        if capture_overview:
            from examples._capture import add_camera

            env.overview_camera_handle = add_camera(env.sim, (1.4, -1.4, 1.15), (-0.15, 0, 0.3))
        env.build_for_policy_eval(replay_hz=replay_hz)
    except BaseException as exc:
        try:
            env.close()
        except Exception as cleanup_error:
            exc.add_note(f"Environment cleanup also failed: {cleanup_error}")
        raise
    return env


@dataclass(frozen=True)
class ActionDebugConfig:
    enabled: bool = False
    interval: int = 1
    limit: int = 500


@dataclass(frozen=True)
class CameraPreviewConfig:
    enabled: bool = False
    interval: int = 1
    scale: int = 2
    window_name: str = "eval cameras (front | wrist)"
    record_video: bool = False
    video_dir: Path | None = None
    video_fps: float = DEFAULT_REPLAY_HZ


class CameraPreview:
    """Side-by-side OpenCV preview/recording for front and wrist policy cameras."""

    def __init__(self, config: CameraPreviewConfig) -> None:
        self.config = config
        self._cv2: Any | None = None
        self._window_open = False
        self._disabled_reason: str | None = None
        self._video_writer: Any | None = None
        self._video_path: Path | None = None
        self._recorded_video_path: Path | None = None
        self._recorded_frames = 0

    def start_episode(
        self,
        *,
        suite: str,
        task_name: str,
        episode_index: int,
    ) -> None:
        self.finish_episode()
        self._recorded_video_path = None
        self._recorded_frames = 0
        if not self.config.record_video:
            self._video_path = None
            return
        if self.config.video_dir is None:
            raise ValueError("Camera video recording requires video_dir.")

        task_dir = (
            self.config.video_dir
            / self._safe_path_part(suite)
            / self._safe_path_part(task_name)
        )
        task_dir.mkdir(parents=True, exist_ok=True)
        self._video_path = task_dir / f"episode_{episode_index:03d}.mp4"
        self._recorded_video_path = self._video_path
        print(f"[eval][cameras] recording video to {self._video_path}", flush=True)

    def show(
        self,
        *,
        front_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        episode_index: int,
        step_index: int,
        action: np.ndarray | None = None,
        success: bool | None = None,
    ) -> None:
        if (
            not self.config.enabled and not self.config.record_video
        ) or self._disabled_reason is not None:
            return
        if step_index % self.config.interval != 0:
            return

        try:
            cv2 = self._require_cv2()
            panel = self._build_panel(
                cv2=cv2,
                front_rgb=front_rgb,
                wrist_rgb=wrist_rgb,
                episode_index=episode_index,
                step_index=step_index,
                action=action,
                success=success,
            )
            bgr_panel = cv2.cvtColor(panel, cv2.COLOR_RGB2BGR)
            self._record_frame(cv2=cv2, bgr_panel=bgr_panel)
            if self.config.enabled:
                self._ensure_window(cv2=cv2, panel_shape=panel.shape)
                cv2.imshow(self.config.window_name, bgr_panel)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    print(
                        "[eval][cameras] 'q' pressed in preview window; "
                        "continuing current episode",
                        flush=True,
                    )
        except Exception as exc:
            self._disabled_reason = str(exc)
            print(
                f"[eval][cameras] preview/recording disabled: {self._disabled_reason}",
                flush=True,
            )

    def finish_episode(self) -> str | None:
        if self._video_writer is not None:
            self._video_writer.release()
            self._video_writer = None
        video_path = self._recorded_video_path if self._recorded_frames > 0 else None
        if video_path is not None:
            print(
                f"[eval][cameras] wrote {self._recorded_frames} frames to {video_path}",
                flush=True,
            )
        self._video_path = None
        self._recorded_video_path = None
        self._recorded_frames = 0
        return None if video_path is None else str(video_path)

    def close(self) -> None:
        self.finish_episode()
        if not self._window_open or self._cv2 is None:
            return
        try:
            self._cv2.destroyWindow(self.config.window_name)
        except Exception:
            pass
        self._window_open = False

    def _require_cv2(self) -> Any:
        if self._cv2 is None:
            import cv2

            self._cv2 = cv2
        return self._cv2

    def _ensure_window(self, *, cv2: Any, panel_shape: tuple[int, ...]) -> None:
        if self._window_open:
            return
        cv2.namedWindow(self.config.window_name, cv2.WINDOW_NORMAL)
        if len(panel_shape) >= 2:
            height, width = int(panel_shape[0]), int(panel_shape[1])
            cv2.resizeWindow(self.config.window_name, width, height)
        self._window_open = True

    def _build_panel(
        self,
        *,
        cv2: Any,
        front_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        episode_index: int,
        step_index: int,
        action: np.ndarray | None,
        success: bool | None,
    ) -> np.ndarray:
        panel = np.concatenate(
            [np.ascontiguousarray(front_rgb), np.ascontiguousarray(wrist_rgb)],
            axis=1,
        )
        scale = max(1, int(self.config.scale))
        if scale != 1:
            height, width = panel.shape[:2]
            panel = cv2.resize(
                panel,
                (width * scale, height * scale),
                interpolation=cv2.INTER_NEAREST,
            )

        status = ""
        if success is not None:
            status = f" success={success}"
        action_hint = ""
        if action is not None:
            action_hint = f" |action|={float(np.linalg.norm(action[:6])):.4f}"
        label = (
            f"ep={episode_index} step={step_index}{status}{action_hint}  front | wrist"
        )
        if self.config.enabled:
            label += "  (press q in window to request stop)"
        cv2.putText(
            panel,
            label,
            (8, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 0),
            1,
            cv2.LINE_AA,
        )
        return panel

    def _record_frame(self, *, cv2: Any, bgr_panel: np.ndarray) -> None:
        if not self.config.record_video or self._video_path is None:
            return
        if self._video_writer is None:
            height, width = bgr_panel.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._video_writer = cv2.VideoWriter(
                str(self._video_path),
                fourcc,
                float(self.config.video_fps),
                (int(width), int(height)),
            )
            if not self._video_writer.isOpened():
                raise RuntimeError(f"Failed to open video writer: {self._video_path}")
        self._video_writer.write(bgr_panel)
        self._recorded_frames += 1

    @staticmethod
    def _safe_path_part(value: str) -> str:
        return "".join(
            char if char.isalnum() or char in "._-" else "_" for char in value
        )


def _format_action_line(action: np.ndarray) -> str:
    action = np.asarray(action, dtype=np.float64).reshape(-1)
    pos = action[:3]
    rot = action[3:6] if action.size >= 6 else np.zeros(3)
    grip = float(action[6]) if action.size >= 7 else float("nan")
    return (
        f"pos={np.array2string(pos, precision=5, suppress_small=True)} "
        f"rot={np.array2string(rot, precision=5, suppress_small=True)} "
        f"grip={grip:.5f} "
        f"|pos|={float(np.linalg.norm(pos)):.6f} "
        f"|rot|={float(np.linalg.norm(rot)):.6f}"
    )


def _log_action(
    *,
    action: np.ndarray,
    step_index: int,
    episode_index: int,
    debug: ActionDebugConfig,
) -> None:
    if not debug.enabled:
        return
    if step_index >= debug.limit:
        return
    if step_index % debug.interval != 0 and step_index != 0:
        return
    line = (
        f"[eval][action] episode={episode_index} step={step_index} "
        f"{_format_action_line(action)}"
    )
    print(line, flush=True)


def _log_observation(
    *,
    raw_observation: dict[str, Any],
    step_index: int,
    episode_index: int,
) -> None:
    pixels = raw_observation.get("pixels", {})
    front = pixels.get("image")
    wrist = pixels.get("image2")
    front_shape = tuple(np.asarray(front).shape) if front is not None else None
    wrist_shape = tuple(np.asarray(wrist).shape) if wrist is not None else None

    robot_state = raw_observation.get("robot_state", {})
    ee_pos = np.asarray(robot_state.get("eef", {}).get("pos", []), dtype=np.float64)
    gripper_qpos = np.asarray(
        robot_state.get("gripper", {}).get("qpos", []), dtype=np.float64
    )
    print(
        f"[eval][obs] episode={episode_index} step={step_index} "
        f"front={front_shape} wrist={wrist_shape} "
        f"ee_pos={np.array2string(ee_pos.reshape(-1), precision=4, suppress_small=True)} "
        f"gripper={np.array2string(gripper_qpos.reshape(-1), precision=4, suppress_small=True)}",
        flush=True,
    )


def _log_rollout_progress(
    *,
    step_index: int,
    episode_index: int,
    max_steps: int,
    interval: int = 50,
) -> None:
    if interval <= 0:
        return
    if step_index % interval != 0 or step_index == 0:
        return
    print(
        f"[eval][progress] episode={episode_index} step={step_index}/{max_steps}",
        flush=True,
    )


def run_episode(
    env: PolicyEvalEnv,
    policy_bundle: PolicyBundle,
    *,
    task_text: str,
    scene_yaml: Path,
    max_steps: int,
    settle_steps: int,
    num_steps_wait: int,
    early_stop_on_success: bool = True,
    episode_index: int = 0,
    action_debug: ActionDebugConfig | None = None,
    camera_preview: CameraPreview | None = None,
    progress_log_interval: int = 50,
) -> EpisodeResult:
    policy_bundle.policy.reset()
    print(
        f"[eval] episode={episode_index} reset done; "
        f"rollout max_steps={max_steps} settle_steps={settle_steps} "
        f"num_steps_wait={num_steps_wait}",
        flush=True,
    )
    env.reset_episode(settle_steps=settle_steps, num_steps_wait=num_steps_wait)
    debug = action_debug or ActionDebugConfig()
    preview = camera_preview or CameraPreview(CameraPreviewConfig())
    if debug.enabled:
        print(
            f"[eval] episode={episode_index} action debug on "
            f"(interval={debug.interval}, limit={debug.limit})",
            flush=True,
        )
    if preview.config.enabled:
        print(
            f"[eval] episode={episode_index} camera preview on "
            f"(interval={preview.config.interval}, scale={preview.config.scale})",
            flush=True,
        )

    success = False
    steps = 0
    error: str | None = None
    try:
        for step_index in range(max_steps):
            raw_observation = env.get_raw_observation()
            if step_index == 0 and (debug.enabled or preview.config.enabled):
                _log_observation(
                    raw_observation=raw_observation,
                    step_index=step_index,
                    episode_index=episode_index,
                )

            batch = policy_bundle.prepare_batch(raw_observation, task_text)
            infer_result = policy_bundle.infer(batch)
            action = infer_result.action
            if infer_result.re_inferred:
                print(
                    f"[eval][chunk] episode={episode_index} step={step_index} "
                    "re-infer (action queue was empty, new chunk)",
                    flush=True,
                )

            _log_action(
                action=action,
                step_index=step_index,
                episode_index=episode_index,
                debug=debug,
            )
            preview.show(
                front_rgb=raw_observation["pixels"]["image"],
                wrist_rgb=raw_observation["pixels"]["image2"],
                episode_index=episode_index,
                step_index=step_index,
                action=action,
            )
            env.step_action(action, sync_reference=infer_result.re_inferred)
            steps = step_index + 1
            _log_rollout_progress(
                step_index=steps,
                episode_index=episode_index,
                max_steps=max_steps,
                interval=progress_log_interval,
            )
            if early_stop_on_success and check_libero_success(
                env, scene_yaml=scene_yaml
            ):
                success = True
                preview.show(
                    front_rgb=raw_observation["pixels"]["image"],
                    wrist_rgb=raw_observation["pixels"]["image2"],
                    episode_index=episode_index,
                    step_index=step_index,
                    action=action,
                    success=True,
                )
                break
        else:
            success = check_libero_success(env, scene_yaml=scene_yaml)
    except Exception as exc:
        error = str(exc)
        print(
            f"[eval] episode={episode_index} failed at step={steps}: {error}",
            flush=True,
        )
        return EpisodeResult(
            episode_index=episode_index,
            success=False,
            steps=steps,
            error=error,
        )

    print(
        f"[eval] episode={episode_index} finished steps={steps} success={success}",
        flush=True,
    )
    return EpisodeResult(
        episode_index=episode_index,
        success=success,
        steps=steps,
        error=None,
    )


def evaluate_task(
    task: TaskSpec,
    policy_bundle: PolicyBundle,
    *,
    n_episodes: int,
    max_steps: int | None,
    num_steps_wait: int,
    replay_hz: float,
    show_viewer: bool,
    camera_res: tuple[int, int],
    libero_y_flip: bool,
    early_stop_on_success: bool,
    action_debug: ActionDebugConfig | None = None,
    camera_preview_config: CameraPreviewConfig | None = None,
    progress_log_interval: int = 50,
    seed: int | None = None,
) -> TaskEvalResult:
    resolved_max_steps = max_steps or TASK_SUITE_MAX_STEPS.get(task.suite, 500)
    env = build_policy_eval_env(
        scene_yaml=task.scene_yaml,
        show_viewer=show_viewer,
        camera_res=camera_res,
        libero_y_flip=libero_y_flip,
        replay_hz=replay_hz,
        seed=seed,
    )
    preview = CameraPreview(camera_preview_config or CameraPreviewConfig())
    result = TaskEvalResult(
        suite=task.suite,
        task_name=task.task_script.stem.replace(".yaml", ""),
        task_script=task.task_script,
        scene_yaml=task.scene_yaml,
        task_text=task.task_text,
    )
    try:
        for episode_index in range(n_episodes):
            preview.start_episode(
                suite=task.suite,
                task_name=result.task_name,
                episode_index=episode_index,
            )
            try:
                episode = run_episode(
                    env,
                    policy_bundle,
                    task_text=task.task_text,
                    scene_yaml=task.scene_yaml,
                    max_steps=resolved_max_steps,
                    settle_steps=task.pre_task_settle_steps,
                    num_steps_wait=num_steps_wait,
                    early_stop_on_success=early_stop_on_success,
                    episode_index=episode_index,
                    action_debug=action_debug,
                    camera_preview=preview,
                    progress_log_interval=progress_log_interval,
                )
            finally:
                video_path = preview.finish_episode()
            episode.video_path = video_path
            episode.episode_index = episode_index
            result.episodes.append(episode)
            if episode.error is not None:
                print(
                    f"[eval] episode={episode_index} error={episode.error}",
                    flush=True,
                )
            else:
                print(
                    f"[eval] episode={episode_index} steps={episode.steps} "
                    f"success={episode.success}",
                    flush=True,
                )
    finally:
        preview.close()
        env.close()
    return result


def aggregate_eval_results(task_results: list[TaskEvalResult]) -> dict[str, Any]:
    overall_successes = sum(
        sum(episode.success for episode in task.episodes) for task in task_results
    )
    overall_episodes = sum(len(task.episodes) for task in task_results)
    per_suite: dict[str, dict[str, Any]] = {}
    per_task: dict[str, dict[str, Any]] = {}

    for task in task_results:
        suite_stats = per_suite.setdefault(
            task.suite,
            {"successes": 0, "episodes": 0},
        )
        suite_stats["successes"] += sum(episode.success for episode in task.episodes)
        suite_stats["episodes"] += len(task.episodes)

        task_key = f"{task.suite}/{task.task_name}"
        per_task[task_key] = {
            "suite": task.suite,
            "task_name": task.task_name,
            "task_script": str(task.task_script),
            "scene_yaml": str(task.scene_yaml),
            "task_text": task.task_text,
            "pc_success": task.pc_success,
            "episodes": [
                {
                    "episode_index": episode.episode_index,
                    "success": episode.success,
                    "steps": episode.steps,
                    "error": episode.error,
                    "video_path": episode.video_path,
                }
                for episode in task.episodes
            ],
        }

    suite_pc_success = {
        suite: (
            float(stats["successes"]) / float(stats["episodes"])
            if stats["episodes"]
            else 0.0
        )
        for suite, stats in per_suite.items()
    }

    return {
        "overall": {
            "pc_success": (
                float(overall_successes) / float(overall_episodes)
                if overall_episodes
                else 0.0
            ),
            "successes": overall_successes,
            "episodes": overall_episodes,
        },
        "per_suite": {
            suite: {
                "pc_success": suite_pc_success[suite],
                "successes": stats["successes"],
                "episodes": stats["episodes"],
            }
            for suite, stats in per_suite.items()
        },
        "per_task": per_task,
    }


def write_eval_info(output_dir: Path, payload: dict[str, Any]) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "eval_info.json"
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    return output_path


def parse_rename_map(raw: str) -> dict[str, str]:
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("rename map must be a JSON object")
    parsed: dict[str, str] = {}
    for key, target in value.items():
        if not isinstance(key, str) or not isinstance(target, str):
            raise ValueError("rename map keys and values must be strings")
        parsed[key] = target
    return parsed


def _rgb_to_uint8_hwc(rgb: Any) -> np.ndarray:
    if hasattr(rgb, "detach"):
        arr = rgb.detach().cpu().numpy()
    elif hasattr(rgb, "cpu"):
        arr = rgb.cpu().numpy()
    else:
        arr = np.asarray(rgb)

    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float64)
        if arr.max() <= 1.0:
            arr = arr * 255.0
        arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(arr)
