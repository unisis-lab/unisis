"""Video recording, LeRobot dataset recording, and action/quaternion helpers."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import numpy as np


def _to_numpy_action(action: Any) -> np.ndarray:
    if hasattr(action, "detach"):
        action = action.detach().cpu().numpy()
    return np.asarray(action, dtype=np.float64).reshape(-1)


def _get_gripper_opening(adapter: Any) -> float:
    opening = float(adapter.get_gripper_opening())
    if not np.isfinite(opening):
        raise ValueError("Gripper opening must be finite.")
    return opening


def _get_default_open_width(adapter: Any) -> float:
    if hasattr(adapter, "get_default_open_width"):
        return float(adapter.get_default_open_width())
    return 0.04


def _normalize_quat_wxyz(quat: Any) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64).reshape(-1)
    if q.shape != (4,):
        raise ValueError("Quaternion must have shape (4,) in WXYZ order.")
    norm = np.linalg.norm(q)
    if norm < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / norm


def _quat_to_rotmat_wxyz(quat: Any) -> np.ndarray:
    w, x, y, z = _normalize_quat_wxyz(quat)
    return np.array(
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * w),
                2.0 * (x * z + y * w),
            ],
            [
                2.0 * (x * y + z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - x * w),
            ],
            [
                2.0 * (x * z - y * w),
                2.0 * (y * z + x * w),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ],
        dtype=np.float64,
    )


def _rotmat_to_quat_wxyz(rotmat: Any) -> np.ndarray:
    rot = np.asarray(rotmat, dtype=np.float64).reshape(3, 3)
    trace = float(np.trace(rot))
    if trace > 0.0:
        scale = np.sqrt(trace + 1.0) * 2.0
        quat = np.array(
            [
                0.25 * scale,
                (rot[2, 1] - rot[1, 2]) / scale,
                (rot[0, 2] - rot[2, 0]) / scale,
                (rot[1, 0] - rot[0, 1]) / scale,
            ],
            dtype=np.float64,
        )
        return _normalize_quat_wxyz(quat)

    axis = int(np.argmax(np.diag(rot)))
    if axis == 0:
        scale = np.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2]) * 2.0
        quat = np.array(
            [
                (rot[2, 1] - rot[1, 2]) / scale,
                0.25 * scale,
                (rot[0, 1] + rot[1, 0]) / scale,
                (rot[0, 2] + rot[2, 0]) / scale,
            ],
            dtype=np.float64,
        )
    elif axis == 1:
        scale = np.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2]) * 2.0
        quat = np.array(
            [
                (rot[0, 2] - rot[2, 0]) / scale,
                (rot[0, 1] + rot[1, 0]) / scale,
                0.25 * scale,
                (rot[1, 2] + rot[2, 1]) / scale,
            ],
            dtype=np.float64,
        )
    else:
        scale = np.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1]) * 2.0
        quat = np.array(
            [
                (rot[1, 0] - rot[0, 1]) / scale,
                (rot[0, 2] + rot[2, 0]) / scale,
                (rot[1, 2] + rot[2, 1]) / scale,
                0.25 * scale,
            ],
            dtype=np.float64,
        )
    return _normalize_quat_wxyz(quat)


def _axis_angle_to_rotmat(axis_angle: Any) -> np.ndarray:
    vec = np.asarray(axis_angle, dtype=np.float64).reshape(3)
    angle = float(np.linalg.norm(vec))
    if angle < 1e-12:
        return np.eye(3, dtype=np.float64)

    axis = vec / angle
    x, y, z = axis
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)
    return (
        np.eye(3, dtype=np.float64)
        + np.sin(angle) * skew
        + (1.0 - np.cos(angle)) * (skew @ skew)
    )


class _BaseEnvRecordingMixin:
    """Video and LeRobot dataset camera setup, proprioception, and recording lifecycle."""

    def _get_recording_camera_config(self) -> dict[str, Any]:
        return {
            "pos": self.config.recording_camera_pos or self.config.camera_pos,
            "lookat": self.config.recording_camera_lookat or self.config.camera_lookat,
            "res": self.config.recording_camera_res,
            "fov": self.config.recording_camera_fov or self.config.camera_fov,
            "output": ("rgb",),
            "GUI": False,
        }

    def _try_add_recording_camera(self) -> str | None:
        self._recording_camera_config = self._get_recording_camera_config()
        try:
            return self.sim.add_scene_camera(self._recording_camera_config)
        except (NotImplementedError, RuntimeError) as exc:
            warnings.warn(
                f"Recording camera is unavailable for this environment: {exc}",
                UserWarning,
                stacklevel=2,
            )
            self._recording_camera_config = None
            return None

    def get_recording_fps(self) -> float:
        """Return the target video FPS used for recording output."""
        fps = float(self.config.recording_fps)
        if fps <= 0.0:
            raise RuntimeError("Recording FPS must be positive.")
        return fps

    def get_dataset_recording_fps(self) -> int:
        """Return the target dataset FPS used by the registered recorder."""
        fps = int(self.config.dataset_fps)
        if fps <= 0:
            raise RuntimeError("Dataset recording FPS must be positive.")
        return fps

    def get_dataset_recording_hz(self) -> float:
        """Return the recorder sampling frequency for dataset frames."""
        hz = (
            float(self.config.dataset_record_hz)
            if self.config.dataset_record_hz is not None
            else float(self.config.dataset_fps)
        )
        if hz <= 0.0:
            raise RuntimeError("Dataset recording Hz must be positive.")
        return hz

    def _get_dataset_recording_camera_config(
        self,
        *,
        camera_key: str | None = None,
        camera_config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        config = dict(self._get_recording_camera_config())
        config["key"] = camera_key or self.config.dataset_camera_key
        if camera_config:
            config.update(camera_config)
        return config

    def _get_dataset_camera_defaults(self, key: str, kind: str) -> dict[str, Any]:
        if kind == "entity":
            return {
                "type": "camera",
                "link": "auto",
                "pos": (0.05, 0.0, 0.0),
                "lookat": (0.05, 0.0, 0.2),
                "up": (1.0, 0.0, 0.0),
                "res": self.config.recording_camera_res,
                "fov": 75,
                "near": 0.01,
                "output": ("rgb",),
            }

        config = dict(self._get_recording_camera_config())
        if key == "top":
            config.update(
                {
                    "pos": (0.0, 0.0, 2.0),
                    "lookat": (0.0, 0.0, 0.3),
                    "up": (1.0, 0.0, 0.0),
                    "fov": 45,
                }
            )
        return config

    def _resolve_dataset_camera_recording_inputs(
        self,
        camera_configs: list[dict[str, Any]] | None,
        *,
        camera_key: str | None = None,
        camera_config: dict[str, Any] | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, str]]:
        if camera_configs is not None and len(camera_configs) == 0:
            return [], {}
        raw_configs = (
            camera_configs
            if camera_configs is not None
            else self.config.dataset_camera_configs
        )
        if not raw_configs:
            config = self._get_dataset_recording_camera_config(
                camera_key=camera_key,
                camera_config=camera_config,
            )
            return [config], {}

        scene_camera_configs: list[dict[str, Any]] = []
        camera_handles: dict[str, str] = {}
        seen_keys: set[str] = set()

        for index, raw_config in enumerate(raw_configs):
            if "key" not in raw_config:
                raise ValueError(
                    f"Dataset camera config at index {index} is missing 'key'."
                )
            key = str(raw_config["key"])
            if key in seen_keys:
                raise ValueError(f"Duplicate dataset camera key {key!r}.")
            seen_keys.add(key)

            kind = str(
                raw_config.get("kind", "entity" if key == "wrist" else "scene")
            ).lower()
            if kind not in {"scene", "entity"}:
                raise ValueError(
                    f"Unsupported dataset camera kind {kind!r} for camera {key!r}."
                )

            config = self._get_dataset_camera_defaults(key, kind)
            config.update(raw_config)
            config["key"] = key
            config["kind"] = kind

            if kind == "scene":
                scene_camera_configs.append(config)
                continue

            robot_name = config.pop("robot", None)
            link = config.get("link", "auto")
            if link == "auto":
                adapter = (
                    self.require_robot_adapter()
                    if robot_name is None
                    else self.get_robot_adapter(str(robot_name))
                )
                if adapter is None:
                    raise KeyError(
                        f"Robot adapter {robot_name!r} was not found for dataset camera {key!r}."
                    )
                config["link"] = adapter.get_ee_link_name()

            robot = (
                self.require_robot()
                if robot_name is None
                else self.get_robot(str(robot_name))
            )
            if robot is None:
                raise KeyError(
                    f"Robot {robot_name!r} was not found for dataset camera {key!r}."
                )

            sensor_config = {
                k: v for k, v in config.items() if k not in {"key", "kind"}
            }
            camera_handles[key] = self.sim.add_entity_sensor(robot, sensor_config)

        return scene_camera_configs, camera_handles

    @staticmethod
    def _quat_to_rotmat_wxyz(quat: Any) -> np.ndarray:
        return _quat_to_rotmat_wxyz(quat)

    @staticmethod
    def _rotmat_to_axis_angle(rotmat: Any) -> np.ndarray:
        rot = np.asarray(rotmat, dtype=np.float64).reshape(3, 3)
        cos_theta = np.clip((float(np.trace(rot)) - 1.0) * 0.5, -1.0, 1.0)
        theta = float(np.arccos(cos_theta))
        if theta < 1e-8:
            return np.zeros(3, dtype=np.float64)

        axis = np.array(
            [
                rot[2, 1] - rot[1, 2],
                rot[0, 2] - rot[2, 0],
                rot[1, 0] - rot[0, 1],
            ],
            dtype=np.float64,
        )
        denom = 2.0 * np.sin(theta)
        if abs(denom) < 1e-8:
            return np.zeros(3, dtype=np.float64)
        return axis / denom * theta

    def _get_dataset_gripper_opening(self) -> float:
        adapter = self.require_robot_adapter()
        qpos = np.asarray(adapter.get_current_qpos(), dtype=np.float64).reshape(-1)
        if qpos.size == 0:
            return 0.0
        return float(qpos[-1])

    def get_libero_proprio_observation_state(self) -> list[float]:
        """Return LIBERO-style 8D robot proprioception state.

        Layout follows the official LeRobot LIBERO dataset convention:
        end-effector position (3), end-effector orientation axis-angle (3),
        and gripper qpos (2).
        """
        adapter = self.require_robot_adapter()
        ee_pos, ee_quat = adapter.get_ee_pose()
        ee_pos_np = np.asarray(ee_pos, dtype=np.float64).reshape(3)
        ee_axis_angle = self._rotmat_to_axis_angle(self._quat_to_rotmat_wxyz(ee_quat))
        gripper_qpos = self._get_dataset_gripper_qpos(dim=2)
        return [
            *ee_pos_np.astype(float).tolist(),
            *ee_axis_angle.astype(float).tolist(),
            *gripper_qpos.astype(float).tolist(),
        ]

    def _get_dataset_gripper_qpos(self, *, dim: int) -> np.ndarray:
        adapter = self.require_robot_adapter()
        qpos = np.asarray(adapter.get_current_qpos(), dtype=np.float64).reshape(-1)
        fingers_dof = getattr(adapter, "fingers_dof", None)
        if fingers_dof:
            indices = [int(index) for index in fingers_dof]
            values = np.asarray(
                [qpos[index] for index in indices if 0 <= index < qpos.size],
                dtype=np.float64,
            )
        elif qpos.size >= dim:
            values = qpos[-dim:]
        else:
            values = qpos

        if values.size >= dim:
            return values[:dim].copy()
        if values.size == 0:
            return np.zeros(dim, dtype=np.float64)
        return np.pad(values, (0, dim - values.size), mode="edge")

    def _get_libero_gripper_action(
        self,
        previous_action: float | None,
    ) -> float:
        adapter = self.require_robot_adapter()
        fingers_dof = getattr(adapter, "fingers_dof", None)
        if fingers_dof is None:
            return -1.0 if previous_action is None else float(previous_action)

        backend_robot = (
            adapter.get_backend_robot()
            if hasattr(adapter, "get_backend_robot")
            else getattr(adapter, "robot_entity", None)
        )
        if backend_robot is None or not hasattr(
            backend_robot, "get_dofs_control_force"
        ):
            return -1.0 if previous_action is None else float(previous_action)

        control_force = backend_robot.get_dofs_control_force(list(fingers_dof))
        if control_force is None:
            return -1.0 if previous_action is None else float(previous_action)
        if hasattr(control_force, "detach"):
            control_force = control_force.detach()
        if hasattr(control_force, "cpu"):
            control_force = control_force.cpu()
        if hasattr(control_force, "numpy"):
            control_force = control_force.numpy()
        force = np.asarray(control_force, dtype=np.float64).reshape(-1)
        if force.size == 0:
            return -1.0 if previous_action is None else float(previous_action)

        mean_force = float(np.mean(force))
        if abs(mean_force) <= 1e-6:
            return -1.0 if previous_action is None else float(previous_action)
        # Official LIBERO convention: +1 closes and -1 opens the gripper.
        return -1.0 if mean_force > -0.5 else 1.0

    def _compute_libero_eef_delta_action(self) -> list[float]:
        adapter = self.require_robot_adapter()
        current_pos, current_quat = adapter.get_ee_pose()
        current_gripper_opening = self._get_dataset_gripper_opening()
        previous_state = self._dataset_action_previous_state
        previous_gripper_action = (
            None
            if previous_state is None
            else float(previous_state.get("gripper_action", -1.0))
        )
        gripper_action = self._get_libero_gripper_action(previous_gripper_action)
        current_state = {
            "pos": np.asarray(current_pos, dtype=np.float64).reshape(3),
            "quat": np.asarray(current_quat, dtype=np.float64).reshape(4),
            "gripper": np.asarray([current_gripper_opening], dtype=np.float64),
            "gripper_action": gripper_action,
        }

        self._dataset_action_previous_state = current_state
        if previous_state is None:
            return [
                *([0.0] * 6),
                gripper_action,
            ]

        delta_pos = current_state["pos"] - previous_state["pos"]
        prev_rot = self._quat_to_rotmat_wxyz(previous_state["quat"])
        current_rot = self._quat_to_rotmat_wxyz(current_state["quat"])
        delta_rot = current_rot @ prev_rot.T
        delta_rotvec = self._rotmat_to_axis_angle(delta_rot)
        return [
            *delta_pos.astype(float).tolist(),
            *delta_rotvec.astype(float).tolist(),
            gripper_action,
        ]

    def _get_dataset_action_provider(self, action_mode: str | None) -> Any | None:
        mode = (action_mode or self.config.dataset_action_mode).strip().lower()
        if mode == "manual":
            return None
        if mode == "libero_eef_delta":
            return lambda _sim, _step_index: self._compute_libero_eef_delta_action()
        raise ValueError(
            "Unsupported dataset_action_mode "
            f"{action_mode or self.config.dataset_action_mode!r}. "
            "Supported modes are 'libero_eef_delta' and 'manual'."
        )

    def start_dataset_recording(
        self,
        *,
        episode: int = 0,
        backend: str | None = None,
        output_dir: str | Path | None = None,
        repo_id: str | None = None,
        task: str | None = None,
        fps: int | None = None,
        record_hz: float | None = None,
        action_mode: str | None = None,
        camera_key: str | None = None,
        camera_config: dict[str, Any] | None = None,
        camera_configs: list[dict[str, Any]] | None = None,
        backend_config: dict[str, Any] | None = None,
        observation_state_provider: Any | None = None,
    ) -> None:
        """
        Register a dataset recorder, build the scene, and start an episode.

        Call this after ``create_scene(auto_build=False)`` or
        ``load_scene_from_yaml(..., auto_build=False)`` because recorder cameras
        must be attached before the scene is built.
        """
        if self._is_dataset_recording:
            raise RuntimeError("Dataset recording has already been started.")
        if self._dataset_recorder_registered:
            raise RuntimeError("Dataset recorder has already been registered.")
        if not self._scene_created:
            raise RuntimeError("Scene has not been created yet.")
        if self._scene_built:
            raise RuntimeError(
                "Dataset recording must be started before the scene is built. "
                "Create or load the scene with auto_build=False."
            )

        dataset_fps = int(fps if fps is not None else self.get_dataset_recording_fps())
        if dataset_fps <= 0:
            raise RuntimeError("Dataset recording FPS must be positive.")

        dataset_task = task if task is not None else self.config.dataset_task
        dataset_record_hz = (
            float(record_hz)
            if record_hz is not None
            else float(self.config.dataset_record_hz)
            if self.config.dataset_record_hz is not None
            else float(dataset_fps)
        )
        if dataset_record_hz <= 0.0:
            raise RuntimeError("Dataset recording Hz must be positive.")
        scene_camera_configs, camera_handles = (
            self._resolve_dataset_camera_recording_inputs(
                camera_configs,
                camera_key=camera_key,
                camera_config=camera_config,
            )
        )
        self.sim.register_recorder(
            backend=backend or self.config.dataset_recorder_backend,
            output_dir=str(output_dir or self.config.dataset_output_dir),
            repo_id=repo_id or self.config.dataset_repo_id,
            task=dataset_task,
            fps=dataset_fps,
            record_hz=dataset_record_hz,
            record_timing="after",
            camera_configs=scene_camera_configs,
            camera_handles=camera_handles,
            backend_config=backend_config,
            action_provider=self._get_dataset_action_provider(action_mode),
            observation_state_provider=observation_state_provider,
            align_action_with_previous_observation=(
                (action_mode or self.config.dataset_action_mode).strip().lower()
                == "libero_eef_delta"
            ),
        )
        self._dataset_recorder_registered = True
        self._dataset_recorder_finalized = False
        self._dataset_recording_dataset_path = None
        self.build_scene()
        self.start_dataset_recording_episode(episode=episode, task=dataset_task)

    def start_dataset_recording_episode(
        self,
        *,
        episode: int,
        task: str | None = None,
    ) -> None:
        """Start another episode on an already registered dataset recorder."""
        if not self._dataset_recorder_registered:
            raise RuntimeError(
                "Dataset recorder has not been registered. "
                "Call start_dataset_recording() first."
            )
        if self._dataset_recorder_finalized:
            raise RuntimeError("Dataset recorder has already been finalized.")
        if self._is_dataset_recording:
            raise RuntimeError("Dataset recording has already been started.")
        if not self._scene_built:
            raise RuntimeError("Scene has not been built yet.")

        self._dataset_action_previous_state = None
        self.sim.start_recording_episode(
            episode=episode,
            task=task if task is not None else self.config.dataset_task,
        )
        self._is_dataset_recording = True

    def stop_dataset_recording_episode(self) -> int:
        """Stop the active dataset recording episode without finalizing."""
        if not self._is_dataset_recording:
            raise RuntimeError("Dataset recording has not been started.")

        num_frames = self.sim.stop_recording_episode()
        self._is_dataset_recording = False
        self._dataset_action_previous_state = None
        return num_frames

    def finalize_dataset_recording(self) -> str:
        """Finalize the registered dataset recorder after all episodes finish."""
        if not self._dataset_recorder_registered:
            raise RuntimeError("Dataset recorder has not been registered.")
        if self._dataset_recorder_finalized:
            if self._dataset_recording_dataset_path is None:
                raise RuntimeError("Dataset recorder has already been finalized.")
            return self._dataset_recording_dataset_path

        if self._is_dataset_recording:
            self.stop_dataset_recording_episode()

        dataset_path = self.sim.finalize_recorder()
        self._dataset_recording_dataset_path = dataset_path
        self._dataset_recorder_finalized = True
        return dataset_path

    def stop_dataset_recording(self) -> tuple[int, str]:
        """Stop the active dataset recording episode and finalize the dataset."""
        num_frames = self.stop_dataset_recording_episode()
        dataset_path = self.finalize_dataset_recording()
        return num_frames, dataset_path

    def start_recording(self) -> None:
        """Start recording video frames from the environment recording camera."""
        if not self._scene_built:
            raise RuntimeError("Scene has not been built yet.")
        if self._is_recording:
            return
        if self._recording_camera_handle is None:
            raise RuntimeError("Recording camera has not been created.")
        camera = self.sim.get_sensor(self._recording_camera_handle).backend_obj
        if not hasattr(camera, "start_recording") or not hasattr(camera, "render"):
            raise NotImplementedError(
                f"Backend '{self.config.backend}' recording is not supported by the recording camera."
            )
        dt = self.get_sim_dt_seconds()
        if dt <= 0.0:
            raise RuntimeError("Simulation dt must be positive.")
        self._recording_render_interval = max(
            1, int(round(1.0 / (self.get_recording_fps() * dt)))
        )
        self._recording_step_counter = 0
        camera.start_recording()
        self._is_recording = True

    def stop_recording(
        self,
        save_to_filename: str | Path,
        *,
        fps: float | None = None,
    ) -> None:
        """Stop recording and save the video to disk."""
        if not self._is_recording:
            raise RuntimeError("Recording has not been started.")
        if self._recording_camera_handle is None:
            raise RuntimeError("Recording camera has not been created.")
        camera = self.sim.get_sensor(self._recording_camera_handle).backend_obj
        if not hasattr(camera, "stop_recording"):
            raise NotImplementedError(
                f"Backend '{self.config.backend}' recording is not supported by the recording camera."
            )
        output_path = Path(save_to_filename).expanduser()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        camera.stop_recording(
            save_to_filename=str(output_path),
            fps=float(fps if fps is not None else self.get_recording_fps()),
        )
        self._is_recording = False
        self._recording_step_counter = 0
