from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from unisis.synthesis.utils import BaseEnvConfig, UnisisBaseEnv


class CubeReplayEnv(UnisisBaseEnv):
    """Replay recorded cube-grasp actions in a synthesis BaseEnv."""

    def __init__(
        self,
        *,
        scene_yaml_path: str | Path | None = None,
        backend: str = "genesis",
        show_viewer: bool = True,
        action_substeps: int | None = None,
        libero_y_flip: bool = False,
        gripper_force_threshold: float = 0.012,
        hold_grasp_force: bool = True,
    ) -> None:
        super().__init__(
            BaseEnvConfig(
                backend=backend,
                show_viewer=show_viewer,
                auto_add_ground=True,
                recording_camera_res=(320, 240),
            )
        )
        if action_substeps is not None and action_substeps < 1:
            raise ValueError("action_substeps must be at least 1.")

        self.scene_yaml_path = Path(scene_yaml_path or _default_scene_yaml()).resolve()
        self.action_substeps = (
            int(action_substeps) if action_substeps is not None else 1
        )
        self.libero_y_flip = bool(libero_y_flip)
        if gripper_force_threshold < 0.0:
            raise ValueError("gripper_force_threshold must be non-negative.")
        self.gripper_force_threshold = float(gripper_force_threshold)
        self.hold_grasp_force = bool(hold_grasp_force)
        self._action_reference_ee_pos: np.ndarray | None = None
        self._action_reference_ee_quat: np.ndarray | None = None
        self._action_reference_gripper_opening: float | None = None

    def load(self) -> None:
        self.load_scene_from_yaml(self.scene_yaml_path, auto_build=True)
        self.sync_action_state()

    def sync_action_state(self) -> None:
        adapter = self.require_robot_adapter()
        ee_pos, ee_quat = adapter.get_ee_pose()
        self._action_reference_ee_pos = np.asarray(ee_pos, dtype=np.float64).reshape(3)
        self._action_reference_ee_quat = _normalize_quat_wxyz(ee_quat)
        self._action_reference_gripper_opening = _get_gripper_opening(adapter)

    def align_to_first_recorded_frame(self) -> None:
        """Match the recorder's first frame, which is captured after one sim step."""
        super().step()
        self.sync_action_state()

    def configure_action_frequency(
        self,
        *,
        replay_hz: float,
        action_substeps: int | None = None,
    ) -> None:
        if action_substeps is not None:
            if action_substeps < 1:
                raise ValueError("action_substeps must be at least 1.")
            self.action_substeps = int(action_substeps)
            return

        dt = self.get_sim_dt_seconds()
        if dt <= 0.0:
            raise RuntimeError("Simulation dt must be positive.")
        if replay_hz <= 0.0:
            raise RuntimeError("Replay Hz must be positive.")
        self.action_substeps = max(1, int(round(1.0 / (float(replay_hz) * dt))))

    def step_action(self, action: Any) -> dict[str, Any]:
        """Execute one recorded 7D EE-delta action."""
        action_np = _to_numpy_action(action)
        if action_np.size < 6:
            raise ValueError(
                "Recorded action must have at least 6 values: "
                "[dx, dy, dz, d_rx, d_ry, d_rz]."
            )
        if (
            self._action_reference_ee_pos is None
            or self._action_reference_ee_quat is None
        ):
            self.sync_action_state()

        adapter = self.require_robot_adapter()
        delta_position = action_np[:3].astype(np.float64).copy()
        delta_axis_angle = action_np[3:6].astype(np.float64).copy()
        if self.libero_y_flip:
            delta_position[1] = -delta_position[1]
            delta_axis_angle[1] = -delta_axis_angle[1]

        current_pos = np.asarray(
            self._action_reference_ee_pos, dtype=np.float64
        ).reshape(3)
        current_quat = _normalize_quat_wxyz(self._action_reference_ee_quat)
        target_pos = current_pos + delta_position
        target_rot = _axis_angle_to_rotmat(delta_axis_angle) @ _quat_to_rotmat_wxyz(
            current_quat
        )
        target_quat = _rotmat_to_quat_wxyz(target_rot)

        # TODO: IK + position-control path accumulates error, causing
        # noticeable drift between the replayed end-effector trajectory and
        # the original recorded trajectory.
        target_qpos = adapter.solve_ik_to_pose(
            target_pos=target_pos,
            target_quat=target_quat,
            init_qpos=adapter.get_current_qpos(),
        )
        adapter.control_motion_qpos(target_qpos)

        if action_np.size >= 7:
            current_opening = (
                _get_gripper_opening(adapter)
                if self._action_reference_gripper_opening is None
                else float(self._action_reference_gripper_opening)
            )
            max_opening = _get_default_open_width(adapter)
            target_opening = float(
                np.clip(current_opening + float(action_np[6]), 0.0, max_opening)
            )
            self._control_gripper(adapter, target_opening)
            self._action_reference_gripper_opening = target_opening

        self._action_reference_ee_pos = target_pos
        self._action_reference_ee_quat = target_quat
        for _ in range(self.action_substeps):
            super().step()

        actual_ee_pos, actual_ee_quat = adapter.get_ee_pose()
        return {
            "target_ee_pos": target_pos.copy(),
            "target_ee_quat": target_quat.copy(),
            "actual_ee_pos": np.asarray(actual_ee_pos, dtype=np.float64).reshape(3),
            "actual_ee_quat": _normalize_quat_wxyz(actual_ee_quat),
            "target_gripper_opening": float(
                self._action_reference_gripper_opening or 0.0
            ),
            "actual_gripper_opening": _get_gripper_opening(adapter),
        }

    # TODO: Gripper control is not working correctly — the gripper fails to
    # grasp and hold the cube. The delta-based opening tracking likely
    # diverges from the physical gripper state, so the close/open threshold
    # logic never engages at the right moment.
    def _control_gripper(self, adapter: Any, target_opening: float) -> None:
        if target_opening <= self.gripper_force_threshold:
            adapter.close_gripper()
            if self.hold_grasp_force and hasattr(adapter, "apply_grasp_force"):
                adapter.apply_grasp_force()
            return
        adapter.open_gripper(target_opening)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _default_scene_yaml() -> Path:
    return (
        _project_root()
        / "examples"
        / "synthesis"
        / "scene_yaml"
        / "cube_recording.yaml"
    )


def _to_numpy_action(action: Any) -> np.ndarray:
    if hasattr(action, "detach"):
        action = action.detach().cpu().numpy()
    return np.asarray(action, dtype=np.float64).reshape(-1)


def _get_gripper_opening(adapter: Any) -> float:
    qpos = np.asarray(adapter.get_current_qpos(), dtype=np.float64).reshape(-1)
    if qpos.size == 0:
        return 0.0
    return float(qpos[-1])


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


def _load_lerobot_dataset(repo_id: str, root: str | Path | None) -> Any:
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as exc:
        raise RuntimeError(
            "LeRobot is required to replay this dataset. Install the project "
            "dependencies that provide lerobot, then rerun this script."
        ) from exc

    kwargs: dict[str, Any] = {}
    if root is not None:
        kwargs["root"] = Path(root).expanduser()
    return LeRobotDataset(repo_id, **kwargs)


def _episode_bounds(dataset: Any, episode_index: int) -> tuple[int, int]:
    episodes = dataset.meta.episodes
    try:
        start = int(episodes["dataset_from_index"][episode_index])
        end = int(episodes["dataset_to_index"][episode_index])
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(
            "Could not resolve episode bounds from dataset.meta.episodes. "
            "Expected 'dataset_from_index' and 'dataset_to_index' entries."
        ) from exc
    if end <= start:
        raise RuntimeError(
            f"Episode {episode_index} has an empty frame range: {start}..{end}."
        )
    return start, end


def _dataset_fps(dataset: Any) -> float:
    for owner in (getattr(dataset, "meta", None), dataset):
        if owner is None:
            continue
        fps = getattr(owner, "fps", None)
        if fps is not None:
            return float(fps)
    info = getattr(getattr(dataset, "meta", None), "info", None)
    if isinstance(info, dict) and info.get("fps") is not None:
        return float(info["fps"])
    raise RuntimeError("Could not determine dataset fps. Pass --replay-hz explicitly.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replay a recorded Franka cube-grasp LeRobot dataset in Unisis."
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default="unisis/cube_demo",
        help="LeRobot dataset repo id to replay.",
    )
    parser.add_argument(
        "--root",
        type=str,
        default=str(_project_root() / "output" / "unisis" / "cube_demo"),
        help="Local LeRobot dataset root.",
    )
    parser.add_argument(
        "--episode-index",
        type=int,
        default=0,
        help="Episode index to replay.",
    )
    parser.add_argument(
        "--scene-yaml",
        type=str,
        default=str(_default_scene_yaml()),
        help="Path to the cube scene YAML file.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional maximum number of dataset frames to replay.",
    )
    parser.add_argument(
        "--action-substeps",
        type=int,
        default=None,
        help=(
            "Simulation steps to run after each recorded action. "
            "By default this is derived from dataset fps and scene dt."
        ),
    )
    parser.add_argument(
        "--replay-hz",
        type=float,
        default=None,
        help="Replay action frequency. Defaults to the dataset fps.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        default="genesis",
        help="Unisis backend used by the replay environment.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Disable the simulator viewer.",
    )
    parser.add_argument(
        "--libero-y-flip",
        action="store_true",
        help="Apply the legacy LIBERO Y-axis action flip before replaying actions.",
    )
    parser.add_argument(
        "--include-initial-action",
        action="store_true",
        help=(
            "Also execute frame 0 action. For datasets recorded with "
            "libero_eef_delta this is normally a zero historical action and "
            "should be skipped."
        ),
    )
    parser.add_argument(
        "--gripper-force-threshold",
        type=float,
        default=0.012,
        help=(
            "Apply close_gripper() and grasp force when the replayed gripper "
            "opening is at or below this value."
        ),
    )
    parser.add_argument(
        "--disable-grasp-force",
        action="store_true",
        help="Disable continuous grasp force when replayed gripper actions close.",
    )
    args = parser.parse_args()

    if args.episode_index < 0:
        raise ValueError("--episode-index must be non-negative.")
    if args.max_frames is not None and args.max_frames < 1:
        raise ValueError("--max-frames must be at least 1 when provided.")
    if args.action_substeps is not None and args.action_substeps < 1:
        raise ValueError("--action-substeps must be at least 1 when provided.")
    if args.replay_hz is not None and args.replay_hz <= 0.0:
        raise ValueError("--replay-hz must be positive when provided.")
    if args.gripper_force_threshold < 0.0:
        raise ValueError("--gripper-force-threshold must be non-negative.")

    dataset = _load_lerobot_dataset(args.repo_id, args.root)
    replay_hz = (
        float(args.replay_hz) if args.replay_hz is not None else _dataset_fps(dataset)
    )
    start_index, end_index = _episode_bounds(dataset, args.episode_index)
    if args.max_frames is not None:
        end_index = min(end_index, start_index + args.max_frames)
    action_start_index = start_index if args.include_initial_action else start_index + 1
    if action_start_index >= end_index:
        raise RuntimeError(
            "No replayable actions remain after skipping the initial historical "
            "action. Increase --max-frames or pass --include-initial-action."
        )

    env = CubeReplayEnv(
        scene_yaml_path=args.scene_yaml,
        backend=args.backend,
        show_viewer=not args.headless,
        action_substeps=args.action_substeps,
        libero_y_flip=args.libero_y_flip,
        gripper_force_threshold=args.gripper_force_threshold,
        hold_grasp_force=not args.disable_grasp_force,
    )
    try:
        env.load()
        env.configure_action_frequency(
            replay_hz=replay_hz,
            action_substeps=args.action_substeps,
        )
        if not args.include_initial_action:
            env.align_to_first_recorded_frame()
        total_actions = end_index - action_start_index
        actual_hz = 1.0 / (env.action_substeps * env.get_sim_dt_seconds())
        print(
            "[replay_cube_dataset] "
            f"Replaying episode {args.episode_index} with {total_actions} actions"
        )
        print(
            "[replay_cube_dataset] "
            f"dataset_hz={replay_hz:g}, dt={env.get_sim_dt_seconds():g}s, "
            f"action_substeps={env.action_substeps}, actual_hz={actual_hz:g}"
        )
        if not args.include_initial_action:
            print(
                "[replay_cube_dataset] "
                "Skipped frame 0 action because libero_eef_delta records "
                "historical deltas: action[i] moves frame i-1 -> frame i"
            )
        for local_index, frame_index in enumerate(range(action_start_index, end_index)):
            frame = dict(dataset[frame_index])
            if "action" not in frame:
                raise KeyError(
                    "Dataset frame does not contain an 'action' field. "
                    "Record with dataset_action_mode='libero_eef_delta' or "
                    "provide manual actions before replaying."
                )
            env.step_action(frame["action"])
            if local_index == 0 or (local_index + 1) % 10 == 0:
                print(
                    "[replay_cube_dataset] "
                    f"Executed {local_index + 1}/{total_actions} actions"
                )
        print("[replay_cube_dataset] Replay complete")
    finally:
        env.close()


if __name__ == "__main__":
    main()
