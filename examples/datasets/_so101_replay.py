"""LeRobot SO101 episode loading and time-based joint replay."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RECORD_TASK = "Pick up the purple die and place it in the tray."
RECORD_REPO_ID = "local/so101_purple_die"
RECORD_OUTPUT_DIR = "outputs/datasets"
RECORD_FPS = 30
# Short keys for dataset recording: top=front scene, wrist=gripper.
RECORD_CAMERA_KEYS = ("top", "wrist")
# Local LeRobot export root (same as --record output).
DATASET_ROOT = PROJECT_ROOT / RECORD_OUTPUT_DIR / RECORD_REPO_ID


def load_lerobot_episode(
    dataset_root: Path,
    episode_index: int = 0,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Load SO101 actions and their recorded timeline through the official reader."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from unisis.engine.data.recording.schema import SO101_ACTION_NAMES

    root = Path(dataset_root)
    if not (root / "meta" / "info.json").is_file():
        raise FileNotFoundError(f"Missing LeRobot metadata under {root}")
    if not isinstance(episode_index, int) or episode_index < 0:
        raise ValueError("episode_index must be a nonnegative integer")
    dataset = LeRobotDataset(
        RECORD_REPO_ID,
        root=root,
        episode_filter=lambda row: row["episode_index"] == episode_index,
        download_videos=False,
        video_backend="pyav",
        token=False,
    )
    feature = dataset.features.get("action", {})
    if tuple(feature.get("names") or ()) != SO101_ACTION_NAMES:
        raise ValueError(
            "Dataset action names/order must match the SO101 recording schema"
        )
    # LeRobot selects episode files; no image/video decoding is needed for joint replay.
    rows = dataset.select_columns(
        ["action", "timestamp", "frame_index", "episode_index"]
    )
    actions = np.asarray(rows["action"], dtype=np.float64)
    times = np.asarray(rows["timestamp"], dtype=np.float64).reshape(-1)
    indices = np.asarray(rows["frame_index"]).reshape(-1)
    episodes = np.asarray(rows["episode_index"]).reshape(-1)
    if (
        actions.ndim != 2
        or actions.shape != (len(times), 6)
        or not len(actions)
        or not np.isfinite(actions).all()
    ):
        raise ValueError("Replay actions must be a nonempty finite (N, 6) array")
    if not np.array_equal(indices, np.arange(len(actions))) or np.any(
        episodes != episode_index
    ):
        raise ValueError("Dataset frames are not in the requested episode order")
    fps = float(dataset.fps)
    if (
        not np.isfinite(fps)
        or fps <= 0
        or not np.isfinite(times).all()
        or not np.allclose(times, np.arange(len(actions)) / fps, rtol=0, atol=1e-4)
    ):
        raise ValueError("Dataset timestamps do not match its declared fps")
    return actions, times, fps


class So101LerobotDatasetReplay:
    """Play back one LeRobot episode with linear joint interpolation (loops).

    Interpolate six joint targets on the recorded timeline. The bound controller
    applies targets through physics; replay does not write joint state.
    """

    help_line = (
        "REPLAY: looping exported LeRobot episode (interpolated); "
        "Z restarts episode; RealSense/keyboard EE ignored"
    )
    finished_message = "[REPLAY] stopped; exiting control loop"

    def __init__(
        self,
        *,
        actions: np.ndarray,
        episode_index: int = 0,
        action_hz: float = float(RECORD_FPS),
        dataset_root: Path | None = None,
        loop: bool = True,
        timestamps_s: np.ndarray | None = None,
    ) -> None:
        self._actions = np.asarray(actions, dtype=np.float64)
        if (
            self._actions.ndim != 2
            or self._actions.shape[1] != 6
            or len(self._actions) == 0
            or not np.isfinite(self._actions).all()
        ):
            raise ValueError("Replay actions must be a nonempty finite (N, 6) array")
        if not np.isfinite(action_hz) or action_hz <= 0:
            raise ValueError("Replay action_hz must be finite and positive")
        self._episode_index = int(episode_index)
        self._dataset_root = (
            Path(dataset_root) if dataset_root is not None else DATASET_ROOT
        )
        self._api: dict[str, Any] = {}
        self._pass = 0
        self._done = False
        self._loop = bool(loop)
        # Nominal spacing. Real playback uses ``_times`` when the demo was slower
        # than this rate (LeRobot stamps every frame at 1/fps).
        self._frame_dt = 1.0 / float(action_hz)
        n = len(self._actions)
        if timestamps_s is not None:
            times = np.asarray(timestamps_s, dtype=np.float64).copy()
            if (
                times.shape != (n,)
                or not np.isfinite(times).all()
                or np.any(np.diff(times) <= 0)
            ):
                raise ValueError(
                    "Replay timestamps must match actions and increase strictly"
                )
            times -= float(times[0])
        else:
            times = np.arange(n, dtype=np.float64) * float(self._frame_dt)
        self._times = times
        self._t0 = 0.0
        self._cursor = 0.0  # continuous frame index in [0, N)
        self._started = False
        self._last_log_i = -1

    def bind(self, **kwargs: Any) -> None:
        self._api.update(kwargs)

    def is_active(self) -> bool:
        return not self._done

    def register_keybinds(self, **_kwargs: Any) -> list[Any]:
        return []

    def cancel(self) -> None:
        self._done = True

    def on_scene_reset(self) -> None:
        self._cursor = 0.0
        self._t0 = time.monotonic()
        self._last_log_i = -1
        print(
            f"[REPLAY] Z → restart episode={self._episode_index} (pass={self._pass})",
            flush=True,
        )

    def recording_finished(self) -> bool:
        return bool(self._done)

    def _sample_q(self, cursor: float) -> tuple[np.ndarray, float]:
        n = len(self._actions)
        if n == 1:
            row = self._actions[0]
            return row[:5].copy(), float(row[5])
        # Hold last keyframe after the final sample.
        if cursor >= float(n - 1):
            row = self._actions[-1]
            return row[:5].copy(), float(row[5])
        i0 = int(np.floor(cursor))
        i1 = min(i0 + 1, n - 1)
        alpha = float(cursor - i0)
        a0 = self._actions[i0]
        a1 = self._actions[i1]
        q = (1.0 - alpha) * a0 + alpha * a1
        return q[:5].copy(), float(q[5])

    def tick(self) -> None:
        apply_q = self._api.get("apply_joint_qpos")
        if not callable(apply_q) or self._done:
            return
        n = len(self._actions)
        now = time.monotonic()
        if not self._started:
            self._started = True
            self._t0 = now
            self._cursor = 0.0
            span = float(self._times[-1])
            print(
                f"[REPLAY] episode={self._episode_index} frames={n} "
                f"wall={span:.2f}s (interpolated) "
                f"loop={self._loop} root={self._dataset_root}",
                flush=True,
            )
        # Advance by the stored timeline, not by assuming every frame is 1/30 s.
        elapsed = now - float(self._t0)
        end = float(self._times[-1])
        self._cursor = float(
            np.interp(min(elapsed, end), self._times, np.arange(n, dtype=np.float64))
        )
        if elapsed >= end + max(float(self._frame_dt), 0.05):
            self._pass += 1
            print(
                f"[REPLAY] pass={self._pass} done ({n} frames) — "
                + ("looping" if self._loop else "exiting"),
                flush=True,
            )
            if self._loop:
                self._cursor = 0.0
                self._t0 = now
                self._last_log_i = -1
            else:
                self._done = True
                arm, grip = self._sample_q(float(n - 1))
                apply_q(arm, grip)
                return
        arm, grip = self._sample_q(self._cursor)
        apply_q(arm, grip)
        i_log = int(self._cursor)
        if i_log != self._last_log_i and (
            i_log == 0 or i_log % 30 == 0 or i_log >= n - 1
        ):
            self._last_log_i = i_log
            print(
                f"[REPLAY] pass={self._pass + 1} "
                f"{min(i_log + 1, n)}/{n} "
                f"lift={arm[1]:+.3f} grip={grip:+.3f}",
                flush=True,
            )
