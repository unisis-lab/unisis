"""Body-teleop LeRobot recording for SO101 purple die → tray (copy of auto demo path).

Same scene / cameras / LeRobot schema as ``realsense_so101_purple_die.py``, but the
arm is driven by RealSense body teleop (not Genesis auto pick-place). Success = die rests in the tray near table height with jaws open
(not merely hovering above the tray); then commit, respawn, until ``--record N``.

Launch (repo root)::

    # Terminal 1 — tracker
    bash /path/to/ego-human-demonstration/run_native_demo.sh

    # Terminal 2 — record 50 successes (sim-only OK)
    SO101_LOCAL_DISABLE=1 uv run python -m examples.teleop.realsense.realsense_so101_purple_die_body_record --record 50

Dataset: ``outputs/datasets/local/so101_purple_die_body`` (separate from auto-pick dataset).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from examples.datasets._so101_replay import (
    RECORD_CAMERA_KEYS,
    RECORD_FPS,
    RECORD_OUTPUT_DIR,
    RECORD_TASK,
    So101LerobotDatasetReplay,
    load_lerobot_episode,
)
from examples.teleop.realsense._so101_die_scene import (
    _DIE_RESPAWN_RNG,
    DIE_HALF_M,
    DIE_OBJ,
    DIE_TABLE_Z,
    GRIP_CLOSE_WIDTH_M,
    OBS_CAM_RES,
    PROJECT_ROOT,
    REPLAY_SPEED,
    TRAY_OBJ,
    TRAY_SUCCESS_HALF_M,
    TRAY_SUCCESS_Z_MIN_M,
    TRAY_XY,
    add_so101_purple_die_scene,
    register_observation_cameras,
    sample_die_pose,
    teleport_tray,
)
from examples.teleop.realsense._so101_die_task import _to_np3, _to_np4
from examples.teleop.realsense.realsense_so101_pcb_cylinder import (  # noqa: E402
    FOLDED_ARM,
    GRIPPER_CLOSED_RAD,
    GRIPPER_OPEN_RAD,
    SO101_URDF,
)
from examples.teleop.realsense.realsense_so101_pcb_cylinder import (
    run as run_so101_teleop,
)
from unisis import Unisis  # noqa: E402

# Separate dataset repository for body demonstrations.
RECORD_REPO_ID = "local/so101_purple_die_body"
DATASET_ROOT = PROJECT_ROOT / RECORD_OUTPUT_DIR / RECORD_REPO_ID
SCENE_INIT_DIR = DATASET_ROOT / "meta" / "scene_init"
TRACE_DIR = DATASET_ROOT / "debug_traces"


def _existing_episode_count() -> int:
    """Next LeRobot episode index. Our local counter used to restart at 0 and
    overwrite episode 0's scene_init while resume appended a new episode.
    """
    info_path = DATASET_ROOT / "meta" / "info.json"
    if not info_path.is_file():
        return 0
    try:
        return int(
            json.loads(info_path.read_text(encoding="utf-8")).get("total_episodes") or 0
        )
    except (OSError, ValueError, TypeError):
        return 0


SUCCESS_HOLD_S = 1.0  # die must stay clearly in tray this long before commit
# Resting die center ≈ table_z + DIE_HALF_M. Cap well below hover-above-tray
# (shared die_in_tray allows +13 cm — that fired while still gripped).
BODY_SUCCESS_Z_MAX_M = float(DIE_HALF_M) + 0.025
# Grip joint near open (SO101: closed≈-0.17, open≈1.75).
BODY_SUCCESS_GRIP_OPEN_FRAC = 0.55
# palm_image_y: 0 = camera-view top, 1 = bottom. Resume when hand is in upper half.
RESUME_PALM_IMAGE_Y_MAX = 0.5
# Basic training: keep the tray fixed (no random re-roll).
LOCK_TRAY_POSE = True
# Fixed pose: face 4 (+Z) up, yaw 0.
_DIE_UPRIGHT_QUAT = (1.0, 0.0, 0.0, 0.0)
# Same table XY as the upright episode just recorded. Every reset uses this.
_DIE_FIXED_XY = (0.09646803140640259, 0.13953366875648499)


def _entity_quat(entity: Any) -> np.ndarray | None:
    if entity is None:
        return None
    if hasattr(entity, "get_quat"):
        q = _to_np4(entity.get_quat())
        if q is not None:
            return q
    if hasattr(entity, "get_rotation"):
        return _to_np4(entity.get_rotation())
    return None


def _place_die_upright(
    die: Any,
    *,
    table_z: float,
    rng: np.random.Generator | None = None,
    xy: tuple[float, float] | None = None,
) -> tuple[float, float]:
    """Keep a table XY (or sample a new one) and force the upright orientation."""
    if xy is None:
        x, y, _quat = sample_die_pose(rng)
    else:
        x, y = float(xy[0]), float(xy[1])
    z = float(table_z) + float(DIE_HALF_M)
    _apply_entity_pose(die, pos=[x, y, z], quat=_DIE_UPRIGHT_QUAT)
    return float(x), float(y)


def _apply_entity_pose(
    entity: Any,
    *,
    pos: list[float] | np.ndarray,
    quat: list[float] | np.ndarray,
) -> None:
    p = np.asarray(pos, dtype=float).reshape(3)
    q = np.asarray(quat, dtype=float).reshape(4)
    entity.set_position([float(p[0]), float(p[1]), float(p[2])])
    entity.set_rotation([float(q[0]), float(q[1]), float(q[2]), float(q[3])])
    if hasattr(entity, "set_velocity"):
        entity.set_velocity([0.0, 0.0, 0.0])


def _scene_init_path(episode_index: int) -> Path:
    return SCENE_INIT_DIR / f"episode_{int(episode_index):06d}.json"


def save_scene_init(episode_index: int, payload: dict[str, Any]) -> Path:
    SCENE_INIT_DIR.mkdir(parents=True, exist_ok=True)
    path = _scene_init_path(episode_index)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def replay_timestamps_s(episode_index: int, nominal: np.ndarray) -> np.ndarray:
    """Wall-clock time of each dataset frame.

    The pose trace is the real teleop clock. LeRobot's own timestamps are
    ``frame/fps`` and play a slow demo too fast.
    """
    path = TRACE_DIR / f"episode_{int(episode_index):06d}_record.jsonl"
    n_frames = len(nominal)
    if n_frames <= 1 or not path.is_file():
        return nominal
    times: list[float] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            times.append(float(json.loads(line)["t"]))
        except (KeyError, TypeError, ValueError):
            continue
    if len(times) < 2:
        return nominal
    src = np.asarray(times, dtype=np.float64)
    src -= float(src[0])
    if float(src[-1]) < 0.5:
        return nominal
    grid = np.linspace(0.0, 1.0, len(src))
    dst = np.linspace(0.0, 1.0, int(n_frames))
    return np.interp(dst, grid, src)


def load_scene_init(episode_index: int) -> dict[str, Any] | None:
    path = _scene_init_path(episode_index)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _round_list(value: Any, n: int) -> list[float] | None:
    try:
        arr = np.asarray(value, dtype=float).reshape(-1)
    except Exception:
        return None
    if arr.size < n or not np.all(np.isfinite(arr[:n])):
        return None
    return [round(float(x), 6) for x in arr[:n]]


class PoseTrace:
    """30 Hz sidecar of commanded joints + EE / jaw / die / tray poses."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._fh = path.open("w", encoding="utf-8")
        self._t0 = time.monotonic()
        self._next = 0.0
        self._i = 0

    def write(self, row: dict[str, Any]) -> None:
        now = time.monotonic()
        if now < self._next:
            return
        self._next = now + (1.0 / 30.0)
        row["i"] = int(self._i)
        row["t"] = round(now - self._t0, 4)
        self._fh.write(json.dumps(row) + "\n")
        self._fh.flush()
        self._i += 1

    def close(self) -> None:
        try:
            self._fh.close()
        except Exception:
            pass


def _pose_trace_row(
    api: dict[str, Any],
    dice: list[Any],
    tray: Any | None,
    *,
    mode: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    q = None
    get_js = api.get("get_joint_state")
    if callable(get_js):
        try:
            q = _round_list(get_js(), 6)
        except Exception:
            q = None
    ee = ee_q = jaw = None
    get_ee = api.get("get_ee_pose")
    if callable(get_ee):
        try:
            pose = get_ee()
            if pose is not None:
                ee = _round_list(pose[0], 3)
                ee_q = _round_list(pose[1], 4)
        except Exception:
            pass
    get_jaw = api.get("get_moving_jaw_pos")
    if callable(get_jaw):
        try:
            jaw = _round_list(get_jaw(), 3)
        except Exception:
            jaw = None
    die = next((d for d in dice if d is not None), None)
    row: dict[str, Any] = {
        "mode": mode,
        "q": q,
        "ee": ee,
        "ee_q": ee_q,
        "jaw": jaw,
        "die": _round_list(die.get_pos(), 3) if die is not None else None,
        "die_q": _round_list(_entity_quat(die), 4) if die is not None else None,
        "tray": _round_list(tray.get_pos(), 3) if tray is not None else None,
    }
    if extra:
        row.update(extra)
    return row


def apply_scene_init(
    payload: dict[str, Any],
    *,
    dice: list[Any],
    tray: Any | None,
) -> None:
    tray_pose = payload.get("tray")
    if tray is not None and isinstance(tray_pose, dict):
        _apply_entity_pose(tray, pos=tray_pose["pos"], quat=tray_pose["quat"])
    die_poses = payload.get("dice") or []
    for die, die_pose in zip(dice, die_poses):
        if die is None or not isinstance(die_pose, dict):
            continue
        _apply_entity_pose(die, pos=die_pose["pos"], quat=die_pose["quat"])


def _palm_image_y(packet: dict[str, Any], hand: str) -> float | None:
    control = packet.get("control", {})
    if not isinstance(control, dict):
        return None
    value = control.get("palm_image_y")
    if isinstance(value, dict):
        value = value.get(hand)
        if value is None and len(control.get("palm_image_y") or {}) == 1:
            value = next(iter(control["palm_image_y"].values()))
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


class So101DieBodyRecord:
    """Teleop extension: records until die-in-tray success; gates follow after reset."""

    def __init__(
        self,
        *,
        dice: list[Any] | None = None,
        tray: Any | None = None,
        tray_xy: tuple[float, float] = TRAY_XY,
        table_z: float = DIE_TABLE_Z,
    ) -> None:
        self._api: dict[str, Any] = {}
        self._dice = list(dice or [])
        self._tray = tray
        self._tray_xy = (float(tray_xy[0]), float(tray_xy[1]))
        self._table_z = float(table_z)
        self._record_episode_idx = _existing_episode_count()
        self._record_successes = 0
        self._recording_rollout = False
        self._record_done = False
        self._success_since: float | None = None
        self._armed = False
        self._follow_gate = False
        self._hand = "right"
        self._pending_scene_init: dict[str, Any] | None = None
        self._trace: PoseTrace | None = None

    def bind(self, **kwargs: Any) -> None:
        self._api.update(kwargs)
        if (
            not self._armed
            and not self._record_done
            and callable(self._api.get("record_start"))
        ):
            self._armed = True
            self._record_start_rollout()

    def recording_finished(self) -> bool:
        return bool(self._record_done)

    def is_active(self) -> bool:
        # True while gated: main loop skips hand→EE follow; arm stays at home.
        return bool(self._follow_gate)

    def cancel(self) -> None:
        self._success_since = None

    def on_packet(self, packet: dict[str, Any], *, hand: str = "right") -> None:
        """Called each frame with RealSense UDP packet (also while follow is gated)."""
        self._hand = hand
        if not self._follow_gate or self._record_done:
            return
        image_y = _palm_image_y(packet, hand)
        if image_y is None:
            return
        if float(image_y) <= float(RESUME_PALM_IMAGE_Y_MAX):
            self._follow_gate = False
            print(
                "[BODY-RECORD] hand back in upper camera view — follow resumed",
                flush=True,
            )
            if not self._recording_rollout and callable(self._api.get("record_start")):
                self._record_start_rollout()

    def _enter_follow_gate(self, *, reason: str) -> None:
        self._follow_gate = True
        self._success_since = None
        reset_arm = self._api.get("reset_arm_home")
        if callable(reset_arm):
            reset_arm()
        print(
            f"[BODY-RECORD] follow paused ({reason}) — "
            "raise hand to UPPER HALF of RealSense view to resume",
            flush=True,
        )

    def register_keybinds(self, *, Key: Any, KeyAction: Any, Keybind: Any) -> list[Any]:
        del Key, KeyAction, Keybind
        return []

    def set_scene_props(
        self,
        *,
        dice: list[Any] | None = None,
        tray: Any | None = None,
        tray_xy: tuple[float, float] | None = None,
        table_z: float | None = None,
    ) -> None:
        if dice is not None:
            self._dice = list(dice)
        if tray is not None:
            self._tray = tray
        if tray_xy is not None:
            self._tray_xy = (float(tray_xy[0]), float(tray_xy[1]))
        if table_z is not None:
            self._table_z = float(table_z)
        self._sync_tray_xy()

    def _sync_tray_xy(self) -> tuple[float, float]:
        if self._tray is not None:
            pos = _to_np3(self._tray.get_pos())
            if pos is not None:
                self._tray_xy = (float(pos[0]), float(pos[1]))
        return self._tray_xy

    def _snapshot_scene_init(self) -> dict[str, Any]:
        """Capture die/tray world poses at episode start (for replay restore)."""
        tray_pos = _to_np3(self._tray.get_pos()) if self._tray is not None else None
        tray_quat = _entity_quat(self._tray)
        dice_payload: list[dict[str, Any]] = []
        for die in self._dice:
            if die is None:
                continue
            pos = _to_np3(die.get_pos())
            quat = _entity_quat(die)
            if pos is None or quat is None:
                continue
            dice_payload.append(
                {
                    "id": getattr(die, "id", None) or getattr(die, "name", None),
                    "pos": [float(x) for x in pos],
                    "quat": [float(x) for x in quat],
                }
            )
        payload: dict[str, Any] = {
            "table_z": float(self._table_z),
            "tray_xy": [float(self._tray_xy[0]), float(self._tray_xy[1])],
            "dice": dice_payload,
        }
        if tray_pos is not None and tray_quat is not None:
            payload["tray"] = {
                "pos": [float(x) for x in tray_pos],
                "quat": [float(x) for x in tray_quat],
            }
        return payload

    def _record_start_rollout(self) -> None:
        start = self._api.get("record_start")
        if not callable(start):
            return
        discard = self._api.get("record_discard")
        if callable(discard) and self._recording_rollout:
            discard()
        ep = int(self._record_episode_idx)
        self._pending_scene_init = self._snapshot_scene_init()
        if self._trace is not None:
            self._trace.close()
        trace_path = TRACE_DIR / f"episode_{ep:06d}_record.jsonl"
        self._trace = PoseTrace(trace_path)
        start(ep)
        self._recording_rollout = True
        self._success_since = None
        die0 = (self._pending_scene_init.get("dice") or [{}])[0]
        die_xy = die0.get("pos", [None, None])[:2]
        print(
            f"[BODY-RECORD] start episode_index={ep} "
            f"(successes {self._record_successes}/"
            f"{self._api.get('record_max_successes', '?')}) "
            f"die_xy={die_xy} — put the die in the tray",
            flush=True,
        )
        print(f"[BODY-RECORD] pose trace → {trace_path}", flush=True)

    def _record_discard_rollout(self, *, reason: str) -> None:
        if not self._recording_rollout:
            return
        discard = self._api.get("record_discard")
        if callable(discard):
            discard()
        self._recording_rollout = False
        self._success_since = None
        self._pending_scene_init = None
        if self._trace is not None:
            self._trace.close()
            self._trace = None
        print(f"[BODY-RECORD] discard ({reason}) — not saved", flush=True)

    def _record_commit_success(self) -> None:
        if not self._recording_rollout:
            return
        stop = self._api.get("record_stop_success")
        n_frames = int(stop() or 0) if callable(stop) else 0
        ep_saved = int(self._record_episode_idx)
        if self._pending_scene_init is not None:
            path = save_scene_init(ep_saved, self._pending_scene_init)
            print(f"[BODY-RECORD] scene_init → {path}", flush=True)
        self._pending_scene_init = None
        if self._trace is not None:
            self._trace.close()
            print(f"[BODY-RECORD] pose trace closed → {self._trace.path}", flush=True)
            self._trace = None
        self._recording_rollout = False
        self._success_since = None
        self._record_successes += 1
        self._record_episode_idx += 1
        max_n = int(self._api.get("record_max_successes") or 0)
        print(
            f"[BODY-RECORD] saved #{self._record_successes} "
            f"frames={n_frames} episode_index={ep_saved}",
            flush=True,
        )
        if max_n > 0 and self._record_successes >= max_n:
            finalize = self._api.get("record_finalize")
            root = finalize() if callable(finalize) else None
            self._record_done = True
            print(
                f"[BODY-RECORD] done {self._record_successes} successes. "
                f"dataset_root={root}",
                flush=True,
            )

    def _snap_tray_fixed(self) -> None:
        """Keep tray at the canonical TRAY_XY (no random jitter)."""
        self._tray_xy = (float(TRAY_XY[0]), float(TRAY_XY[1]))
        if self._tray is None:
            return
        self._tray.set_position(
            [float(TRAY_XY[0]), float(TRAY_XY[1]), float(self._table_z)]
        )
        self._tray.set_rotation([1.0, 0.0, 0.0, 0.0])
        if hasattr(self._tray, "set_velocity"):
            self._tray.set_velocity([0.0, 0.0, 0.0])

    def _reroll_scene(self) -> None:
        if LOCK_TRAY_POSE:
            self._snap_tray_fixed()
            print(
                f"[BODY-RECORD] tray locked xy=[{self._tray_xy[0]:.3f},"
                f"{self._tray_xy[1]:.3f}]",
                flush=True,
            )
        elif self._tray is not None:
            x, y, quat = teleport_tray(
                self._tray, table_z=self._table_z, rng=_DIE_RESPAWN_RNG
            )
            self._tray_xy = (float(x), float(y))
            print(
                f"[BODY-RECORD] tray xy=[{x:.3f},{y:.3f}] "
                f"quat={np.round(quat, 3).tolist()}",
                flush=True,
            )
        for die in self._dice:
            if die is None:
                continue
            x, y = _place_die_upright(die, table_z=self._table_z, xy=_DIE_FIXED_XY)
            die_id = getattr(die, "id", None) or getattr(die, "name", "?")
            print(
                f"[BODY-RECORD] respawn die={die_id} "
                f"xy=[{x:.3f},{y:.3f}] upright face4 yaw0",
                flush=True,
            )
        reset_arm = self._api.get("reset_arm_home")
        if callable(reset_arm):
            reset_arm()

    def on_scene_reset(self) -> None:
        self._record_discard_rollout(reason="Z reset")
        self._reroll_scene()
        if not self._record_done:
            self._enter_follow_gate(reason="Z reset")

    def _gripper_is_open(self) -> bool:
        """True when the jaws are mostly open, excluding held-object placements."""
        held = self._api.get("space_gripper_held")
        if held is not None and bool(held[0]):
            return False
        get_js = self._api.get("get_joint_state")
        if not callable(get_js):
            return True
        try:
            q = get_js()
            grip = float(q[5]) if len(q) > 5 else float(q[-1])
        except Exception:
            return True
        span = float(GRIPPER_OPEN_RAD) - float(GRIPPER_CLOSED_RAD)
        if span <= 1e-6:
            return True
        frac = (grip - float(GRIPPER_CLOSED_RAD)) / span
        return float(frac) >= float(BODY_SUCCESS_GRIP_OPEN_FRAC)

    def _die_resting_in_tray(self) -> bool:
        """Die center in tray XY and near table height (fallen / settled), not hovering."""
        tray_xy = (
            (float(TRAY_XY[0]), float(TRAY_XY[1]))
            if LOCK_TRAY_POSE
            else self._sync_tray_xy()
        )
        tx, ty = float(tray_xy[0]), float(tray_xy[1])
        half = float(TRAY_SUCCESS_HALF_M)
        for die in self._dice:
            if die is None:
                continue
            pos = _to_np3(die.get_pos())
            if pos is None:
                continue
            if max(abs(float(pos[0]) - tx), abs(float(pos[1]) - ty)) > half:
                continue
            z_off = float(pos[2]) - float(self._table_z)
            if float(TRAY_SUCCESS_Z_MIN_M) <= z_off <= float(BODY_SUCCESS_Z_MAX_M):
                return True
        return False

    def _die_success_now(self) -> bool:
        # Not EE-over-tray, not "die above tray while still pinched".
        # Require: die settled in tray footprint + jaws open.
        return self._die_resting_in_tray() and self._gripper_is_open()

    def tick(self) -> None:
        if self._record_done:
            return
        if self._follow_gate:
            # Hold home; resume happens in on_packet when hand is in upper view.
            return
        if not self._recording_rollout:
            return
        if self._trace is not None:
            self._trace.write(
                _pose_trace_row(self._api, self._dice, self._tray, mode="record")
            )
        now = time.monotonic()
        if self._die_success_now():
            if self._success_since is None:
                self._success_since = now
                print(
                    "[BODY-RECORD] die resting in tray + gripper open — holding…",
                    flush=True,
                )
            elif now - float(self._success_since) >= SUCCESS_HOLD_S:
                print("[BODY-RECORD] PLACE SUCCESS", flush=True)
                self._record_commit_success()
                if not self._record_done:
                    self._reroll_scene()
                    self._enter_follow_gate(reason="success reset")
        else:
            self._success_since = None


class So101BodySceneReplay:
    """Joint replay + restore recorded die/tray poses at start and on Z."""

    help_line = (
        "BODY-REPLAY: joints + scene_init poses; Z restarts episode; RealSense ignored"
    )
    finished_message = "[BODY-REPLAY] stopped; exiting control loop"

    def __init__(
        self,
        *,
        joint_replay: So101LerobotDatasetReplay,
        scene_init: dict[str, Any],
        dice: list[Any] | None = None,
        tray: Any | None = None,
        episode_index: int = 0,
    ) -> None:
        self._joint = joint_replay
        self._scene_init = scene_init
        self._dice = list(dice or [])
        self._tray = tray
        self._episode_index = int(episode_index)
        self._api: dict[str, Any] = {}
        self._restored_once = False
        self._trace: PoseTrace | None = None

    def set_scene_props(
        self,
        *,
        dice: list[Any] | None = None,
        tray: Any | None = None,
        **_kwargs: Any,
    ) -> None:
        if dice is not None:
            self._dice = list(dice)
        if tray is not None:
            self._tray = tray

    def bind(self, **kwargs: Any) -> None:
        self._api.update(kwargs)
        self._joint.bind(**kwargs)

    def is_active(self) -> bool:
        return self._joint.is_active()

    def recording_finished(self) -> bool:
        return self._joint.recording_finished()

    def cancel(self) -> None:
        self._joint.cancel()

    def register_keybinds(self, **kwargs: Any) -> list[Any]:
        return self._joint.register_keybinds(**kwargs)

    def _restore_scene(self, *, reason: str) -> None:
        apply_scene_init(self._scene_init, dice=self._dice, tray=self._tray)
        die0 = (self._scene_init.get("dice") or [{}])[0]
        print(
            f"[BODY-REPLAY] restored scene_init ({reason}) "
            f"die_pos={die0.get('pos')} tray={self._scene_init.get('tray', {}).get('pos')}",
            flush=True,
        )

    def on_scene_reset(self) -> None:
        self._restore_scene(reason="Z reset")
        self._joint.on_scene_reset()

    def tick(self) -> None:
        if not self._restored_once:
            self._restored_once = True
            self._restore_scene(reason="replay start")
            trace_path = TRACE_DIR / f"episode_{self._episode_index:06d}_replay.jsonl"
            self._trace = PoseTrace(trace_path)
            print(f"[BODY-REPLAY] pose trace → {trace_path}", flush=True)
        prev_pass = int(getattr(self._joint, "_pass", 0))
        self._joint.tick()
        if self._trace is not None:
            cursor = float(getattr(self._joint, "_cursor", 0.0))
            self._trace.write(
                _pose_trace_row(
                    self._api,
                    self._dice,
                    self._tray,
                    mode="replay",
                    extra={
                        "pass": int(getattr(self._joint, "_pass", 0)) + 1,
                        "cursor": round(cursor, 3),
                        "q_ref": _round_list(
                            self._joint._actions[
                                int(
                                    min(max(cursor, 0.0), len(self._joint._actions) - 1)
                                )
                            ],
                            6,
                        ),
                    },
                )
            )
        # Reset the die to the demonstration start pose on each pass.
        if int(getattr(self._joint, "_pass", 0)) > prev_pass:
            self._restore_scene(reason="loop")
            reset_arm = self._api.get("reset_arm_home")
            if callable(reset_arm):
                reset_arm()


def run(
    port: int,
    hand: str,
    *,
    show_viewer: bool = True,
    synthetic: bool = False,
    max_steps: int = 0,
    record_episodes: int = 0,
    replay_episode: int | None = None,
) -> None:
    if not SO101_URDF.is_file():
        raise FileNotFoundError(f"SO101 URDF missing: {SO101_URDF}")
    if not DIE_OBJ.is_file():
        raise FileNotFoundError(f"Purple die OBJ missing: {DIE_OBJ}")
    if not TRAY_OBJ.is_file():
        raise FileNotFoundError(f"Rounded tray OBJ missing: {TRAY_OBJ}")
    if replay_episode is not None and int(record_episodes) > 0:
        raise ValueError("--replay and --record are mutually exclusive")
    record_n = max(0, int(record_episodes))
    if replay_episode is None and record_n <= 0:
        raise ValueError("body-record requires --record N or --replay EP")

    if (os.environ.get("SO101_LOCAL_DISABLE") or "").strip() in (
        "1",
        "true",
        "True",
        "yes",
    ):
        os.environ.pop("SO101_LOCAL_PORT", None)
        print("[LOCAL] disabled — sim-only", flush=True)

    scene_holder: dict[str, Any] = {
        "dice": [],
        "tray": None,
        "tray_xy": TRAY_XY,
        "record_handles": {},
    }
    body_record = So101DieBodyRecord(
        dice=[],
        tray=None,
        tray_xy=TRAY_XY,
        table_z=DIE_TABLE_Z,
    )
    replay_ext_holder: dict[str, Any] = {"ext": None}

    def _scene_builder(sim: Unisis) -> tuple[Any, list[Any]]:
        robot, dice, tray = add_so101_purple_die_scene(sim)
        scene_holder["dice"] = dice
        scene_holder["tray"] = tray
        tpos = _to_np3(tray.get_pos()) if tray is not None else None
        if tpos is not None:
            scene_holder["tray_xy"] = (float(tpos[0]), float(tpos[1]))
        return robot, dice

    def _after_create(sim: Unisis, robot: Any) -> None:
        caps = register_observation_cameras(sim, robot)
        rh = scene_holder["record_handles"]
        rh.clear()
        rh["top"] = caps["camera1"]
        rh["wrist"] = caps["camera2"]
        body_record.set_scene_props(
            dice=list(scene_holder.get("dice") or []),
            tray=scene_holder.get("tray"),
            tray_xy=scene_holder.get("tray_xy"),
            table_z=DIE_TABLE_Z,
        )
        if LOCK_TRAY_POSE and replay_episode is None:
            body_record._snap_tray_fixed()
            for die in list(scene_holder.get("dice") or []):
                if die is None:
                    continue
                _place_die_upright(
                    die,
                    table_z=DIE_TABLE_Z,
                    xy=_DIE_FIXED_XY,
                )
        ext = replay_ext_holder.get("ext")
        if ext is not None and hasattr(ext, "set_scene_props"):
            ext.set_scene_props(
                dice=list(scene_holder.get("dice") or []),
                tray=scene_holder.get("tray"),
            )

    if replay_episode is not None:
        scene_init = load_scene_init(int(replay_episode))
        if scene_init is None:
            raise FileNotFoundError(
                f"Missing scene_init for episode {int(replay_episode)}: "
                f"{_scene_init_path(int(replay_episode))} "
                "(re-record with the updated body-record entry)"
            )
        actions, times, fps = load_lerobot_episode(DATASET_ROOT, int(replay_episode))
        times = replay_timestamps_s(int(replay_episode), times)
        if float(REPLAY_SPEED) != 1.0:
            times = times / float(REPLAY_SPEED)
        joint_replay = So101LerobotDatasetReplay(
            actions=actions,
            episode_index=int(replay_episode),
            action_hz=fps * float(REPLAY_SPEED),
            dataset_root=DATASET_ROOT,
            loop=True,
            timestamps_s=times,
        )
        teleop_extension: Any = So101BodySceneReplay(
            joint_replay=joint_replay,
            scene_init=scene_init,
            episode_index=int(replay_episode),
        )
        replay_ext_holder["ext"] = teleop_extension
        print(
            f"[BODY-REPLAY] episode={int(replay_episode)} frames={len(actions)} "
            f"from {DATASET_ROOT} wall={float(times[-1]):.1f}s "
            f"(dataset {len(actions) / fps:.1f}s @ {fps:g}fps) "
            f"+ scene_init; Z=restart; RealSense ignored",
            flush=True,
        )
        run_so101_teleop(
            port,
            hand,
            show_viewer=show_viewer,
            synthetic=True,
            max_steps=max_steps,
            scene_builder=_scene_builder,
            initial_arm=FOLDED_ARM,
            enable_keyboard_ee=False,
            grip_close_width_m=GRIP_CLOSE_WIDTH_M,
            enable_unity_sync=True,
            after_create_scene=_after_create,
            teleop_extension=teleop_extension,
        )
        return

    from unisis.engine.data.recording import RecordingSpec

    out_dir = str((PROJECT_ROOT / RECORD_OUTPUT_DIR).resolve())
    recording_spec = RecordingSpec.so101_vla(
        repo_id=RECORD_REPO_ID,
        task=RECORD_TASK,
        output_dir=out_dir,
        camera_keys=RECORD_CAMERA_KEYS,
        image_height=int(OBS_CAM_RES[1]),
        image_width=int(OBS_CAM_RES[0]),
        fps=RECORD_FPS,
        record_hz=float(RECORD_FPS),
        # Teleop is wall-paced (viewer ~60 Hz, sim dt 4 ms ⇒ ~0.24× realtime).
        # sim-clock sampling made LeRobot 30 fps videos ~4× too fast to train on.
        record_clock="wall",
        resume=True,
        # Encode both cameras once at the end. Per-episode AV1 froze the viewer.
        batch_encoding_size=32,
    )

    print(
        f"[BODY-RECORD] SO101 purple-die body teleop → LeRobot; "
        f"target successes={record_n}; "
        f"dataset={(PROJECT_ROOT / RECORD_OUTPUT_DIR / RECORD_REPO_ID).resolve()}; "
        f"UDP {port}; Z=discard+respawn; "
        f"success=die resting in tray + open grip ≥{SUCCESS_HOLD_S:.1f}s",
        flush=True,
    )
    try:
        run_so101_teleop(
            port,
            hand,
            show_viewer=show_viewer,
            synthetic=synthetic,
            max_steps=max_steps,
            scene_builder=_scene_builder,
            initial_arm=FOLDED_ARM,
            enable_keyboard_ee=True,
            grip_close_width_m=GRIP_CLOSE_WIDTH_M,
            enable_unity_sync=True,
            after_create_scene=_after_create,
            teleop_extension=body_record,
            recording_spec=recording_spec,
            recording_camera_handles=scene_holder["record_handles"],
            record_max_success_episodes=record_n,
        )
    finally:
        fin = body_record._api.get("record_finalize")
        if callable(fin):
            try:
                fin()
            except Exception:
                pass


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "RealSense body teleop recording / replay for SO101 purple die → tray"
        )
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--hand", choices=("right",), default="right")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--no-viewer", action="store_true")
    parser.add_argument(
        "--record",
        type=int,
        default=0,
        metavar="N",
        help="Stop after N successful place episodes written to LeRobot",
    )
    parser.add_argument(
        "--replay",
        type=int,
        default=None,
        metavar="EP",
        help="Replay body dataset episode EP (no RealSense; loops)",
    )
    args = parser.parse_args()
    if args.replay is not None and int(args.replay) < 0:
        parser.error("--replay EP must be >= 0")
    if args.replay is not None and int(args.record) > 0:
        parser.error("--replay and --record are mutually exclusive")
    if args.replay is None and int(args.record) < 1:
        parser.error("need --record N (>=1) or --replay EP")
    run(
        args.port,
        args.hand,
        show_viewer=not args.no_viewer,
        synthetic=bool(args.synthetic),
        max_steps=args.max_steps,
        record_episodes=int(args.record),
        replay_episode=None if args.replay is None else int(args.replay),
    )


if __name__ == "__main__":
    main()
