"""Scripted purple-die pick-and-place controller (experimental)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from examples.datasets._so101_replay import RECORD_OUTPUT_DIR, RECORD_REPO_ID
from examples.teleop.realsense._so101_die_scene import (
    _DIE_RESPAWN_RNG,
    AUTO_PICK_KEY_NAME,
    DIE_HALF_M,
    DIE_SIZE_M,
    DIE_SPAWN_VIZ_REFRESH_S,
    DIE_TABLE_Z,
    TRAY_HALF_M,
    TRAY_SUCCESS_HALF_M,
    TRAY_SUCCESS_Z_MAX_M,
    TRAY_SUCCESS_Z_MIN_M,
    TRAY_XY,
    draw_die_spawn_region,
    teleport_die,
    teleport_tray,
)
from examples.teleop.realsense.realsense_so101_pcb_cylinder import (
    FRANKA_OPEN_WIDTH_M,
    SIM_DT,
)
from unisis.synthesis.env.base_env import (
    pd_control_hz_to_steps,
    target_update_hz_to_steps,
)

AUTO_PICK_POS_TOL_M = 0.028
AUTO_PICK_SOFT_TOL_M = 0.10
AUTO_PICK_XY_TOL_M = 0.020
# Timing follows synthesis defaults: num_waypoints at target_update_hz.
AUTO_PICK_SIM_DT_S = float(SIM_DT)
AUTO_PICK_TARGET_UPDATE_HZ = 50.0
AUTO_PICK_PD_CONTROL_HZ = 250.0
AUTO_PICK_NUM_WAYPOINTS = 100
AUTO_PICK_CART_STEP_M = 0.002  # pose.cartesian_step_size floor
AUTO_PICK_DESCEND_STEP_M = 0.002
AUTO_PICK_JOINT_PATH_FINAL_HOLD_MS = 200.0  # execute_joint_path default
AUTO_PICK_RELEASE_HOLD_MS = 200.0


def _auto_pick_ms_to_steps(ms: float) -> int:
    return max(1, int(round(float(ms) / 1000.0 / AUTO_PICK_SIM_DT_S)))


def _auto_pick_target_interval_steps() -> int:
    return target_update_hz_to_steps(AUTO_PICK_SIM_DT_S, AUTO_PICK_TARGET_UPDATE_HZ)


def _auto_pick_pd_interval_steps() -> int:
    return pd_control_hz_to_steps(AUTO_PICK_SIM_DT_S, AUTO_PICK_PD_CONTROL_HZ)


def _auto_pick_segment_step_m(distance_m: float) -> float:
    """Match synthesis plan_to_pose: span the segment in ~num_waypoints updates."""
    dist = max(float(distance_m), 0.0)
    if dist <= 1e-9:
        return float(AUTO_PICK_CART_STEP_M)
    return max(
        float(AUTO_PICK_CART_STEP_M),
        dist / float(AUTO_PICK_NUM_WAYPOINTS),
    )


def _auto_pick_wall_clock_timeouts() -> tuple[float, float]:
    # SO101 IK + slow cadence: synthesis 2s/segment is a lower bound, not enough wall clock.
    segment_s = float(AUTO_PICK_NUM_WAYPOINTS) / float(AUTO_PICK_TARGET_UPDATE_HZ)
    phase_timeout_s = max(90.0, segment_s * 8.0)
    hard_stall_s = max(180.0, segment_s * 16.0)
    return phase_timeout_s, hard_stall_s


# Seat the jaw PD, then lift (synthesis final_hold_ms).
AUTO_PICK_HOLD_CLOSE_STEPS = _auto_pick_ms_to_steps(AUTO_PICK_JOINT_PATH_FINAL_HOLD_MS)
AUTO_PICK_HOLD_OPEN_STEPS = _auto_pick_ms_to_steps(AUTO_PICK_RELEASE_HOLD_MS)
# Tiny first lift while clamped, then full clearance.
AUTO_PICK_SOFT_LIFT_M = 0.028
AUTO_PICK_SOFT_LIFT_STEPS = max(
    _auto_pick_ms_to_steps(AUTO_PICK_JOINT_PATH_FINAL_HOLD_MS),
    _auto_pick_target_interval_steps()
    * max(1, int(np.ceil(AUTO_PICK_SOFT_LIFT_M / AUTO_PICK_CART_STEP_M))),
)
AUTO_PICK_LIFT_CLEARANCE_M = 0.12
AUTO_PICK_TRAY_CLEARANCE_M = 0.10
# Release height above the tray floor, with clearance for the die.
AUTO_PICK_PLACE_RELEASE_Z_M = 0.042
AUTO_PICK_PREGRASP_OFFSET_M = 0.10
# Pinch axis follows the die yaw (Franka-tested cascade): short side first,
# then other object axes, world axes only as fallback.
AUTO_PICK_CLOSING_AXES = (
    "object_short_axis",
    "object_long_axis",
    "object_x",
    "object_y",
    "world_x",
    "world_y",
)
# OS/Genesis key-repeat fires PRESS many times while G is held.
AUTO_PICK_DEBOUNCE_S = 0.45
# Soft advance / hard abort (wall-clock per phase), scaled with cart cadence.
AUTO_PICK_PHASE_TIMEOUT_S, AUTO_PICK_HARD_STALL_S = _auto_pick_wall_clock_timeouts()
# Auto-loop: brief pause after idle/reset before the next G-equivalent.
AUTO_PICK_AUTO_SETTLE_S = 0.35
AUTO_PICK_IK_FAIL_LOG_EVERY = 30
# Pinch alignment threshold: gripper_frame +Z against world -Z.
AUTO_PICK_DOWN_DOT_MIN = 0.85
# Minimum approach-axis alignment for descent timeout handling.
AUTO_PICK_DOWN_DOT_SOFT = 0.85
# Joint assist: tip jaws down at hover (SO101 wrist_flex).
AUTO_PICK_WRIST_FLEX_DOWN = 1.55
# Only at target_update_hz (same gate as EE cmd) — not every physics tick.
AUTO_PICK_WRIST_FLEX_STEP = 0.04
# SO101 jaw geometry (measured from the STL meshes, gripper_frame_link coords):
# the fixed finger's inner face sits exactly at the EE origin and the finger body
# extends toward EE +X; the moving jaw opens toward EE −X. So a die is held with
# its rear face on the EE origin and its center at EE −X * half_width.
SO101_FIXED_FACE_GAP_M = 0.003
# EE (gripper_frame) above table at pinch. Keep low enough to bite, not so low
# the fixed pad digs into the wood.
AUTO_PICK_EE_ABOVE_TABLE_M = 0.007
# Pinch once height is close; use a slightly soft gate (exact 8 mm equality stalled).
AUTO_PICK_DESCEND_Z_TOL_M = 0.012
AUTO_PICK_DESCEND_Z_SOFT_M = 0.018
AUTO_PICK_YAW_TOL_RAD = 0.10
AUTO_PICK_ROLL_GAIN = 0.6
AUTO_PICK_ROLL_STEP_RAD = 0.06


def _to_np3(value: Any) -> np.ndarray | None:
    try:
        arr = np.asarray(value, dtype=float).reshape(-1)
    except Exception:
        return None
    if arr.size < 3 or not np.all(np.isfinite(arr[:3])):
        return None
    return arr[:3].copy()


def _to_np4(value: Any) -> np.ndarray | None:
    try:
        arr = np.asarray(value, dtype=float).reshape(-1)
    except Exception:
        return None
    if arr.size < 4 or not np.all(np.isfinite(arr[:4])):
        return None
    return arr[:4].copy()


def _die_fixed_jaw_side(
    die_quat_wxyz: np.ndarray,
    die_center: np.ndarray,
    base_xy: np.ndarray,
    local_extents: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Pick the die face the fixed jaw should rest on.

    Candidates are the ±normals of the die's two most-horizontal local axes, so
    the gripper yaw follows the die's actual rotation. Among them take the one
    facing the robot base (the die's rear face). Returns (unit world XY normal
    pointing from die center toward that face, half width along it).
    """
    from unisis.synthesis.engines.grasp.geometry import quat_to_rotmat_wxyz

    rot = quat_to_rotmat_wxyz(np.asarray(die_quat_wxyz, dtype=float).reshape(4))
    order = sorted(range(3), key=lambda i: abs(float(rot[2, i])))[:2]
    to_base = (
        np.asarray(base_xy, dtype=float).reshape(2)
        - np.asarray(die_center, dtype=float).reshape(3)[:2]
    )
    n = float(np.linalg.norm(to_base))
    to_base = to_base / n if n > 1e-6 else np.array([0.0, -1.0])
    best_dir = None
    best_half = 0.5 * float(DIE_SIZE_M)
    best_dot = -np.inf
    for idx in order:
        axis = np.array([rot[0, idx], rot[1, idx], 0.0], dtype=float)
        norm = float(np.linalg.norm(axis))
        if norm < 1e-6:
            continue
        axis /= norm
        half = (
            0.5 * float(local_extents[idx])
            if local_extents is not None
            else 0.5 * float(DIE_SIZE_M)
        )
        for sign in (1.0, -1.0):
            d = sign * axis
            dot = float(np.dot(d[:2], to_base))
            if dot > best_dot:
                best_dot, best_dir, best_half = dot, d, half
    if best_dir is None:
        best_dir = np.array([to_base[0], to_base[1], 0.0], dtype=float)
    return best_dir, best_half


def _yaw_error_rad(current_xy: np.ndarray, target_xy: np.ndarray) -> float:
    """Signed CCW angle (about world +Z) from current to target direction."""
    c = np.asarray(current_xy, dtype=float).reshape(-1)[:2]
    t = np.asarray(target_xy, dtype=float).reshape(-1)[:2]
    return float(np.arctan2(c[0] * t[1] - c[1] * t[0], float(np.dot(c, t))))


def die_in_tray(
    die_pos: np.ndarray,
    *,
    tray_xy: tuple[float, float] | np.ndarray = TRAY_XY,
    table_z: float = DIE_TABLE_Z,
    half_m: float = TRAY_SUCCESS_HALF_M,
    radius_m: float | None = None,
) -> bool:
    """True if the die center rests inside the tray square near table height.

    ``radius_m`` is accepted only for backward-compatible tests; the live check
    uses an axis-aligned square matching the 150 mm tray.
    """
    p = np.asarray(die_pos, dtype=float).reshape(3)
    tx, ty = float(tray_xy[0]), float(tray_xy[1])
    if radius_m is not None:
        if float((p[0] - tx) ** 2 + (p[1] - ty) ** 2) > float(radius_m) ** 2:
            return False
    else:
        if max(abs(float(p[0]) - tx), abs(float(p[1]) - ty)) > float(half_m):
            return False
    z = float(p[2]) - float(table_z)
    return float(TRAY_SUCCESS_Z_MIN_M) <= z <= float(TRAY_SUCCESS_Z_MAX_M)


def _so101_down_quat_wxyz(fixed_dir_world: np.ndarray | None = None) -> np.ndarray:
    """Top-down EE quat: EE +Z = world −Z, EE +X = die→fixed-jaw direction."""
    from unisis.synthesis.engines.grasp.geometry import rotmat_to_quat_wxyz

    x = (
        np.array([0.0, -1.0, 0.0])
        if fixed_dir_world is None
        else np.asarray(fixed_dir_world, dtype=float).reshape(3).copy()
    )
    x[2] = 0.0
    n = float(np.linalg.norm(x))
    x = x / n if n > 1e-6 else np.array([0.0, -1.0, 0.0])
    z = np.array([0.0, 0.0, -1.0])
    y = np.cross(z, x)
    return np.asarray(rotmat_to_quat_wxyz(np.column_stack([x, y, z])), dtype=float)


def _so101_ee_for_die(
    die_center: np.ndarray,
    *,
    fixed_dir_world: np.ndarray,
    half_width_m: float,
    table_z: float,
) -> np.ndarray:
    """EE target: fixed-jaw inner face (= EE origin) just outside the die's rear face."""
    d = np.asarray(fixed_dir_world, dtype=float).reshape(3).copy()
    d[2] = 0.0
    d /= max(float(np.linalg.norm(d)), 1e-9)
    ee = np.asarray(die_center, dtype=float).reshape(3) + d * (
        float(half_width_m) + float(SO101_FIXED_FACE_GAP_M)
    )
    ee[2] = float(table_z) + float(AUTO_PICK_EE_ABOVE_TABLE_M)
    return ee


def _quat_slerp_wxyz(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    a = np.asarray(q0, dtype=float).reshape(4)
    b = np.asarray(q1, dtype=float).reshape(4)
    a = a / max(float(np.linalg.norm(a)), 1e-12)
    b = b / max(float(np.linalg.norm(b)), 1e-12)
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.9995:
        out = a + float(t) * (b - a)
        return out / max(float(np.linalg.norm(out)), 1e-12)
    theta_0 = float(np.arccos(dot))
    theta = theta_0 * float(t)
    s0 = float(np.sin(theta_0 - theta) / np.sin(theta_0))
    s1 = float(np.sin(theta) / np.sin(theta_0))
    out = s0 * a + s1 * b
    return out / max(float(np.linalg.norm(out)), 1e-12)


def _approach_axis_from_quat_wxyz(quat: np.ndarray) -> np.ndarray:
    from unisis.teleop.retarget import franka as franka_retarget

    rot = franka_retarget._matrix_from_quat_wxyz(
        np.asarray(quat, dtype=float).reshape(4)
    )
    return np.asarray(rot[:, 2], dtype=float).reshape(3)


def _sample_world_center_up_grasp(die: Any) -> Any | None:
    """Use Unisis synthesis WorldCenterUpGraspEngine (same family as grasp_object)."""
    from unisis.synthesis.engines.grasp.geometry import (
        extract_entity_trimesh,
        to_numpy,
    )
    from unisis.synthesis.engines.grasp.models import GraspContext
    from unisis.synthesis.engines.grasp.world_center_up_engine import (
        WorldCenterUpGraspEngine,
    )

    pos = _to_np3(die.get_pos())
    quat = _to_np4(die.get_quat())
    if pos is None or quat is None:
        return None
    try:
        mesh = extract_entity_trimesh(die, prefer_visual=True)
    except Exception as exc:
        print(f"[AUTO_PICK] mesh extract failed: {exc}", flush=True)
        return None
    context = GraspContext(
        budget=1,
        object_pos=np.asarray(to_numpy(pos), dtype=np.float64).reshape(3),
        object_quat_wxyz=np.asarray(to_numpy(quat), dtype=np.float64).reshape(4),
        pregrasp_offset=float(AUTO_PICK_PREGRASP_OFFSET_M),
        width_clearance=0.008,
        max_gripper_width=float(FRANKA_OPEN_WIDTH_M),
        min_gripper_width=0.0,
    )
    try:
        last_exc: Exception | None = None
        for axis in AUTO_PICK_CLOSING_AXES:
            try:
                candidates = WorldCenterUpGraspEngine().run(
                    mesh,
                    context,
                    {"closing_axis": axis},
                )
            except (ValueError, ModuleNotFoundError) as exc:
                last_exc = exc
                candidates = []
            if candidates:
                break
        if last_exc is not None and not candidates:
            print(f"[AUTO_PICK] grasp engine failed: {last_exc}", flush=True)
    except Exception as exc:
        print(f"[AUTO_PICK] grasp engine failed: {exc}", flush=True)
        return None
    if not candidates:
        return None
    return candidates[0]


class So101DieAutoPickPlace:
    """One-shot: closest die to EE → grasp → lift → above tray → lower → release.

    With ``auto_loop=True`` (``--auto``), each finish / Z-reset schedules the
    next pick without pressing G.
    """

    help_line = (
        f"AUTO_PICK: press {AUTO_PICK_KEY_NAME} = pick the die → tray; "
        f"on success tray+die respawn + arm→rest; Z resets both; --auto loops without G; "
        f"--record N writes N success rollouts → {RECORD_OUTPUT_DIR}/{RECORD_REPO_ID} "
        f"(omit --record = no dataset)"
    )

    def __init__(
        self,
        *,
        dice: list[Any],
        tray: Any | None = None,
        tray_xy: tuple[float, float] = TRAY_XY,
        table_z: float = DIE_TABLE_Z,
        auto_loop: bool = False,
    ) -> None:
        self._dice = list(dice)
        self._tray = tray
        self._tray_xy = (float(tray_xy[0]), float(tray_xy[1]))
        self._table_z = float(table_z)
        self._auto_loop = bool(auto_loop)
        self._auto_pending = False
        self._auto_ready_t = 0.0
        self._api: dict[str, Any] = {}
        self._phase = "idle"
        self._hold_left = 0
        self._target_pos: np.ndarray | None = None
        self._target_quat: np.ndarray | None = None
        self._die: Any | None = None
        self._grasp_pos: np.ndarray | None = None
        self._pregrasp_pos: np.ndarray | None = None
        self._last_request_t = 0.0
        self._phase_t0 = 0.0
        self._stall_logged = False
        self._ik_fail_streak = 0
        self._fixed_dir: np.ndarray | None = None
        self._roll_cmd: float | None = None
        self._scene: Any | None = None
        self._die_spawn_viz_nodes: list[Any] = []
        self._die_spawn_viz_t = 0.0
        # LeRobot rollout recording (enabled via bind record_* hooks).
        self._record_episode_idx = 0
        self._record_successes = 0
        self._recording_rollout = False
        self._record_done = False
        # execute_joint_path-style cadence (one waypoint / target_update_hz).
        self._cadence_sim_step = 0
        self._cadence_hold_left = 0
        self._cadence_active_cmd: np.ndarray | None = None
        self._phase_step_m = float(AUTO_PICK_CART_STEP_M)

    def bind(self, **kwargs: Any) -> None:
        self._api.update(kwargs)

    def recording_finished(self) -> bool:
        return bool(self._record_done)

    def _record_start_rollout(self) -> None:
        """Begin a new LeRobot episode for this pick→place attempt."""
        start = self._api.get("record_start")
        if not callable(start):
            return
        # Drop any dangling buffer from a previous cancelled attempt.
        discard = self._api.get("record_discard")
        if callable(discard) and self._recording_rollout:
            discard()
        ep = int(self._record_episode_idx)
        start(ep)
        self._recording_rollout = True
        print(
            f"[RECORD] start rollout episode_index={ep} "
            f"(successes so far {self._record_successes}/"
            f"{self._api.get('record_max_successes', '?')})",
            flush=True,
        )

    def _record_discard_rollout(self, *, reason: str) -> None:
        if not self._recording_rollout:
            return
        discard = self._api.get("record_discard")
        if callable(discard):
            discard()
        self._recording_rollout = False
        print(f"[RECORD] discard rollout ({reason}) — not saved", flush=True)

    def _record_commit_success(self) -> None:
        """Save the current buffer as one episode only after PLACE SUCCESS."""
        if not self._recording_rollout:
            return
        stop = self._api.get("record_stop_success")
        n_frames = 0
        if callable(stop):
            n_frames = int(stop() or 0)
        self._recording_rollout = False
        self._record_successes += 1
        self._record_episode_idx += 1
        max_n = int(self._api.get("record_max_successes") or 0)
        print(
            f"[RECORD] saved rollout #{self._record_successes} "
            f"frames={n_frames} episode_index={self._record_episode_idx - 1}",
            flush=True,
        )
        if max_n > 0 and self._record_successes >= max_n:
            finalize = self._api.get("record_finalize")
            root = finalize() if callable(finalize) else None
            self._record_done = True
            self._auto_loop = False
            self._auto_pending = False
            print(
                f"[RECORD] done {self._record_successes} successful rollouts. "
                f"dataset_root={root}",
                flush=True,
            )

    def set_scene(self, scene: Any) -> None:
        self._scene = scene
        self.redraw_die_spawn_viz(force=True)

    def redraw_die_spawn_viz(self, *, force: bool = False) -> None:
        now = time.monotonic()
        if (not force) and (now - float(self._die_spawn_viz_t)) < float(
            DIE_SPAWN_VIZ_REFRESH_S
        ):
            return
        self._die_spawn_viz_t = now
        if self._scene is None:
            return
        draw_die_spawn_region(
            self._scene,
            table_z=self._table_z,
            nodes=self._die_spawn_viz_nodes,
        )

    def is_active(self) -> bool:
        return self._phase != "idle"

    def set_tray(self, tray: Any, tray_xy: tuple[float, float] | None = None) -> None:
        self._tray = tray
        if tray_xy is not None:
            self._tray_xy = (float(tray_xy[0]), float(tray_xy[1]))
        else:
            self._sync_tray_xy()

    def _sync_tray_xy(self) -> tuple[float, float]:
        """Refresh cached tray XY from the live entity (tray may have been re-rolled)."""
        if self._tray is not None:
            pos = _to_np3(self._tray.get_pos())
            if pos is not None:
                self._tray_xy = (float(pos[0]), float(pos[1]))
        return self._tray_xy

    def _die_already_in_tray(self, die: Any) -> bool:
        pos = _to_np3(die.get_pos()) if die is not None else None
        if pos is None:
            return False
        return die_in_tray(pos, tray_xy=self._sync_tray_xy(), table_z=self._table_z)

    def enable_auto_loop(self, enabled: bool = True) -> None:
        self._auto_loop = bool(enabled)
        if self._auto_loop:
            self._schedule_auto(reason="enable")

    def _schedule_auto(self, *, reason: str = "") -> None:
        if not self._auto_loop:
            return
        self._auto_pending = True
        self._auto_ready_t = time.monotonic() + float(AUTO_PICK_AUTO_SETTLE_S)
        tag = f" ({reason})" if reason else ""
        print(
            f"[AUTO_PICK] auto: next pick in {AUTO_PICK_AUTO_SETTLE_S:.2f}s{tag}",
            flush=True,
        )

    def _reroll_tray(
        self,
    ) -> tuple[float, float, tuple[float, float, float, float]] | None:
        if self._tray is None:
            return None
        x, y, quat = teleport_tray(
            self._tray, table_z=self._table_z, rng=_DIE_RESPAWN_RNG
        )
        self._tray_xy = (float(x), float(y))
        print(
            f"[AUTO_PICK] tray xy=[{x:.3f},{y:.3f}] "
            f"yaw={np.degrees(np.arctan2(quat[3], quat[0]) * 2.0):.0f}deg",
            flush=True,
        )
        return x, y, quat

    def cancel(self) -> None:
        if self._phase == "idle":
            return
        print(f"[AUTO_PICK] cancelled (was {self._phase})", flush=True)
        open_grip = self._api.get("open_gripper")
        if callable(open_grip):
            open_grip()
        self._record_discard_rollout(reason="cancel")
        self._reset_idle()

    def on_scene_reset(self) -> None:
        """Z / scene reset: cancel auto-pick, re-roll tray then every table die."""
        self._record_discard_rollout(reason="Z reset")
        self._reset_idle()
        self._reroll_tray()
        for die in self._dice:
            if die is None:
                continue
            x, y, quat = teleport_die(die, table_z=self._table_z, rng=_DIE_RESPAWN_RNG)
            die_id = getattr(die, "id", None) or getattr(die, "name", "?")
            print(
                f"[AUTO_PICK] reset respawn die={die_id} "
                f"xy=[{x:.3f},{y:.3f}] quat={np.round(quat, 3).tolist()}",
                flush=True,
            )
        if not self._record_done:
            self._schedule_auto(reason="Z reset")

    def _reset_idle(self) -> None:
        self._phase = "idle"
        self._hold_left = 0
        self._die = None
        self._grasp_pos = None
        self._pregrasp_pos = None
        self._target_pos = None
        self._fixed_dir = None
        self._roll_cmd = None
        self._stall_logged = False
        self._ik_fail_streak = 0
        self._cadence_hold_left = 0
        self._cadence_active_cmd = None
        self._phase_step_m = float(AUTO_PICK_CART_STEP_M)

    def _enter_phase(self, phase: str) -> None:
        self._phase = phase
        self._phase_t0 = time.monotonic()
        self._stall_logged = False
        self._ik_fail_streak = 0
        self._cadence_hold_left = 0
        self._cadence_active_cmd = None
        # Synthesis grasp/place: ~100 waypoints for the segment @ 50 Hz.
        if phase == "descend":
            self._phase_step_m = float(AUTO_PICK_DESCEND_STEP_M)
        else:
            target = None
            if phase in ("open", "pregrasp", "orient"):
                target = self._pregrasp_pos
            elif phase in (
                "soft_lift",
                "lift",
                "to_tray",
                "place_lower",
                "release",
                "retreat",
            ):
                target = self._target_pos
            err = self._ee_error(target) if target is not None else None
            self._phase_step_m = (
                _auto_pick_segment_step_m(err)
                if err is not None
                else float(AUTO_PICK_CART_STEP_M)
            )
        print(
            f"[AUTO_PICK] → {phase} step={self._phase_step_m * 1000:.1f}mm "
            f"@ {AUTO_PICK_TARGET_UPDATE_HZ:.0f}Hz",
            flush=True,
        )

    def register_keybinds(self, *, Key: Any, KeyAction: Any, Keybind: Any) -> list[Any]:
        key = getattr(Key, AUTO_PICK_KEY_NAME, None)
        if key is None:
            print(
                f"[AUTO_PICK] Key.{AUTO_PICK_KEY_NAME} missing; auto pick disabled",
                flush=True,
            )
            return []
        return [
            Keybind(
                "auto_pick_die_to_tray",
                key,
                KeyAction.PRESS,
                callback=self.request,
            )
        ]

    def request(self, *, from_auto: bool = False) -> None:
        now = time.monotonic()
        # Key-repeat / double-fire while G is held — silent ignore.
        # Auto-scheduled kicks bypass debounce (settle already spaced them).
        if (not from_auto) and (
            (now - float(self._last_request_t)) < float(AUTO_PICK_DEBOUNCE_S)
        ):
            return
        self._last_request_t = now
        self._auto_pending = False
        # A second press restarts the sequence.
        if self.is_active():
            open_grip = self._api.get("open_gripper")
            if callable(open_grip):
                open_grip()
            self._record_discard_rollout(reason="restart")
            self._reset_idle()
            print("[AUTO_PICK] restart", flush=True)

        if self._record_done:
            print("[RECORD] already finished target successes; ignore pick", flush=True)
            return

        def _abort(msg: str) -> None:
            print(msg, flush=True)
            self._schedule_auto(reason="retry")

        get_ee = self._api.get("get_ee_pose")
        if not callable(get_ee):
            _abort("[AUTO_PICK] not bound yet")
            return
        ee_pose = get_ee()
        ee_pos = _to_np3(ee_pose[0] if isinstance(ee_pose, tuple) else None)
        if ee_pos is None:
            _abort("[AUTO_PICK] EE pose unavailable")
            return

        best = None
        best_dist = float("inf")
        tray_stuck: list[Any] = []
        for die in self._dice:
            if die is None:
                continue
            pos = _to_np3(die.get_pos())
            if pos is None:
                continue
            # Skip flying dice and anything already seated in the tray.
            if float(pos[2]) > self._table_z + DIE_HALF_M + 0.06:
                continue
            if self._die_already_in_tray(die):
                tray_stuck.append(die)
                continue
            dist = float(np.linalg.norm(pos - ee_pos))
            if dist < best_dist:
                best_dist = dist
                best = die
        if best is None:
            # Respawn dice already inside the tray.
            if tray_stuck:
                print(
                    f"[AUTO_PICK] die already in tray → force respawn "
                    f"(n={len(tray_stuck)})",
                    flush=True,
                )
                self._reroll_tray()
                for die in tray_stuck:
                    teleport_die(die, table_z=self._table_z, rng=_DIE_RESPAWN_RNG)
                self._schedule_auto(reason="cleared tray")
                return
            _abort("[AUTO_PICK] no reachable die near EE")
            return

        candidate = _sample_world_center_up_grasp(best)
        if candidate is None:
            _abort("[AUTO_PICK] synthesis grasp candidate failed")
            return

        grasp_center = _to_np3(candidate.pos)
        if grasp_center is None:
            _abort("[AUTO_PICK] invalid grasp pos")
            return
        # Pinch at ~die mid-height (not stabbing the top face).
        grasp_center = grasp_center.copy()
        grasp_center[2] = max(
            float(grasp_center[2]),
            float(self._table_z) + float(DIE_HALF_M) - 0.002,
        )

        robot = self._api.get("robot")
        base_pos = _to_np3(robot.get_pos()) if robot is not None else None
        base_xy = base_pos[:2] if base_pos is not None else np.zeros(2)
        die_quat = _to_np4(best.get_quat())
        meta = getattr(candidate, "metadata", None) or {}
        local_ext = meta.get("local_extents")
        fixed_dir, half_w = _die_fixed_jaw_side(
            die_quat if die_quat is not None else np.array([1.0, 0.0, 0.0, 0.0]),
            grasp_center,
            base_xy,
            None
            if local_ext is None
            else np.asarray(local_ext, dtype=float).reshape(3),
        )
        quat = _so101_down_quat_wxyz(fixed_dir)
        grasp_pos = _so101_ee_for_die(
            grasp_center,
            fixed_dir_world=fixed_dir,
            half_width_m=half_w,
            table_z=self._table_z,
        )
        pregrasp = grasp_pos.copy()
        pregrasp[2] = float(grasp_pos[2]) + float(AUTO_PICK_PREGRASP_OFFSET_M)
        shift = grasp_pos - grasp_center
        closing = -fixed_dir
        yaw_deg = float(
            np.degrees(np.arctan2(float(fixed_dir[1]), float(fixed_dir[0])))
        )
        strategy = (getattr(candidate, "metadata", None) or {}).get("closing_axis", "?")

        self._die = best
        self._grasp_pos = grasp_pos
        self._pregrasp_pos = pregrasp
        self._target_quat = quat
        self._fixed_dir = fixed_dir
        self._roll_cmd = None
        self._hold_left = _auto_pick_ms_to_steps(AUTO_PICK_JOINT_PATH_FINAL_HOLD_MS)
        die_id = getattr(best, "id", None) or getattr(best, "name", "?")
        print(
            f"[AUTO_PICK] start die={die_id} dist={best_dist:.3f}m "
            f"obj={np.round(grasp_center, 3).tolist()} "
            f"ee={np.round(grasp_pos, 3).tolist()} "
            f"shift={np.round(shift, 3).tolist()} "
            f"close={np.round(closing, 2).tolist()} fixed_yaw={yaw_deg:.0f}deg "
            f"axis={strategy} half_w={half_w:.3f} "
            f"src={getattr(candidate, 'source', '?')}",
            flush=True,
        )
        open_grip = self._api.get("open_gripper")
        if callable(open_grip):
            open_grip()
        self._record_start_rollout()
        self._enter_phase("open")

    def _ee_error(self, target: np.ndarray) -> float | None:
        get_ee = self._api.get("get_ee_pose")
        if not callable(get_ee):
            return None
        ee_pose = get_ee()
        ee_pos = _to_np3(ee_pose[0] if isinstance(ee_pose, tuple) else None)
        if ee_pos is None:
            return None
        return float(np.linalg.norm(ee_pos - target))

    def _ee_xy_error(self, target: np.ndarray) -> float | None:
        get_ee = self._api.get("get_ee_pose")
        if not callable(get_ee):
            return None
        ee_pose = get_ee()
        ee_pos = _to_np3(ee_pose[0] if isinstance(ee_pose, tuple) else None)
        if ee_pos is None:
            return None
        return float(np.linalg.norm(ee_pos[:2] - np.asarray(target, dtype=float)[:2]))

    def _ee_z_error(self, target: np.ndarray) -> float | None:
        get_ee = self._api.get("get_ee_pose")
        if not callable(get_ee):
            return None
        ee_pose = get_ee()
        ee_pos = _to_np3(ee_pose[0] if isinstance(ee_pose, tuple) else None)
        if ee_pos is None:
            return None
        return float(abs(float(ee_pos[2]) - float(np.asarray(target, dtype=float)[2])))

    def _ee_down_dot(self) -> float | None:
        get_ee = self._api.get("get_ee_pose")
        if not callable(get_ee):
            return None
        ee_pose = get_ee()
        quat = _to_np4(ee_pose[1] if isinstance(ee_pose, tuple) else None)
        if quat is None:
            return None
        approach = _approach_axis_from_quat_wxyz(quat)
        return float(np.dot(approach, np.array([0.0, 0.0, -1.0], dtype=float)))

    def _measured_fixed_dir(self) -> np.ndarray | None:
        """World XY direction from the jaw gap toward the fixed finger.

        Geometry says EE +X; the sign is re-checked against the moving jaw link
        (which must sit on the opposite side).
        """
        get_ee = self._api.get("get_ee_pose")
        if not callable(get_ee):
            return None
        ee_pose = get_ee()
        if not isinstance(ee_pose, tuple):
            return None
        ee_pos = _to_np3(ee_pose[0])
        quat = _to_np4(ee_pose[1])
        if ee_pos is None or quat is None:
            return None
        from unisis.teleop.retarget import franka as franka_retarget

        x_axis = franka_retarget._matrix_from_quat_wxyz(quat)[:, 0]
        get_jaw = self._api.get("get_moving_jaw_pos")
        jaw = _to_np3(get_jaw()) if callable(get_jaw) else None
        if jaw is not None and float(np.dot(jaw - ee_pos, x_axis)) > 0.0:
            x_axis = -x_axis
        d = np.array([x_axis[0], x_axis[1]], dtype=float)
        n = float(np.linalg.norm(d))
        return d / n if n > 1e-6 else None

    def _yaw_error(self) -> float | None:
        if self._fixed_dir is None:
            return None
        cur = self._measured_fixed_dir()
        if cur is None:
            return None
        return _yaw_error_rad(cur, self._fixed_dir[:2])

    def _servo_roll(self) -> float | None:
        """Closed-loop wrist_roll so the fixed finger faces the die's rear face."""
        if self._roll_cmd is None:
            get_roll = self._api.get("get_wrist_roll")
            if not callable(get_roll):
                return None
            self._roll_cmd = float(get_roll())
        err = self._yaw_error()
        if err is not None:
            self._roll_cmd += float(
                np.clip(
                    float(AUTO_PICK_ROLL_GAIN) * err,
                    -float(AUTO_PICK_ROLL_STEP_RAD),
                    float(AUTO_PICK_ROLL_STEP_RAD),
                )
            )
        return err

    def _yaw_aligned(self) -> bool:
        err = self._yaw_error()
        return err is not None and abs(err) <= float(AUTO_PICK_YAW_TOL_RAD)

    def _jaws_vertical(self) -> bool:
        dot = self._ee_down_dot()
        return dot is not None and dot >= float(AUTO_PICK_DOWN_DOT_MIN)

    def _ee_reached(self, target: np.ndarray, *, soft: bool = False) -> bool:
        err = self._ee_error(target)
        if err is None:
            return False
        tol = float(AUTO_PICK_SOFT_TOL_M if soft else AUTO_PICK_POS_TOL_M)
        return err <= tol

    def _phase_timed_out(self) -> bool:
        return (time.monotonic() - float(self._phase_t0)) >= float(
            AUTO_PICK_PHASE_TIMEOUT_S
        )

    def _hard_stalled(self) -> bool:
        return (time.monotonic() - float(self._phase_t0)) >= float(
            AUTO_PICK_HARD_STALL_S
        )

    def _abort_episode(self, reason: str, *, respawn_die: bool = True) -> None:
        """Cancel the episode. On stall/timeout, respawn the die + arm→rest so
        --auto does not retry the same unreachable pose forever.
        """
        print(f"[AUTO_PICK] abort @ {self._phase}: {reason}", flush=True)
        open_grip = self._api.get("open_gripper")
        if callable(open_grip):
            open_grip()
        die = self._die
        self._record_discard_rollout(reason=f"abort:{reason}")
        self._reset_idle()
        if respawn_die and die is not None:
            x, y, quat = teleport_die(die, table_z=self._table_z, rng=_DIE_RESPAWN_RNG)
            print(
                f"[AUTO_PICK] abort respawn die xy=[{x:.3f},{y:.3f}] "
                f"quat={np.round(quat, 3).tolist()}",
                flush=True,
            )
            reset_arm = self._api.get("reset_arm_home")
            if callable(reset_arm):
                reset_arm()
                print("[AUTO_PICK] abort → arm→rest", flush=True)
        else:
            print(
                "[AUTO_PICK] abort keeps die pose (arm/tray unchanged); "
                f"press {AUTO_PICK_KEY_NAME} / Z or wait for auto retry",
                flush=True,
            )
        self._schedule_auto(reason="stall abort")

    def _maybe_force_or_stall(
        self, target: np.ndarray, *, need_vertical: bool = False
    ) -> bool:
        """Return True if we should advance; hard-stall aborts + respawns."""
        pos_ok = self._ee_reached(target)
        vert_ok = (not need_vertical) or self._jaws_vertical()
        if pos_ok and vert_ok:
            return True
        if not self._phase_timed_out():
            return False
        err = self._ee_error(target)
        soft_pos = err is not None and err <= float(AUTO_PICK_SOFT_TOL_M)
        if soft_pos and vert_ok:
            if not self._stall_logged:
                self._stall_logged = True
                print(
                    f"[AUTO_PICK] soft-advance {self._phase} err={err:.3f}m "
                    f"down_dot={self._ee_down_dot()}",
                    flush=True,
                )
            return True
        if self._hard_stalled():
            self._abort_episode(
                f"stall @ {self._phase} "
                f"err={err if err is not None else float('nan'):.3f}m "
                f"down_dot={self._ee_down_dot()}"
            )
            return False
        if not self._stall_logged:
            self._stall_logged = True
            print(
                f"[AUTO_PICK] stall @ {self._phase} "
                f"err={err if err is not None else float('nan'):.3f}m "
                f"down_dot={self._ee_down_dot()} "
                f"need_vert={need_vertical} — waiting until "
                f"{AUTO_PICK_HARD_STALL_S:.0f}s then respawn",
                flush=True,
            )
        return False

    def _cmd_quat(self) -> np.ndarray:
        """Prefer current EE quat for transit; fall back to down quat."""
        down = self._target_quat
        assert down is not None
        get_ee = self._api.get("get_ee_pose")
        if not callable(get_ee):
            return down
        ee_pose = get_ee()
        cur = _to_np4(ee_pose[1] if isinstance(ee_pose, tuple) else None)
        return cur if cur is not None else down

    def _drive_to(
        self,
        pos: np.ndarray,
        *,
        grip_open: bool,
        pos_only: bool = True,
        require_orientation: bool = False,
        step_m: float | None = None,
        assist_wrist_flex: bool = False,
    ) -> None:
        apply_ee = self._api.get("apply_ee")
        if not callable(apply_ee) or self._target_quat is None:
            return
        goal = np.asarray(pos, dtype=float).reshape(3)
        step = float(self._phase_step_m if step_m is None else step_m)
        target_iv = _auto_pick_target_interval_steps()
        pd_iv = _auto_pick_pd_interval_steps()

        if self._cadence_hold_left <= 0:
            get_ee = self._api.get("get_ee_pose")
            cmd = goal.copy()
            if callable(get_ee):
                ee_pose = get_ee()
                ee_pos = _to_np3(ee_pose[0] if isinstance(ee_pose, tuple) else None)
                if ee_pos is not None:
                    delta = goal - ee_pos
                    dist = float(np.linalg.norm(delta))
                    if dist > step > 0.0:
                        cmd = ee_pos + delta * (step / dist)
            self._cadence_active_cmd = cmd
            self._cadence_hold_left = target_iv

        self._cadence_sim_step += 1
        self._cadence_hold_left -= 1

        cmd = self._cadence_active_cmd
        if cmd is None:
            return

        open_w = float(self._api.get("open_width_m", FRANKA_OPEN_WIDTH_M))
        close_w = float(self._api.get("close_width_m", 0.0))
        quat = self._target_quat if require_orientation else self._cmd_quat()

        ok: bool | None = None
        publish = self._cadence_sim_step % pd_iv == 0
        # New waypoint boundary: publish EE + optional wrist tip at command Hz only.
        new_waypoint = self._cadence_hold_left == target_iv - 1
        if publish:
            ok = apply_ee(
                cmd,
                quat,
                grip_width=open_w if grip_open else close_w,
                apply_wrist_roll=False,
                require_orientation=bool(require_orientation),
                pos_only=bool(pos_only),
                wrist_roll=self._roll_cmd,
            )
        if assist_wrist_flex and new_waypoint:
            nudge = self._api.get("nudge_wrist_flex")
            if callable(nudge):
                nudge(
                    float(AUTO_PICK_WRIST_FLEX_DOWN),
                    step=float(AUTO_PICK_WRIST_FLEX_STEP),
                )
        if ok is False:
            self._ik_fail_streak += 1
            if self._ik_fail_streak == 1 or (
                self._ik_fail_streak % int(AUTO_PICK_IK_FAIL_LOG_EVERY) == 0
            ):
                err = self._ee_error(pos)
                print(
                    f"[AUTO_PICK] IK fail x{self._ik_fail_streak} @ {self._phase} "
                    f"cmd={np.round(cmd, 3).tolist()} "
                    f"err={err if err is not None else float('nan'):.3f}m "
                    f"down_dot={self._ee_down_dot()} "
                    f"pos_only={pos_only}",
                    flush=True,
                )
        elif ok is True:
            self._ik_fail_streak = 0

    def tick(self) -> None:
        self.redraw_die_spawn_viz()
        if self._phase == "idle":
            if (
                self._auto_loop
                and self._auto_pending
                and time.monotonic() >= float(self._auto_ready_t)
            ):
                self._auto_pending = False
                self.request(from_auto=True)
            return
        if self._pregrasp_pos is None or self._grasp_pos is None:
            self.cancel()
            self._schedule_auto(reason="abort")
            return

        if self._phase == "open":
            self._hold_left -= 1
            # Position-only transit; downward orientation is applied at hover.
            self._drive_to(self._pregrasp_pos, grip_open=True, pos_only=True)
            if self._hold_left <= 0:
                self._enter_phase("pregrasp")
            return

        if self._phase == "pregrasp":
            self._drive_to(self._pregrasp_pos, grip_open=True, pos_only=True)
            if self._maybe_force_or_stall(self._pregrasp_pos, need_vertical=False):
                self._enter_phase("orient")
            return

        if self._phase == "orient":
            # Hold hover with pos-only IK; tip jaws via wrist_flex (no sky-hook quat IK)
            # and servo wrist_roll to the die's yaw.
            self._servo_roll()
            self._drive_to(
                self._pregrasp_pos,
                grip_open=True,
                pos_only=True,
                assist_wrist_flex=True,
            )
            xy_err = self._ee_xy_error(self._pregrasp_pos)
            hover_ok = self._ee_reached(self._pregrasp_pos, soft=True) or (
                xy_err is not None and xy_err <= float(AUTO_PICK_XY_TOL_M)
            )
            if self._jaws_vertical() and hover_ok and self._yaw_aligned():
                print(
                    f"[AUTO_PICK] jaws vertical down_dot={self._ee_down_dot()} "
                    f"yaw_err={np.degrees(self._yaw_error() or 0.0):.1f}deg",
                    flush=True,
                )
                self._enter_phase("descend")
                return
            if self._phase_timed_out():
                dot = self._ee_down_dot()
                yaw_err = self._yaw_error()
                # Prefer soft-descend over abort when already hovering — wall-clock
                # alone is not "stuck"; yaw/tip often need longer than one timeout.
                if hover_ok and (
                    (
                        dot is not None
                        and float(dot) >= float(AUTO_PICK_DOWN_DOT_SOFT)
                        and yaw_err is not None
                        and abs(yaw_err) <= 2.0 * float(AUTO_PICK_YAW_TOL_RAD)
                    )
                    or (
                        dot is not None
                        and float(dot) >= 0.7
                        and yaw_err is not None
                        and abs(yaw_err) <= 3.0 * float(AUTO_PICK_YAW_TOL_RAD)
                    )
                ):
                    print(
                        f"[AUTO_PICK] orient timeout → descend down_dot={dot} "
                        f"yaw_err={np.degrees(yaw_err):.1f}deg",
                        flush=True,
                    )
                    self._enter_phase("descend")
                elif not self._hard_stalled():
                    # Keep tipping / rolling; only abort after hard stall.
                    if not self._stall_logged:
                        self._stall_logged = True
                        print(
                            f"[AUTO_PICK] orient waiting "
                            f"down_dot={dot if dot is not None else float('nan'):.3f} "
                            f"yaw_err="
                            f"{np.degrees(yaw_err) if yaw_err is not None else float('nan'):.1f}deg",
                            flush=True,
                        )
                else:
                    self._abort_episode(
                        f"orient unreachable down_dot="
                        f"{dot if dot is not None else float('nan'):.3f}"
                    )
            return

        if self._phase == "descend":
            # Keep wrist tipped and yaw locked while going down.
            self._servo_roll()
            self._drive_to(
                self._grasp_pos,
                grip_open=True,
                pos_only=True,
                assist_wrist_flex=True,
                step_m=float(AUTO_PICK_DESCEND_STEP_M),
            )
            z_err = self._ee_z_error(self._grasp_pos)
            z_ok = z_err is not None and z_err <= float(AUTO_PICK_DESCEND_Z_TOL_M)
            z_soft = z_err is not None and z_err <= float(AUTO_PICK_DESCEND_Z_SOFT_M)
            pos_gate = self._maybe_force_or_stall(self._grasp_pos, need_vertical=False)
            # Stall abort resets phase to idle inside _maybe_force_or_stall.
            if self._phase != "descend":
                return
            # Descent timeout requires both XY and Z to satisfy the pinch tolerance.
            allow_pinch = pos_gate and z_ok
            if (not allow_pinch) and self._phase_timed_out() and pos_gate:
                z_force = float(AUTO_PICK_SOFT_TOL_M)
                if z_err is not None and float(z_err) <= z_force:
                    allow_pinch = True
                    print(
                        f"[AUTO_PICK] pinch after soft-timeout "
                        f"z_err={float(z_err):.3f}m (≤{z_force:.3f})",
                        flush=True,
                    )
                elif z_soft:
                    allow_pinch = True
            if allow_pinch:
                if not self._jaws_vertical() and (
                    self._ee_down_dot() is None
                    or float(self._ee_down_dot() or 0.0) < 0.7
                ):
                    if not self._stall_logged:
                        self._stall_logged = True
                        print(
                            f"[AUTO_PICK] refuse pinch (slanted) "
                            f"down_dot={self._ee_down_dot()}",
                            flush=True,
                        )
                    if self._hard_stalled():
                        self._abort_episode("slanted jaws")
                    return
                print(
                    f"[AUTO_PICK] pinch z_err={z_err if z_err is not None else float('nan'):.3f}m",
                    flush=True,
                )
                self._hold_left = int(AUTO_PICK_HOLD_CLOSE_STEPS)
                close_grip = self._api.get("close_gripper")
                if callable(close_grip):
                    close_grip()
                self._enter_phase("close")
                return
            if self._phase_timed_out() and not self._stall_logged:
                self._stall_logged = True
                print(
                    f"[AUTO_PICK] descend waiting for Z "
                    f"z_err={z_err if z_err is not None else float('nan'):.3f}m "
                    f"(need≤{AUTO_PICK_DESCEND_Z_TOL_M:.3f}, "
                    f"soft≤{AUTO_PICK_DESCEND_Z_SOFT_M:.3f})",
                    flush=True,
                )
            if self._hard_stalled():
                self._abort_episode(
                    f"descend hang z_err="
                    f"{z_err if z_err is not None else float('nan'):.3f}m"
                )
            return

        if self._phase == "close":
            # Freeze XYZ during pinch — chasing the target knocks the die loose.
            # Grip stays shut via space_gripper_held from the initial close_gripper().
            self._hold_left -= 1
            if self._hold_left <= 0:
                soft = self._grasp_pos.copy()
                soft[2] = float(soft[2]) + float(AUTO_PICK_SOFT_LIFT_M)
                self._target_pos = soft
                self._hold_left = int(AUTO_PICK_SOFT_LIFT_STEPS)
                self._enter_phase("soft_lift")
            return

        if self._phase == "soft_lift":
            # Creep a few cm while clamped so contact can settle before full lift.
            assert self._target_pos is not None
            self._drive_to(
                self._target_pos,
                grip_open=False,
                pos_only=True,
            )
            self._hold_left -= 1
            if self._ee_reached(self._target_pos, soft=True) or self._hold_left <= 0:
                lift = self._grasp_pos.copy()
                lift[2] = max(
                    float(lift[2]) + float(AUTO_PICK_LIFT_CLEARANCE_M),
                    self._table_z + float(AUTO_PICK_LIFT_CLEARANCE_M),
                )
                self._target_pos = lift
                self._enter_phase("lift")
            return

        if self._phase == "lift":
            assert self._target_pos is not None
            self._drive_to(
                self._target_pos,
                grip_open=False,
                pos_only=True,
            )
            if self._maybe_force_or_stall(self._target_pos, need_vertical=False):
                tx, ty = self._sync_tray_xy()
                place = np.array(
                    [
                        float(tx),
                        float(ty),
                        self._table_z + float(AUTO_PICK_TRAY_CLEARANCE_M),
                    ],
                    dtype=float,
                )
                self._target_pos = place
                self._enter_phase("to_tray")
            return

        if self._phase == "to_tray":
            assert self._target_pos is not None
            self._drive_to(
                self._target_pos,
                grip_open=False,
                pos_only=True,
                assist_wrist_flex=True,
            )
            if self._maybe_force_or_stall(self._target_pos, need_vertical=False):
                # Hover reached — creep down over the tray before opening.
                lower = self._target_pos.copy()
                lower[2] = float(self._table_z) + float(AUTO_PICK_PLACE_RELEASE_Z_M)
                self._target_pos = lower
                self._enter_phase("place_lower")
            return

        if self._phase == "place_lower":
            assert self._target_pos is not None
            self._drive_to(
                self._target_pos,
                grip_open=False,
                pos_only=True,
                assist_wrist_flex=True,
                step_m=float(AUTO_PICK_DESCEND_STEP_M),
            )
            if self._maybe_force_or_stall(self._target_pos, need_vertical=True):
                self._hold_left = int(AUTO_PICK_HOLD_OPEN_STEPS)
                open_grip = self._api.get("open_gripper")
                if callable(open_grip):
                    open_grip()
                self._enter_phase("release")
            return

        if self._phase == "release":
            assert self._target_pos is not None
            self._drive_to(self._target_pos, grip_open=True, pos_only=True)
            self._hold_left -= 1
            if self._hold_left <= 0:
                retreat = self._target_pos.copy()
                retreat[2] += 0.06
                self._target_pos = retreat
                self._enter_phase("retreat")
            return

        if self._phase == "retreat":
            assert self._target_pos is not None
            self._drive_to(self._target_pos, grip_open=True, pos_only=True)
            if self._maybe_force_or_stall(self._target_pos, need_vertical=False):
                self._report_place_result()
                self._reset_idle()
                if not self._record_done:
                    self._schedule_auto(reason="episode done")
            return

        self.cancel()
        self._schedule_auto(reason="abort")

    def _report_place_result(self) -> None:
        """Log tray success/fail; on success re-roll tray + die and arm→rest."""
        die = self._die
        if die is None:
            print("[AUTO_PICK] done (no die tracked)", flush=True)
            return
        pos = _to_np3(die.get_pos())
        if pos is None:
            print("[AUTO_PICK] PLACE FAIL die pose unavailable", flush=True)
            return
        tray_xy = self._sync_tray_xy()
        ok = die_in_tray(pos, tray_xy=tray_xy, table_z=self._table_z)
        die_id = getattr(die, "id", None) or getattr(die, "name", "?")
        if not ok:
            # Near-miss: die clearly over the tray footprint after a full place —
            # still count as success so recording is not thrown away on rim/Z jitter.
            tx, ty = float(tray_xy[0]), float(tray_xy[1])
            dxy = max(abs(float(pos[0]) - tx), abs(float(pos[1]) - ty))
            z_off = float(pos[2]) - float(self._table_z)
            if dxy <= float(TRAY_HALF_M) + 0.025 and -0.03 <= z_off <= 0.12:
                ok = True
                print(
                    f"[AUTO_PICK] PLACE near-miss → SUCCESS die={die_id} "
                    f"dxy={dxy:.3f} z_off={z_off:+.3f} (save recording)",
                    flush=True,
                )
        if ok:
            print(
                f"[AUTO_PICK] PLACE SUCCESS die={die_id} "
                f"pos={np.round(pos, 3).tolist()} tray_xy={list(tray_xy)}",
                flush=True,
            )
            # Commit this rollout BEFORE respawn so the episode is only the
            # pick→place trajectory (one success = one LeRobot episode).
            self._record_commit_success()
            self._reroll_tray()
            x, y, quat = teleport_die(die, table_z=self._table_z, rng=_DIE_RESPAWN_RNG)
            reset_arm = self._api.get("reset_arm_home")
            if callable(reset_arm):
                reset_arm()
            again = (
                "auto continues"
                if self._auto_loop and not self._record_done
                else (
                    "recording finished"
                    if self._record_done
                    else f"press {AUTO_PICK_KEY_NAME} again"
                )
            )
            print(
                f"[AUTO_PICK] respawn die={die_id} "
                f"xy=[{x:.3f},{y:.3f}] quat={np.round(quat, 3).tolist()} "
                f"+ arm→rest ({again})",
                flush=True,
            )
            return
        self._record_discard_rollout(reason="place fail")
        tx, ty = tray_xy
        half = float(TRAY_SUCCESS_HALF_M)
        dx = abs(float(pos[0]) - tx)
        dy = abs(float(pos[1]) - ty)
        print(
            f"[AUTO_PICK] PLACE FAIL die={die_id} "
            f"pos={np.round(pos, 3).tolist()} "
            f"dxy=[{dx:.3f},{dy:.3f}] (need≤{half:.3f}) "
            f"z_off={float(pos[2]) - self._table_z:+.3f}m "
            f"(no respawn; press {AUTO_PICK_KEY_NAME} / Z)",
            flush=True,
        )


