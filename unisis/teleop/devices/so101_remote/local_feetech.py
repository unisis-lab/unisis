"""Drive a USB-attached SO101 follower from sim joint commands (no HTTP sim2real).

Enabled when ``SO101_LOCAL_PORT`` is set (e.g. ``/dev/tty.usbmodem...``).
Uses the same calibration files as ``lerobot-teleoperate`` under
``~/.cache/huggingface/lerobot/calibration/robots/so_follower/<id>.json``.
"""
from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from .protocol import (
    SO101_JOINT_NAMES,
    gripper_rad_to_normalized_0_100,
    validate_sim_q,
)
from .sim2real_client import So101JointLimits

logger = logging.getLogger(__name__)

DEFAULT_LOCAL_ID = "wt_follower_arm"
DEFAULT_LOCAL_HZ = 30.0
# Slew-rate cap (degrees per USB packet) so a +/-pi unwrap cannot slam the wrist stop.
WRIST_ROLL_MAX_STEP_DEG = 6.0
ARM_JOINT_MAX_STEP_DEG = 12.0
GRIPPER_MAX_STEP_PCT = 15.0
_ARM_NAMES = list(SO101_JOINT_NAMES[:5])


def _calibration_path(robot_id: str) -> Path:
    return (
        Path.home()
        / ".cache"
        / "huggingface"
        / "lerobot"
        / "calibration"
        / "robots"
        / "so_follower"
        / f"{robot_id}.json"
    )


def _load_motor_calibration(robot_id: str) -> dict[str, Any]:
    from lerobot.motors import MotorCalibration

    path = _calibration_path(robot_id)
    if not path.is_file():
        # Fall back to so101_follower path used by older calibrate runs.
        alt = (
            Path.home()
            / ".cache"
            / "huggingface"
            / "lerobot"
            / "calibration"
            / "robots"
            / "so101_follower"
            / f"{robot_id}.json"
        )
        path = alt if alt.is_file() else path
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing SO101 calibration for id={robot_id!r}. "
            f"Expected { _calibration_path(robot_id) }. "
            "Run lerobot-calibrate for the follower first."
        )
    raw = json.loads(path.read_text())
    out: dict[str, Any] = {}
    for name, cfg in raw.items():
        out[name] = MotorCalibration(
            id=int(cfg["id"]),
            drive_mode=int(cfg.get("drive_mode", 0)),
            homing_offset=int(cfg["homing_offset"]),
            range_min=int(cfg["range_min"]),
            range_max=int(cfg["range_max"]),
        )
    return out


def _limits_from_calibration(
    calibration: dict[str, Any],
    *,
    closed_rad: float,
    open_rad: float,
) -> So101JointLimits:
    """Build sim clamp limits from Feetech calibration ranges (tick -> rad)."""
    del closed_rad, open_rad
    arm_lo = np.full(5, -math.pi, dtype=float)
    arm_hi = np.full(5, math.pi, dtype=float)
    raw_native: dict[str, list[float]] = {}
    ticks_to_rad = (2.0 * math.pi) / 4095.0
    if isinstance(calibration, dict):
        for i, name in enumerate(_ARM_NAMES):
            entry = calibration.get(name)
            if entry is None:
                continue
            r_min = int(entry["range_min"] if isinstance(entry, dict) else getattr(entry, "range_min", 0))
            r_max = int(entry["range_max"] if isinstance(entry, dict) else getattr(entry, "range_max", 0))
            if r_max > r_min:
                half_span = min(math.pi, ((r_max - r_min) / 2.0) * ticks_to_rad)
                arm_lo[i] = -half_span
                arm_hi[i] = half_span
                deg_span = math.degrees(half_span)
                raw_native[name] = [-deg_span, deg_span]
    return So101JointLimits(
        arm="follower",
        arm_rad_lo=arm_lo,
        arm_rad_hi=arm_hi,
        grip_lo=0.0,
        grip_hi=100.0,
        raw_native=raw_native,
    )


class _LocalClientInfo:
    """Duck-type bits that demo status logs expect from Sim2RealClient."""

    def __init__(self, port: str) -> None:
        self.url = f"local://{port}"
        self.sequence = 0
        self.session = "local"


class So101LocalFeetechDriver:
    """Sim→USB follower; same surface as ``So101Sim2RealDriver`` for the demos."""

    def __init__(
        self,
        *,
        port: str,
        robot_id: str,
        closed_rad: float,
        open_rad: float,
        hz: float = DEFAULT_LOCAL_HZ,
    ) -> None:
        self.port = str(port)
        self.robot_id = str(robot_id)
        self.closed_rad = float(closed_rad)
        self.open_rad = float(open_rad)
        self.arm = "follower"
        self.hz = float(hz)
        self.client = _LocalClientInfo(self.port)
        self._last_send_mono = 0.0
        self._enabled = False
        self._last_error: str | None = None
        self._init_q: tuple[list[float], float] | None = None
        self.limits: So101JointLimits | None = None
        self._bus: Any = None
        self._calibration: dict[str, Any] | None = None
        self._last_wrist_deg: float | None = None
        self._last_arm_deg: dict[str, float] = {}
        self._last_grip_pct: float | None = None

    @classmethod
    def from_env(
        cls,
        *,
        closed_rad: float,
        open_rad: float,
    ) -> So101LocalFeetechDriver | None:
        port = (os.environ.get("SO101_LOCAL_PORT") or "").strip()
        if not port:
            return None
        # Prefer local USB over HTTP remote when both are set.
        robot_id = (
            os.environ.get("SO101_LOCAL_ID") or DEFAULT_LOCAL_ID
        ).strip() or DEFAULT_LOCAL_ID
        hz = float(os.environ.get("SO101_LOCAL_HZ") or DEFAULT_LOCAL_HZ)
        return cls(
            port=port,
            robot_id=robot_id,
            closed_rad=closed_rad,
            open_rad=open_rad,
            hz=hz,
        )

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def init_q(self) -> tuple[list[float], float] | None:
        return self._init_q

    def refresh_limits(self) -> So101JointLimits | None:
        try:
            if self._calibration is None:
                self._calibration = _load_motor_calibration(self.robot_id)
            self.limits = _limits_from_calibration(
                self._calibration,
                closed_rad=self.closed_rad,
                open_rad=self.open_rad,
            )
            self._last_error = None
            return self.limits
        except Exception as exc:  # noqa: BLE001
            self._last_error = f"{type(exc).__name__}: {exc}"
            return None

    def clamp_sim_q(self, arm_rad: Any, grip_rad: float) -> tuple[np.ndarray, float]:
        if self.limits is None:
            return validate_sim_q(arm_rad, grip_rad)
        return self.limits.clamp_sim_q(
            arm_rad,
            grip_rad,
            closed_rad=self.closed_rad,
            open_rad=self.open_rad,
        )

    def enable(self) -> dict[str, Any] | None:
        self.stop(disable=True)
        if self._bus is not None:
            return None
        self._init_q = None
        if self.refresh_limits() is None:
            return None
        try:
            from lerobot.motors import Motor, MotorNormMode
            from lerobot.motors.feetech import FeetechMotorsBus

            motors = {
                "shoulder_pan": Motor(1, "sts3215", MotorNormMode.DEGREES),
                "shoulder_lift": Motor(2, "sts3215", MotorNormMode.DEGREES),
                "elbow_flex": Motor(3, "sts3215", MotorNormMode.DEGREES),
                "wrist_flex": Motor(4, "sts3215", MotorNormMode.DEGREES),
                "wrist_roll": Motor(5, "sts3215", MotorNormMode.DEGREES),
                "gripper": Motor(6, "sts3215", MotorNormMode.RANGE_0_100),
            }
            bus = FeetechMotorsBus(
                port=self.port,
                motors=motors,
                calibration=self._calibration,
            )
            self._bus = bus
            bus.connect(True)
            bus.disable_torque()
            if not bus.is_calibrated:
                bus.write_calibration(self._calibration)
                if not bus.is_calibrated:
                    raise RuntimeError("SO101 calibration verification failed")
            bus.configure_motors()

            pos = bus.sync_read("Present_Position", num_retry=8)
            arm_deg = [float(pos[n]) for n in _ARM_NAMES]
            grip_n = float(pos["gripper"])
            if not np.isfinite(arm_deg + [grip_n]).all():
                raise ValueError("SO101 initial joint positions must be finite")
            from .protocol import normalized_0_100_to_gripper_rad

            grip_rad = normalized_0_100_to_gripper_rad(
                grip_n, closed_rad=self.closed_rad, open_rad=self.open_rad
            )
            self._init_q = (
                [math.radians(v) for v in arm_deg],
                float(grip_rad),
            )
            self._last_wrist_deg = float(arm_deg[4])
            self._last_arm_deg = {name: float(val) for name, val in zip(_ARM_NAMES[:4], arm_deg[:4])}
            self._last_grip_pct = float(grip_n)
            bus.enable_torque()
            self._enabled = True
            self.client.session = "local"
            self._last_error = None
            return {"enabled": True, "port": self.port, "id": self.robot_id}
        except Exception as exc:  # noqa: BLE001
            self._last_error = f"{type(exc).__name__}: {exc}"
            self.stop(disable=True)
            return None

    def maybe_send(
        self,
        arm_rad: Any,
        grip_rad: float,
        *,
        now_mono: float,
        force: bool = False,
    ) -> bool:
        period = 1.0 / max(self.hz, 1.0)
        if not force and (now_mono - self._last_send_mono) < period:
            return False
        if not self._enabled or self._bus is None:
            return False
        try:
            arm_c, grip_c = self.clamp_sim_q(arm_rad, grip_rad)
            goals = {
                name: float(math.degrees(float(arm_c[i])))
                for i, name in enumerate(_ARM_NAMES)
            }
            goals["gripper"] = float(
                gripper_rad_to_normalized_0_100(
                    float(grip_c),
                    closed_rad=self.closed_rad,
                    open_rad=self.open_rad,
                )
            )
            for name in _ARM_NAMES[:4]:
                val = float(goals[name])
                prev_arm = self._last_arm_deg.get(name)
                if prev_arm is not None and math.isfinite(prev_arm):
                    val = float(prev_arm) + max(
                        -ARM_JOINT_MAX_STEP_DEG,
                        min(ARM_JOINT_MAX_STEP_DEG, val - float(prev_arm)),
                    )
                    goals[name] = val
                self._last_arm_deg[name] = val
            grip_pct = float(goals["gripper"])
            if self._last_grip_pct is not None and math.isfinite(self._last_grip_pct):
                grip_pct = float(self._last_grip_pct) + max(
                    -GRIPPER_MAX_STEP_PCT,
                    min(GRIPPER_MAX_STEP_PCT, grip_pct - float(self._last_grip_pct)),
                )
                goals["gripper"] = grip_pct
            self._last_grip_pct = grip_pct
            wrist = float(goals["wrist_roll"])
            prev = self._last_wrist_deg
            if prev is not None and math.isfinite(prev):
                wrist = float(prev) + max(
                    -WRIST_ROLL_MAX_STEP_DEG,
                    min(WRIST_ROLL_MAX_STEP_DEG, wrist - float(prev)),
                )
                goals["wrist_roll"] = wrist
            self._last_wrist_deg = wrist
            self._bus.sync_write("Goal_Position", goals, num_retry=5)
            self.client.sequence += 1
            self._last_send_mono = now_mono
            self._last_error = None
            return True
        except Exception as exc:  # noqa: BLE001
            self._last_error = f"{type(exc).__name__}: {exc}"
            if self._bus is not None:
                try:
                    self._bus.disable_torque()
                except Exception as torque_exc:  # noqa: BLE001
                    logger.error("SO101 emergency torque disable failed: %s", torque_exc)
            self._enabled = False
            self.client.session = None
            logger.error("SO101 target failed; explicit enable required: %s", exc)
            return False

    def read_present(self) -> dict[str, float] | None:
        """Read present joint positions (arm deg, gripper 0-100) without auto-enabling."""
        if not self._enabled or self._bus is None:
            return None
        try:
            pos = self._bus.sync_read("Present_Position", num_retry=4)
            return {name: float(pos[name]) for name in (*_ARM_NAMES, "gripper")}
        except Exception as exc:  # noqa: BLE001
            self._last_error = f"{type(exc).__name__}: {exc}"
            return None

    def set_torque(self, enabled: bool) -> bool:
        """Toggle bus torque; disabling torque is always permitted when bus exists."""
        if self._bus is None or (enabled and not self._enabled):
            return False
        try:
            if enabled:
                self._bus.enable_torque()
            else:
                self._bus.disable_torque()
            self._last_error = None
            return True
        except Exception as exc:  # noqa: BLE001
            self._last_error = f"{type(exc).__name__}: {exc}"
            return False

    def stop(self, *, disable: bool = False) -> None:
        self._enabled = False
        self._last_wrist_deg = None
        self._last_arm_deg.clear()
        self._last_grip_pct = None
        self.client.session = None
        if self._bus is None:
            return
        try:
            if self._bus.is_connected:
                self._bus.disconnect(disable_torque=bool(disable))
        except Exception as exc:  # noqa: BLE001
            self._last_error = f"{self._last_error or ''}; cleanup: {type(exc).__name__}: {exc}"
            logger.error("SO101 cleanup failed; retaining bus for retry: %s", exc)
            return
        self._bus = None
