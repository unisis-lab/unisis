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
import time
from pathlib import Path
from typing import Any

import numpy as np

from .protocol import (
    SO101_JOINT_NAMES,
    gripper_rad_to_normalized_0_100,
)
from .sim2real_client import So101JointLimits

logger = logging.getLogger(__name__)

DEFAULT_LOCAL_ID = "wt_follower_arm"
DEFAULT_LOCAL_HZ = 30.0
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
    """Build sim clamp limits from Feetech calibration ranges (tick → approx deg)."""
    # STS3215: 0..4095 ticks ≈ 0..360 deg; with homing, use calibrated min/max spans.
    # Lerobot DEGREES mode maps range_min/max ticks to joint degrees via bus internals.
    # For sim clamp we use a generous ±π envelope; precise clamp happens on the bus.
    arm_lo = np.full(5, -math.pi, dtype=float)
    arm_hi = np.full(5, math.pi, dtype=float)
    return So101JointLimits(
        arm="follower",
        arm_rad_lo=arm_lo,
        arm_rad_hi=arm_hi,
        grip_lo=0.0,
        grip_hi=100.0,
        raw_native={},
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
            arm = np.asarray(arm_rad, dtype=float).reshape(5)
            return arm.copy(), float(grip_rad)
        return self.limits.clamp_sim_q(
            arm_rad,
            grip_rad,
            closed_rad=self.closed_rad,
            open_rad=self.open_rad,
        )

    def enable(self) -> dict[str, Any] | None:
        self.refresh_limits()
        try:
            from lerobot.motors import Motor, MotorNormMode
            from lerobot.motors.feetech import FeetechMotorsBus

            if self._calibration is None:
                self._calibration = _load_motor_calibration(self.robot_id)

            if self._bus is not None:
                try:
                    self._bus.disconnect(disable_torque=False)
                except Exception:  # noqa: BLE001
                    pass
                self._bus = None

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
            bus.connect(True)
            # Apply calibration to motors if bus reports mismatch.
            try:
                if not bus.is_calibrated:
                    bus.write_calibration(self._calibration)
            except Exception as exc:  # noqa: BLE001
                logger.warning("local feetech write_calibration: %s", exc)
            bus.configure_motors()
            bus.enable_torque()

            pos = bus.sync_read("Present_Position", num_retry=8)
            arm_deg = [float(pos[n]) for n in _ARM_NAMES]
            grip_n = float(pos["gripper"])
            from .protocol import normalized_0_100_to_gripper_rad

            grip_rad = normalized_0_100_to_gripper_rad(
                grip_n, closed_rad=self.closed_rad, open_rad=self.open_rad
            )
            self._init_q = (
                [math.radians(v) for v in arm_deg],
                float(grip_rad),
            )
            self._bus = bus
            self._enabled = True
            self.client.session = "local"
            self._last_error = None
            return {"enabled": True, "port": self.port, "id": self.robot_id}
        except Exception as exc:  # noqa: BLE001
            self._enabled = False
            self.client.session = None
            self._last_error = f"{type(exc).__name__}: {exc}"
            self._bus = None
            return None

    def maybe_send(
        self,
        arm_rad: Any,
        grip_rad: float,
        *,
        now_mono: float,
        force: bool = False,
        _rearmed: bool = False,
    ) -> bool:
        period = 1.0 / max(self.hz, 1.0)
        if not force and (now_mono - self._last_send_mono) < period:
            return False
        if not self._enabled or self._bus is None:
            if self.enable() is None:
                self._last_send_mono = now_mono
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
            self._bus.sync_write("Goal_Position", goals, num_retry=5)
            self.client.sequence += 1
            self._last_send_mono = now_mono
            self._last_error = None
            return True
        except Exception as exc:  # noqa: BLE001
            self._last_error = f"{type(exc).__name__}: {exc}"
            if not _rearmed:
                self._enabled = False
                try:
                    if self._bus is not None:
                        self._bus.disconnect(disable_torque=False)
                except Exception:  # noqa: BLE001
                    pass
                self._bus = None
                if self.enable() is not None:
                    return self.maybe_send(
                        arm_rad,
                        grip_rad,
                        now_mono=now_mono,
                        force=True,
                        _rearmed=True,
                    )
            return False

    def stop(self, *, disable: bool = False) -> None:
        if self._bus is None and not self._enabled:
            return
        try:
            if self._bus is not None:
                self._bus.disconnect(disable_torque=bool(disable))
        except Exception as exc:  # noqa: BLE001
            self._last_error = f"{type(exc).__name__}: {exc}"
        self._bus = None
        self._enabled = False
        self.client.session = None
