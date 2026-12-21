"""SO101 remote joint protocol (aligned with robo-server follower state JSON).

The documented HTTP service on the robot PC exposes GET /state and GET /events
for *observation* (real → sim). This module builds the same ``state`` / ``joints``
payload so a sim keyboard teleop can publish commanded poses for a remote
consumer (UDP command bridge / future POST /command) to drive the follower.
"""
from __future__ import annotations

import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np

SO101_JOINT_NAMES: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

# Match LeRobot SO101 with use_degrees=True (see robo-server README).
ARM_UNIT = "deg"
GRIPPER_UNIT = "normalized_0_100"

DEFAULT_ROBOT_ID = "d6012_follower_arm"
DEFAULT_CMD_UDP_PORT = 9871
DEFAULT_STALE_AFTER_S = 1.0


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return float(default)
    return float(raw)


def validate_sim_q(arm_rad: Any, grip_rad: float) -> tuple[np.ndarray, float]:
    arm = np.asarray(arm_rad, dtype=float)
    grip = float(grip_rad)
    if arm.shape != (5,) or not np.isfinite(arm).all() or not np.isfinite(grip):
        raise ValueError("SO101 targets require five finite arm values and a finite gripper value")
    return arm.copy(), grip


def gripper_rad_to_normalized_0_100(
    grip_rad: float,
    *,
    closed_rad: float,
    open_rad: float,
) -> float:
    span = float(open_rad) - float(closed_rad)
    if abs(span) < 1e-9:
        return 0.0
    t = (float(grip_rad) - float(closed_rad)) / span
    return float(np.clip(100.0 * t, 0.0, 100.0))


def normalized_0_100_to_gripper_rad(
    norm: float,
    *,
    closed_rad: float,
    open_rad: float,
) -> float:
    t = float(np.clip(norm, 0.0, 100.0)) / 100.0
    return float(closed_rad + t * (float(open_rad) - float(closed_rad)))


@dataclass
class So101RemoteCommandPublisher:
    """Non-blocking UDP publisher of protocol-aligned joint state packets."""

    host: str
    port: int = DEFAULT_CMD_UDP_PORT
    robot_id: str = DEFAULT_ROBOT_ID
    source: str = "unisis-so101-sim"
    closed_rad: float = -0.174533
    open_rad: float = 1.74533
    _sock: Any = field(default=None, repr=False)
    _session_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    _sequence: int = 0
    _prev_positions: dict[str, float] | None = None
    _prev_t_ns: int | None = None
    _source_pid: int = field(default_factory=os.getpid)

    @classmethod
    def from_env(
        cls,
        *,
        closed_rad: float,
        open_rad: float,
    ) -> So101RemoteCommandPublisher | None:
        """Enable when ``SO101_CMD_HOST`` is set (optional ``SO101_CMD_PORT`` / ``SO101_CMD_ROBOT_ID``)."""
        host = (os.environ.get("SO101_CMD_HOST") or "").strip()
        if not host:
            return None
        port = int(os.environ.get("SO101_CMD_PORT") or DEFAULT_CMD_UDP_PORT)
        robot_id = (os.environ.get("SO101_CMD_ROBOT_ID") or DEFAULT_ROBOT_ID).strip()
        return cls(
            host=host,
            port=port,
            robot_id=robot_id,
            closed_rad=float(closed_rad),
            open_rad=float(open_rad),
        )

    def open(self) -> None:
        import socket

        if self._sock is not None:
            return
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setblocking(False)
        self._sock = sock

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                return
            finally:
                self._sock = None

    def build_state(
        self,
        arm_rad: np.ndarray | list[float],
        grip_rad: float,
        *,
        now_ns: int | None = None,
    ) -> dict[str, Any]:
        arm, grip_rad = validate_sim_q(arm_rad, grip_rad)
        now_ns = int(time.time_ns() if now_ns is None else now_ns)
        mono_ns = int(time.monotonic_ns())

        positions_native: dict[str, float] = {}
        for index, name in enumerate(SO101_JOINT_NAMES[:5]):
            positions_native[name] = float(np.rad2deg(arm[index]))
        positions_native["gripper"] = gripper_rad_to_normalized_0_100(
            float(grip_rad),
            closed_rad=self.closed_rad,
            open_rad=self.open_rad,
        )

        dt_s: float | None = None
        if self._prev_t_ns is not None:
            dt_s = max((now_ns - self._prev_t_ns) * 1e-9, 1e-6)

        joints: dict[str, Any] = {}
        for name in SO101_JOINT_NAMES:
            native = float(positions_native[name])
            if name == "gripper":
                unit = GRIPPER_UNIT
                position_rad = None
            else:
                unit = ARM_UNIT
                position_rad = float(np.deg2rad(native))

            vel = None
            vel_unit = None
            if (
                self._prev_positions is not None
                and dt_s is not None
                and name in self._prev_positions
            ):
                vel = (native - float(self._prev_positions[name])) / dt_s
                vel_unit = f"{unit}/s"

            joints[name] = {
                "position": native,
                "unit": unit,
                "position_rad": position_rad,
                "velocity_estimate": vel,
                "velocity_estimate_unit": vel_unit,
            }

        self._prev_positions = positions_native
        self._prev_t_ns = now_ns
        self._sequence += 1

        return {
            "robot_id": self.robot_id,
            "session_id": self._session_id,
            "sequence": int(self._sequence),
            "source_pid": int(self._source_pid),
            "timestamp_unix_ns": now_ns,
            "source_monotonic_ns": mono_ns,
            "source": self.source,
            "joints": joints,
            "unavailable": [
                "current",
                "temperature",
                "voltage",
                "torque",
                "enabled",
                "ee_pose",
            ],
        }

    def build_envelope(self, state: dict[str, Any], *, age_seconds: float = 0.0) -> dict[str, Any]:
        """Top-level GET /state style envelope (status always live for commanded publish)."""
        return {
            "status": "live",
            "age_seconds": float(age_seconds),
            "state": state,
        }

    def publish(
        self,
        arm_rad: np.ndarray | list[float],
        grip_rad: float,
    ) -> dict[str, Any] | None:
        """Build + UDP-send one state packet. Returns state dict, or None if send skipped."""
        import json

        self.open()
        state = self.build_state(arm_rad, grip_rad)
        payload = json.dumps(state, separators=(",", ":")).encode("utf-8")
        try:
            assert self._sock is not None
            self._sock.sendto(payload, (self.host, int(self.port)))
        except BlockingIOError:
            pass
        except OSError:
            # Non-fatal: teleop must continue if remote is down (do not terminate when the service is unavailable).
            pass
        return state

    def to_lerobot_action(self, state: dict[str, Any]) -> dict[str, float]:
        """Map protocol state joints → LeRobot ``send_action`` dict (``*.pos``)."""
        joints = state.get("joints") or {}
        action: dict[str, float] = {}
        for name in SO101_JOINT_NAMES:
            entry = joints.get(name) or {}
            action[f"{name}.pos"] = float(entry["position"])
        return action
