"""SO101 remote observation client: robot-PC HTTP/SSE → sim joint command.

Reads the documented robo-server envelope ``GET /state`` (or ``/events``) and
maps ``joints`` into Unisis SO101 radians (arm + gripper).
"""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .protocol import (
    DEFAULT_ROBOT_ID,
    DEFAULT_STALE_AFTER_S,
    SO101_JOINT_NAMES,
    normalized_0_100_to_gripper_rad,
)

DEFAULT_STATE_HZ = 30.0
DEFAULT_HTTP_TIMEOUT_S = 0.8


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return float(default)
    return float(raw)


def joints_to_sim_q(
    joints: dict[str, Any],
    *,
    closed_rad: float,
    open_rad: float,
) -> tuple[np.ndarray, float] | None:
    """Map protocol ``joints`` → (arm_rad[5], grip_rad). None if incomplete."""
    if not isinstance(joints, dict):
        return None
    arm: list[float] = []
    for name in SO101_JOINT_NAMES[:5]:
        entry = joints.get(name)
        if not isinstance(entry, dict):
            return None
        rad = entry.get("position_rad")
        if rad is not None:
            arm.append(float(rad))
            continue
        if entry.get("position") is None:
            return None
        unit = str(entry.get("unit") or "deg").lower()
        pos = float(entry["position"])
        if unit in ("rad", "radian", "radians"):
            arm.append(pos)
        else:
            arm.append(float(np.deg2rad(pos)))
    grip_entry = joints.get("gripper")
    if not isinstance(grip_entry, dict) or grip_entry.get("position") is None:
        return None
    grip_pos = float(grip_entry["position"])
    grip_unit = str(grip_entry.get("unit") or "normalized_0_100").lower()
    if "rad" in grip_unit:
        grip_rad = grip_pos
    else:
        grip_rad = normalized_0_100_to_gripper_rad(
            grip_pos, closed_rad=closed_rad, open_rad=open_rad
        )
    arm_arr = np.asarray(arm, dtype=float).reshape(5)
    if not np.isfinite(arm_arr).all() or not np.isfinite(grip_rad):
        return None
    return arm_arr, float(grip_rad)


def _actual_flat_to_sim_q(
    actual: dict[str, Any],
    *,
    closed_rad: float,
    open_rad: float,
    preferred_arm: str = "follower",
    unit: str = "deg",
) -> tuple[np.ndarray, float] | None:
    """Parse sim2real.py ``actual`` (deg or rad + gripper 0–100) → sim radians."""
    if not isinstance(actual, dict) or not actual:
        return None
    arm_key = preferred_arm if preferred_arm in actual else next(iter(actual.keys()))
    joints = actual.get(arm_key)
    if not isinstance(joints, dict):
        return None
    in_rad = str(unit or "deg").strip().lower() in ("rad", "radian", "radians")
    arm: list[float] = []
    for name in SO101_JOINT_NAMES[:5]:
        if name not in joints:
            return None
        val = float(joints[name])
        arm.append(val if in_rad else float(np.deg2rad(val)))
    if "gripper" not in joints:
        return None
    grip_rad = normalized_0_100_to_gripper_rad(
        float(joints["gripper"]), closed_rad=closed_rad, open_rad=open_rad
    )
    arm_arr = np.asarray(arm, dtype=float).reshape(5)
    if not np.isfinite(arm_arr).all() or not np.isfinite(grip_rad):
        return None
    return arm_arr, float(grip_rad)


def envelope_to_sim_q(
    envelope: dict[str, Any] | None,
    *,
    closed_rad: float,
    open_rad: float,
    robot_id: str | None = None,
    accept_stale: bool = False,
    stale_after_s: float = DEFAULT_STALE_AFTER_S,
) -> tuple[np.ndarray, float] | None:
    """Extract sim q from GET /state envelope. Ignores waiting/stale unless allowed."""
    if not isinstance(envelope, dict):
        return None
    status = str(envelope.get("status") or "")
    if status == "waiting":
        return None
    if status == "stale" and not accept_stale:
        return None
    if status not in ("live", "stale"):
        # Tolerate missing status if state present (legacy) or sim2real ``actual``.
        if envelope.get("state") is None and envelope.get("actual") is None:
            return None
    state = envelope.get("state")
    if isinstance(state, dict):
        if robot_id:
            rid = str(state.get("robot_id") or "")
            if rid and rid != robot_id:
                return None
        joints = state.get("joints")
        if isinstance(joints, dict):
            parsed = joints_to_sim_q(joints, closed_rad=closed_rad, open_rad=open_rad)
            if parsed is not None:
                return parsed
    # sim2real.py GET /state /enable: flat ``actual[arm][joint]`` in deg / 0–100.
    actual = envelope.get("actual")
    if isinstance(actual, dict):
        preferred = "follower"
        if robot_id and "leader" in str(robot_id).lower():
            preferred = "leader"
        return _actual_flat_to_sim_q(
            actual,
            closed_rad=closed_rad,
            open_rad=open_rad,
            preferred_arm=preferred,
            unit=str(envelope.get("unit") or "deg"),
        )
    return None


def fetch_state_envelope(base_url: str, *, timeout_s: float = DEFAULT_HTTP_TIMEOUT_S) -> dict[str, Any]:
    """GET ``{base}/state`` and return parsed JSON envelope."""
    root = base_url.rstrip("/")
    url = root if root.endswith("/state") else f"{root}/state"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
        raw = resp.read()
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("state response is not a JSON object")
    return payload


@dataclass
class So101RemoteStateClient:
    """Background poller for robot-PC follower ``/state``."""

    base_url: str
    closed_rad: float
    open_rad: float
    robot_id: str = DEFAULT_ROBOT_ID
    hz: float = DEFAULT_STATE_HZ
    timeout_s: float = DEFAULT_HTTP_TIMEOUT_S
    accept_stale: bool = False
    stale_after_s: float = DEFAULT_STALE_AFTER_S
    _stop: threading.Event = field(default_factory=threading.Event, repr=False)
    _thread: threading.Thread | None = field(default=None, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _envelope: dict[str, Any] | None = field(default=None, repr=False)
    _sim_q: tuple[np.ndarray, float] | None = field(default=None, repr=False)
    _last_error: str | None = field(default=None, repr=False)
    _last_ok_mono: float | None = field(default=None, repr=False)

    @classmethod
    def from_env(
        cls,
        *,
        closed_rad: float,
        open_rad: float,
    ) -> So101RemoteStateClient | None:
        """Enable when ``SO101_STATE_URL`` is set (e.g. ``http://<robot-pc-lan-ip>:9870``)."""
        url = (os.environ.get("SO101_STATE_URL") or "").strip()
        if not url:
            return None
        robot_id = (os.environ.get("SO101_STATE_ROBOT_ID") or DEFAULT_ROBOT_ID).strip()
        hz = _env_float("SO101_STATE_HZ", DEFAULT_STATE_HZ)
        timeout_s = _env_float("SO101_STATE_TIMEOUT_S", DEFAULT_HTTP_TIMEOUT_S)
        accept_stale = (os.environ.get("SO101_STATE_ACCEPT_STALE") or "").strip() in (
            "1",
            "true",
            "True",
            "yes",
        )
        return cls(
            base_url=url,
            closed_rad=float(closed_rad),
            open_rad=float(open_rad),
            robot_id=robot_id,
            hz=float(hz),
            timeout_s=float(timeout_s),
            accept_stale=bool(accept_stale),
        )

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="so101-state", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self._thread = None

    def _loop(self) -> None:
        period = 1.0 / max(float(self.hz), 1.0)
        while not self._stop.is_set():
            t0 = time.monotonic()
            try:
                envelope = fetch_state_envelope(self.base_url, timeout_s=self.timeout_s)
                q = envelope_to_sim_q(
                    envelope,
                    closed_rad=self.closed_rad,
                    open_rad=self.open_rad,
                    robot_id=self.robot_id,
                    accept_stale=self.accept_stale,
                )
                with self._lock:
                    self._envelope = envelope
                    self._sim_q = q
                    self._last_error = None
                    self._last_ok_mono = time.monotonic()
            except Exception as exc:  # noqa: BLE001 — keep teleop alive
                with self._lock:
                    self._last_error = f"{type(exc).__name__}: {exc}"
            elapsed = time.monotonic() - t0
            self._stop.wait(max(0.0, period - elapsed))

    def latest_envelope(self) -> dict[str, Any] | None:
        with self._lock:
            return None if self._envelope is None else dict(self._envelope)

    def latest_sim_q(self) -> tuple[np.ndarray, float] | None:
        with self._lock:
            if self._sim_q is None:
                return None
            if (
                not self.accept_stale
                and self._last_ok_mono is not None
                and (time.monotonic() - self._last_ok_mono) > float(self.stale_after_s)
            ):
                return None
            arm, grip = self._sim_q
            return np.asarray(arm, dtype=float).copy(), float(grip)

    def latest_status(self) -> str:
        with self._lock:
            if self._envelope is None:
                return "waiting"
            return str(self._envelope.get("status") or "waiting")

    def latest_error(self) -> str | None:
        with self._lock:
            return self._last_error

    def poll_once(self) -> tuple[np.ndarray, float] | None:
        """Synchronous one-shot fetch (for tests / diagnostics)."""
        envelope = fetch_state_envelope(self.base_url, timeout_s=self.timeout_s)
        q = envelope_to_sim_q(
            envelope,
            closed_rad=self.closed_rad,
            open_rad=self.open_rad,
            robot_id=self.robot_id,
            accept_stale=self.accept_stale,
        )
        with self._lock:
            self._envelope = envelope
            self._sim_q = q
            self._last_error = None
            self._last_ok_mono = time.monotonic()
        return q


# Silence unused import warning for DEFAULT_STALE_AFTER_S documentation linkage.
_ = DEFAULT_STALE_AFTER_S
