"""HTTP client for robo-server ``sim2real.py`` (sim → real joint targets).

Mirrors the upstream ``sim2real_client.py`` API used on the robot PC.
"""
from __future__ import annotations

import json
import math
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .protocol import (
    SO101_JOINT_NAMES,
    gripper_rad_to_normalized_0_100,
    normalized_0_100_to_gripper_rad,
)

DEFAULT_SIM2REAL_ARM = "follower"
DEFAULT_SIM2REAL_HZ = 30.0
DEFAULT_HTTP_TIMEOUT_S = 2.0
# Keep commanded values a hair inside reported [min, max] to avoid edge rejects.
_LIMIT_EDGE_EPS = 1e-4


@dataclass
class So101JointLimits:
    """Per-session joint limits from GET /state ``limits[arm]`` (not hardcoded).

    Arm joints are stored in **radians** for sim clamping; gripper in **0–100**.
    Raw server native units kept in ``raw_native`` for /target checks.
    """

    arm: str
    arm_rad_lo: np.ndarray  # shape (5,)
    arm_rad_hi: np.ndarray  # shape (5,)
    grip_lo: float  # normalized 0–100
    grip_hi: float
    raw_native: dict[str, tuple[float, float]] = field(default_factory=dict)

    @classmethod
    def from_state(
        cls,
        state: dict[str, Any],
        *,
        arm: str = DEFAULT_SIM2REAL_ARM,
    ) -> So101JointLimits | None:
        """Parse ``limits`` from a sim2real /state (or /enable) JSON body."""
        block = state.get("limits")
        if not isinstance(block, dict) or not block:
            return None
        preferred = arm if arm in block else next(iter(block.keys()))
        joints = block.get(preferred)
        if not isinstance(joints, dict):
            return None
        # Arm joints: server ``unit`` is deg (documented); tolerate rad if tagged.
        unit = str(state.get("unit") or "deg").lower()
        arm_as_deg = "rad" not in unit

        lo_rad: list[float] = []
        hi_rad: list[float] = []
        raw: dict[str, tuple[float, float]] = {}
        for name in SO101_JOINT_NAMES[:5]:
            pair = _as_min_max(joints.get(name))
            if pair is None:
                return None
            lo_n, hi_n = pair
            raw[name] = (lo_n, hi_n)
            if arm_as_deg:
                lo_rad.append(math.radians(lo_n))
                hi_rad.append(math.radians(hi_n))
            else:
                lo_rad.append(lo_n)
                hi_rad.append(hi_n)

        grip_pair = _as_min_max(joints.get("gripper"))
        if grip_pair is None:
            return None
        raw["gripper"] = grip_pair
        return cls(
            arm=str(preferred),
            arm_rad_lo=np.asarray(lo_rad, dtype=float).reshape(5),
            arm_rad_hi=np.asarray(hi_rad, dtype=float).reshape(5),
            grip_lo=float(grip_pair[0]),
            grip_hi=float(grip_pair[1]),
            raw_native=raw,
        )

    def clamp_sim_q(
        self,
        arm_rad: Any,
        grip_rad: float,
        *,
        closed_rad: float,
        open_rad: float,
    ) -> tuple[np.ndarray, float]:
        """Clamp sim arm radians + gripper joint to server limits."""
        arm = np.asarray(arm_rad, dtype=float).reshape(-1).copy()
        if arm.size < 5:
            raise ValueError(f"expected 5 arm joints, got {arm.size}")
        arm[:5] = np.clip(arm[:5], self.arm_rad_lo, self.arm_rad_hi)
        grip_n = gripper_rad_to_normalized_0_100(
            float(grip_rad), closed_rad=closed_rad, open_rad=open_rad
        )
        grip_n = float(np.clip(grip_n, self.grip_lo, self.grip_hi))
        grip = normalized_0_100_to_gripper_rad(
            grip_n, closed_rad=closed_rad, open_rad=open_rad
        )
        return arm[:5].copy(), float(grip)

    def clamp_target_arms(
        self,
        arms: dict[str, dict[str, float]],
        *,
        unit: str = "rad",
    ) -> dict[str, dict[str, float]]:
        """Clamp a POST /target ``arms`` payload (arm deg|rad, gripper 0–100)."""
        out: dict[str, dict[str, float]] = {}
        unit_l = str(unit).lower()
        for arm_name, joints in arms.items():
            if not isinstance(joints, dict):
                continue
            clamped: dict[str, float] = {}
            for name, value in joints.items():
                pair = self.raw_native.get(name)
                if pair is None:
                    clamped[name] = float(value)
                    continue
                lo_n, hi_n = pair
                v = float(value)
                if name != "gripper" and "rad" in unit_l:
                    v_deg = math.degrees(v)
                    v_deg = _clip_inward(v_deg, lo_n, hi_n)
                    clamped[name] = math.radians(v_deg)
                else:
                    clamped[name] = _clip_inward(v, lo_n, hi_n)
            out[arm_name] = clamped
        return out

    def summary(self) -> str:
        parts = []
        for name in SO101_JOINT_NAMES:
            pair = self.raw_native.get(name)
            if pair is None:
                continue
            parts.append(f"{name}=[{pair[0]:.2f},{pair[1]:.2f}]")
        return f"{self.arm}: " + " ".join(parts)


def _as_min_max(value: Any) -> tuple[float, float] | None:
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        lo, hi = float(value[0]), float(value[1])
        if not (math.isfinite(lo) and math.isfinite(hi)):
            return None
        if lo > hi:
            lo, hi = hi, lo
        return lo, hi
    if isinstance(value, dict):
        if "min" in value and "max" in value:
            return _as_min_max([value["min"], value["max"]])
        if "low" in value and "high" in value:
            return _as_min_max([value["low"], value["high"]])
    return None


def _clip_inward(value: float, lo: float, hi: float, eps: float = _LIMIT_EDGE_EPS) -> float:
    if hi - lo > 2.0 * eps:
        lo_i, hi_i = lo + eps, hi - eps
    else:
        lo_i, hi_i = lo, hi
    return float(min(max(value, lo_i), hi_i))


class Sim2RealClient:
    """POST /enable → /target heartbeat → /stop|/disable."""

    def __init__(
        self,
        url: str = "http://127.0.0.1:9870",
        token: str | None = None,
        *,
        timeout_s: float = DEFAULT_HTTP_TIMEOUT_S,
    ) -> None:
        self.url = url.rstrip("/")
        self.token = token
        self.timeout_s = float(timeout_s)
        self.session: str | None = None
        self.sequence = 0

    def request(self, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = "Bearer " + self.token
        data = None if payload is None else json.dumps(payload, allow_nan=False).encode()
        # urllib uses POST when data is not None; GET when data is None.
        request = urllib.request.Request(self.url + path, headers=headers, data=data)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                body = json.load(response)
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                raw = exc.read().decode("utf-8", errors="replace")
                parsed = json.loads(raw) if raw else {}
                if isinstance(parsed, dict) and parsed.get("error"):
                    detail = str(parsed["error"])
                elif raw:
                    detail = raw[:300]
            except Exception:
                detail = ""
            msg = f"HTTP {exc.code} {path}"
            if detail:
                msg = f"{msg}: {detail}"
            raise RuntimeError(msg) from exc
        if not isinstance(body, dict):
            raise ValueError(f"unexpected response type from {path}")
        return body

    def state(self) -> dict[str, Any]:
        return self.request("/state")

    def enable(self) -> dict[str, Any]:
        state = self.request("/enable", {})
        self.session = str(state["session_id"])
        self.sequence = 0
        return state

    def send(self, arms: dict[str, dict[str, float]], unit: str = "rad") -> dict[str, Any]:
        if self.session is None:
            raise RuntimeError("Call enable() explicitly first")
        next_seq = int(self.sequence) + 1
        body = self.request(
            "/target",
            {
                "session_id": self.session,
                "sequence": next_seq,
                "unit": unit,
                "arms": arms,
            },
        )
        # Only advance sequence after the server accepts the target.
        self.sequence = next_seq
        return body

    def stop(self, disable: bool = False) -> dict[str, Any]:
        self.session = None
        return self.request("/disable" if disable else "/stop", {})


def actual_arm_to_sim_q(
    actual: dict[str, Any],
    *,
    arm: str = DEFAULT_SIM2REAL_ARM,
    closed_rad: float,
    open_rad: float,
) -> tuple[list[float], float] | None:
    """Parse ``enable``/``state`` ``actual[arm]`` (deg + gripper 0–100) → sim radians."""
    if not isinstance(actual, dict):
        return None
    joints = actual.get(arm)
    if not isinstance(joints, dict):
        return None
    arm_rad: list[float] = []
    for name in SO101_JOINT_NAMES[:5]:
        if name not in joints:
            return None
        arm_rad.append(float(math.radians(float(joints[name]))))
    if "gripper" not in joints:
        return None
    grip_rad = normalized_0_100_to_gripper_rad(
        float(joints["gripper"]), closed_rad=closed_rad, open_rad=open_rad
    )
    return arm_rad, float(grip_rad)


def sim_q_to_target_arms(
    arm_rad: list[float] | tuple[float, ...] | Any,
    grip_rad: float,
    *,
    arm: str = DEFAULT_SIM2REAL_ARM,
    closed_rad: float,
    open_rad: float,
) -> dict[str, dict[str, float]]:
    """Build ``POST /target`` arms payload (rad + gripper 0–100)."""
    arm_arr = np.asarray(arm_rad, dtype=float).reshape(-1)
    if arm_arr.size < 5:
        raise ValueError(f"expected 5 arm joints, got {arm_arr.size}")
    joints: dict[str, float] = {
        name: float(arm_arr[i]) for i, name in enumerate(SO101_JOINT_NAMES[:5])
    }
    joints["gripper"] = gripper_rad_to_normalized_0_100(
        float(grip_rad), closed_rad=closed_rad, open_rad=open_rad
    )
    return {arm: joints}


def fetch_joint_limits(
    url: str,
    *,
    arm: str = DEFAULT_SIM2REAL_ARM,
    token: str | None = None,
    timeout_s: float = DEFAULT_HTTP_TIMEOUT_S,
) -> So101JointLimits | None:
    """GET ``{url}/state`` and parse ``limits`` (startup cache)."""
    client = Sim2RealClient(url, token=token, timeout_s=timeout_s)
    state = client.state()
    return So101JointLimits.from_state(state, arm=arm)


class So101Sim2RealDriver:
    """Env-gated sim→real driver with enable/heartbeat/stop."""

    def __init__(
        self,
        client: Sim2RealClient,
        *,
        closed_rad: float,
        open_rad: float,
        arm: str = DEFAULT_SIM2REAL_ARM,
        hz: float = DEFAULT_SIM2REAL_HZ,
    ) -> None:
        self.client = client
        self.closed_rad = float(closed_rad)
        self.open_rad = float(open_rad)
        self.arm = str(arm)
        self.hz = float(hz)
        self._last_send_mono = 0.0
        self._enabled = False
        self._last_error: str | None = None
        self._init_q: tuple[list[float], float] | None = None
        self.limits: So101JointLimits | None = None

    @classmethod
    def from_env(
        cls,
        *,
        closed_rad: float,
        open_rad: float,
    ) -> So101Sim2RealDriver | None:
        """Enable when ``SO101_SIM2REAL_URL`` is set (non-empty)."""
        url = (os.environ.get("SO101_SIM2REAL_URL") or "").strip()
        if not url:
            return None
        token = (os.environ.get("SO101_SIM2REAL_TOKEN") or "").strip() or None
        arm = (os.environ.get("SO101_SIM2REAL_ARM") or DEFAULT_SIM2REAL_ARM).strip()
        hz = float(os.environ.get("SO101_SIM2REAL_HZ") or DEFAULT_SIM2REAL_HZ)
        timeout_s = float(os.environ.get("SO101_SIM2REAL_TIMEOUT_S") or DEFAULT_HTTP_TIMEOUT_S)
        return cls(
            Sim2RealClient(url, token=token, timeout_s=timeout_s),
            closed_rad=closed_rad,
            open_rad=open_rad,
            arm=arm,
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
        """GET /state and cache ``limits`` (+ optional actual → init_q) for this session."""
        try:
            state = self.client.state()
            parsed = So101JointLimits.from_state(state, arm=self.arm)
            if parsed is not None:
                self.limits = parsed
            actual = state.get("actual")
            if isinstance(actual, dict):
                init = actual_arm_to_sim_q(
                    actual,
                    arm=self.arm,
                    closed_rad=self.closed_rad,
                    open_rad=self.open_rad,
                )
                if init is not None:
                    if self.limits is not None:
                        arm_c, grip_c = self.clamp_sim_q(init[0], init[1])
                        self._init_q = (arm_c.tolist(), grip_c)
                    else:
                        self._init_q = init
            self._last_error = None
            return parsed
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

    @staticmethod
    def _is_not_enabled_error(exc: BaseException) -> bool:
        msg = str(exc).lower()
        return "not enabled" in msg or "post /enable" in msg

    def enable(self) -> dict[str, Any] | None:
        # Refresh limits/actual first (limits available even when disabled).
        self.refresh_limits()
        try:
            state = self.client.enable()
            self._enabled = True
            self._last_error = None
            parsed = So101JointLimits.from_state(state, arm=self.arm)
            if parsed is not None:
                self.limits = parsed
            actual = state.get("actual")
            if isinstance(actual, dict):
                self._init_q = actual_arm_to_sim_q(
                    actual,
                    arm=self.arm,
                    closed_rad=self.closed_rad,
                    open_rad=self.open_rad,
                )
                if self._init_q is not None and self.limits is not None:
                    arm_c, grip_c = self.clamp_sim_q(self._init_q[0], self._init_q[1])
                    self._init_q = (arm_c.tolist(), grip_c)
            return state
        except Exception as exc:  # noqa: BLE001
            self._enabled = False
            self.client.session = None
            self._last_error = f"{type(exc).__name__}: {exc}"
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
        """Rate-limited target send. Returns True if a request was attempted successfully."""
        period = 1.0 / max(self.hz, 1.0)
        if not force and (now_mono - self._last_send_mono) < period:
            return False
        # Prior /enable may have failed (actual slightly past cal limits). Retry here
        # so a small real-arm nudge + continued teleop/auto can recover without relaunch.
        if not self._enabled or self.client.session is None:
            if self.enable() is None:
                self._last_send_mono = now_mono
                return False
        try:
            arm_c, grip_c = self.clamp_sim_q(arm_rad, grip_rad)
            arms = sim_q_to_target_arms(
                arm_c,
                grip_c,
                arm=self.arm,
                closed_rad=self.closed_rad,
                open_rad=self.open_rad,
            )
            if self.limits is not None:
                arms = self.limits.clamp_target_arms(arms, unit="rad")
            self.client.send(arms, unit="rad")
            self._last_send_mono = now_mono
            self._last_error = None
            return True
        except Exception as exc:  # noqa: BLE001
            self._last_error = f"{type(exc).__name__}: {exc}"
            # Command-timeout / explicit stop invalidates the session → re-enable once.
            if not _rearmed and self._is_not_enabled_error(exc):
                self._enabled = False
                self.client.session = None
                if self.enable() is not None:
                    return self.maybe_send(
                        arm_rad,
                        grip_rad,
                        now_mono=now_mono,
                        force=True,
                        _rearmed=True,
                    )
            if isinstance(exc, urllib.error.HTTPError) and exc.code in (401, 409, 410, 422):
                self._enabled = False
                self.client.session = None
            if isinstance(exc, RuntimeError) and any(
                code in str(exc) for code in ("HTTP 401", "HTTP 409", "HTTP 410")
            ):
                self._enabled = False
                self.client.session = None
            return False

    def stop(self, *, disable: bool = False) -> None:
        if self.client.session is None and not self._enabled:
            return
        try:
            self.client.stop(disable=disable)
        except Exception as exc:  # noqa: BLE001
            self._last_error = f"{type(exc).__name__}: {exc}"
        self._enabled = False
        self.client.session = None
