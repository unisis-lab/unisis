"""Strict UDP protocol boundary for the RealSense-to-Franka teleoperation demo."""
from __future__ import annotations

from typing import Any

import numpy as np

from unisis.teleop.retarget.franka import (
    FrankaHandTarget,
    FrankaTeleopCalibration,
    LockedWristRoll,
    retarget_franka,
)


def target_from_packet(
    packet: dict[str, Any],
    hand: str,
    calibration: FrankaTeleopCalibration,
    *,
    roll_tracker: LockedWristRoll | None = None,
    dt: float | None = None,
) -> FrankaHandTarget | None:
    """Return a target only for a packet explicitly computed from RealSense depth."""
    if packet.get("source") != "realsense-depth":
        return None
    hands = packet.get("hands")
    points = hands.get(hand) if isinstance(hands, dict) else None
    control = packet.get("control", {})
    if points is None or not isinstance(control, dict):
        return None
    body = packet.get("body", {})
    if not isinstance(body, dict):
        body = {}
    return retarget_franka(
        np.asarray(points, dtype=float),
        body,
        control,
        hand,
        calibration,
        roll_tracker=roll_tracker,
        dt=dt,
    )
