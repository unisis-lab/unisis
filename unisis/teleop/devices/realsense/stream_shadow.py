"""Validation boundary between the RealSense tracker and Shadow Hand demo."""
from __future__ import annotations

from typing import Any

import numpy as np

from unisis.teleop.retarget.shadow import (
    ShadowHandCalibration,
    ShadowHandTarget,
    retarget_shadow_hand,
)


def target_from_packet(packet: dict[str, Any], hand: str, calibration: ShadowHandCalibration) -> ShadowHandTarget | None:
    """Return a target only for a measured RealSense depth packet."""
    if packet.get("source") != "realsense-depth":
        return None
    points = packet.get("hands", {}).get(hand)
    if points is None:
        return None
    return retarget_shadow_hand(np.asarray(points, dtype=float), calibration)
