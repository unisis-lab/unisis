from __future__ import annotations

import numpy as np

from unisis.utils.realsense_franka_retarget import FrankaTeleopCalibration
from unisis.utils.realsense_franka_stream import target_from_packet


def packet(source: str = "realsense-depth") -> dict:
    points = np.zeros((21, 3), dtype=float)
    points[0] = [0.0, 0.0, 0.30]
    points[5], points[9], points[17] = [0.04, 0.04, 0.30], [0.0, 0.06, 0.30], [-0.04, 0.04, 0.30]
    for mcp, pip, dip, tip in ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)):
        points[pip] = points[mcp] + [0.0, 0.03, 0.0]
        points[dip] = points[mcp] + [0.0, 0.06, 0.0]
        points[tip] = points[mcp] + [0.0, 0.09, 0.0]
    points[1:5] = [[-0.02, 0.01, 0.30], [-0.04, 0.03, 0.30], [-0.06, 0.04, 0.30], [-0.07, 0.05, 0.30]]
    return {
        "source": source,
        "hands": {"left": points.tolist()},
        "body": {"11": [-0.18, 0.0, 0.30], "13": [-0.10, -0.10, 0.30]},
        "control": {"vertical_offset_m": 0.0},
    }


def test_only_measured_realsense_packet_becomes_a_franka_target() -> None:
    assert target_from_packet(packet(), "left", FrankaTeleopCalibration()) is not None
    assert target_from_packet(packet("mediapipe-world"), "left", FrankaTeleopCalibration()) is None


def test_missing_selected_hand_holds_the_franka() -> None:
    assert target_from_packet({"source": "realsense-depth", "hands": {}, "body": {}}, "left", FrankaTeleopCalibration()) is None
