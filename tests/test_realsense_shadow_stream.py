from __future__ import annotations

import numpy as np

from unisis.utils.realsense_shadow_retarget import ShadowHandCalibration
from unisis.utils.realsense_shadow_stream import target_from_packet


def _packet(source: str = "realsense-depth") -> dict:
    points = np.zeros((21, 3), dtype=float)
    points[5] = [0.04, 0.04, 0.0]
    points[9] = [0.0, 0.06, 0.0]
    points[17] = [-0.04, 0.04, 0.0]
    for mcp, pip, dip, tip in ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)):
        points[pip] = points[mcp] + [0.0, 0.03, 0.0]
        points[dip] = points[mcp] + [0.0, 0.06, 0.0]
        points[tip] = points[mcp] + [0.0, 0.09, 0.0]
    points[1:5] = [[-0.02, 0.01, 0.0], [-0.04, 0.03, 0.0], [-0.06, 0.04, 0.0], [-0.07, 0.05, 0.0]]
    return {"source": source, "hands": {"left": points.tolist()}}


def test_only_realsense_depth_packet_becomes_a_shadow_target() -> None:
    assert target_from_packet(_packet(), "left", ShadowHandCalibration()) is not None
    assert target_from_packet(_packet("mediapipe-world"), "left", ShadowHandCalibration()) is None


def test_missing_selected_hand_holds_the_shadow_hand() -> None:
    assert target_from_packet({"source": "realsense-depth", "hands": {}}, "left", ShadowHandCalibration()) is None
