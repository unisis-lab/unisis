from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from unisis.teleop.devices.realsense.frame_replay import (
    PinholeIntrinsics,
    replay_rgbd_frame,
)
from unisis.teleop.devices.realsense.stream_franka import target_from_packet
from unisis.teleop.retarget.franka import (
    FrankaTeleopCalibration,
    _matrix_from_quat_wxyz,
)

FIXTURES = Path(__file__).parent / "fixtures" / "franka_rgbd"
HAND_MODEL = Path(
    os.environ.get("UNISIS_HAND_MODEL", "models/hand_landmarker.task")
).expanduser()


def fixture_manifest() -> dict:
    return json.loads((FIXTURES / "manifest.json").read_text())


def test_pinhole_deprojection_uses_metric_depth_and_native_mirrored_axes() -> None:
    intrinsics = PinholeIntrinsics(
        width=640, height=480, fx=500.0, fy=500.0, cx=320.0, cy=240.0
    )

    point = intrinsics.deproject_native(pixel_x=420.0, pixel_y=190.0, depth_m=0.80)

    np.testing.assert_allclose(point, [-0.16, 0.08, 0.80], atol=1e-8)


@pytest.mark.parametrize(
    "frame", fixture_manifest()["frames"], ids=lambda frame: frame["name"]
)
def test_generated_rgbd_single_frames_are_detected_and_emit_realsense_packets(
    frame: dict,
) -> None:
    if not HAND_MODEL.is_file():
        pytest.skip(
            "Set UNISIS_HAND_MODEL to a MediaPipe hand_landmarker.task checkpoint"
        )
    pytest.importorskip("mediapipe")
    intrinsics = PinholeIntrinsics.from_mapping(fixture_manifest()["intrinsics"])

    packet = replay_rgbd_frame(
        rgb_path=FIXTURES / frame["rgb"],
        depth_path=FIXTURES / frame["depth"],
        hand_model_path=HAND_MODEL,
        intrinsics=intrinsics,
    )

    assert packet["source"] == "realsense-depth"
    assert frame["hand"] in packet["hands"]
    assert np.asarray(packet["hands"][frame["hand"]]).shape == (21, 3)
    target = target_from_packet(packet, frame["hand"], FrankaTeleopCalibration())
    assert target is not None
    # Spread fingers decide; a hand aimed at the lens falls back to the palm
    # facing.  palm_down holds the fingers out to the left, palm_up points them
    # at the floor, and sideways foreshortens them with the palm facing left.
    approach = _matrix_from_quat_wxyz(target.rotation_wxyz)[:, 2]
    cardinal = packet["control"]["finger_cardinal"].get(frame["hand"])
    if frame["name"] == "palm_down":
        assert cardinal == "left"
        assert approach[1] > 0.85
    elif frame["name"] == "palm_up":
        assert cardinal == "down"
        assert approach[2] < -0.85
    else:
        assert cardinal == "left"
        assert approach[1] > 0.85
