from __future__ import annotations

import json

from examples.teleop.realsense_g1_upper_body_inspire_genesis import (
    LatestDepthPacket,
    g1_joint_groups,
)


def measured_packet() -> dict[str, object]:
    hand = [[.18, -.40, .05]] * 21
    return {
        "source": "realsense-depth",
        "body": {"11": [.2, 0, 0], "12": [-.2, 0, 0]},
        "hands": {"left": hand, "right": hand},
    }


class _Joint:
    def __init__(self, index: int) -> None:
        self.dofs_idx_local = [index]


class _Backend:
    def __init__(self) -> None:
        self.names: dict[str, int] = {}

    def get_joint(self, name: str) -> _Joint:
        return _Joint(self.names.setdefault(name, len(self.names)))


class FakeEntity:
    def __init__(self) -> None:
        self._backend_entity = _Backend()


def test_g1_joint_groups_resolve_exact_local_teleoperation_groups() -> None:
    groups = g1_joint_groups(FakeEntity())

    assert len(groups.waist) == 3
    assert len(groups.left_arm) == 7
    assert len(groups.right_arm) == 7
    assert len(groups.left_hand) == 10
    assert len(groups.right_hand) == 10
    assert len(groups.legs) == 12
    assert len(set(groups.waist + groups.left_arm + groups.right_arm + groups.left_hand + groups.right_hand + groups.legs)) == 49


def test_latest_packet_keeps_only_newest_measured_realsense_depth_payload() -> None:
    reader = LatestDepthPacket()
    reader.offer(b'{"source":"mediapipe-world"}')
    reader.offer(json.dumps(measured_packet()).encode())

    latest = reader.take()

    assert latest is not None
    assert latest["source"] == "realsense-depth"
