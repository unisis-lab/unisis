from unisis.engine.sync.wire_state_throttle import (
    extract_pose_snapshot,
    pose_snapshot_changed_enough,
    state_sync_min_interval,
)


def test_state_sync_min_interval():
    assert state_sync_min_interval(5.0) == 0.2


def test_pose_snapshot_unchanged():
    state = {
        "entities": [
            {
                "idx": 0,
                "position": [1.0, 2.0, 3.0],
                "rotation": [1.0, 0.0, 0.0, 0.0],
                "links": [
                    {
                        "name": "ee",
                        "position": [0.1, 0.2, 0.3],
                        "rotation": [0.999, 0.001, 0.0, 0.0],
                    }
                ],
            }
        ]
    }
    snap = extract_pose_snapshot(state)
    assert not pose_snapshot_changed_enough(snap, snap, position_eps=0.001)


def test_pose_snapshot_detects_movement():
    before = extract_pose_snapshot(
        {
            "entities": [
                {
                    "idx": 0,
                    "position": [0.0, 0.0, 0.0],
                    "rotation": [1.0, 0.0, 0.0, 0.0],
                }
            ]
        }
    )
    after_small = extract_pose_snapshot(
        {
            "entities": [
                {
                    "idx": 0,
                    "position": [0.0005, 0.0, 0.0],
                    "rotation": [1.0, 0.0, 0.0, 0.0],
                }
            ]
        }
    )
    after_large = extract_pose_snapshot(
        {
            "entities": [
                {
                    "idx": 0,
                    "position": [0.01, 0.0, 0.0],
                    "rotation": [1.0, 0.0, 0.0, 0.0],
                }
            ]
        }
    )
    assert not pose_snapshot_changed_enough(before, after_small, position_eps=0.001)
    assert pose_snapshot_changed_enough(before, after_large, position_eps=0.001)
