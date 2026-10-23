from __future__ import annotations

import numpy as np

from examples.teleop.realsense.realsense_shadow_hand_genesis import apply_target, packet_to_target, shadow_joint_indices
from unisis.teleop.retarget.shadow import SHADOW_FINGER_JOINTS, ShadowHandTarget


def test_genesis_demo_only_accepts_measured_depth_hand_packets() -> None:
    points = np.zeros((21, 3), dtype=float)
    points[1:5] = [[-0.02, 0.01, 0.0], [-0.04, 0.03, 0.0], [-0.06, 0.04, 0.0], [-0.07, 0.05, 0.0]]
    points[5], points[9], points[17] = [0.04, 0.04, 0.0], [0.0, 0.06, 0.0], [-0.04, 0.04, 0.0]
    for mcp, pip, dip, tip in ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)):
        points[pip] = points[mcp] + [0.0, 0.03, 0.0]
        points[dip] = points[mcp] + [0.0, 0.06, 0.0]
        points[tip] = points[mcp] + [0.0, 0.09, 0.0]
    packet = {"source": "realsense-depth", "hands": {"left": points.tolist()}}

    assert packet_to_target(packet, "left") is not None
    packet["source"] = "mediapipe-world"
    assert packet_to_target(packet, "left") is None


def test_shadow_demo_uses_entity_local_dof_indices() -> None:
    class Joint:
        def __init__(self, local: int):
            self.dofs_idx_local = [local]

    class Backend:
        def get_joint(self, name: str):
            return Joint({"FFJ4": 0, "THJ1": 23}[name])

    class Entity:
        _backend_entity = Backend()

    assert shadow_joint_indices(Entity(), ("FFJ4", "THJ1")) == [0, 23]


def test_applying_pose_hard_sets_fingers_before_position_control() -> None:
    class Entity:
        hard_set = None
        controlled = None

        def set_position(self, _position):
            pass

        def set_rotation(self, _rotation):
            pass

        def sync_to_backend(self):
            pass

        def set_dofs_position(self, values, indices):
            self.hard_set = (values, indices)

        def control_joint_positions(self, values, indices):
            self.controlled = (values, indices)

    entity = Entity()
    target = ShadowHandTarget(np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]), {name: 0.5 for name in SHADOW_FINGER_JOINTS})

    apply_target(entity, target, list(range(len(SHADOW_FINGER_JOINTS))))

    assert entity.hard_set is not None
    assert entity.controlled is not None
