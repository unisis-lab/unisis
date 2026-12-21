"""Shared FR3 model path, joint order and initial pose."""

from pathlib import Path

FR3_URDF = str(Path(__file__).resolve().parents[3] / "assets/franka_emika_panda/urdf/fr3_franka_hand.urdf")

JOINTS_FR3 = (
    "fr3_joint1",
    "fr3_joint2",
    "fr3_joint3",
    "fr3_joint4",
    "fr3_joint5",
    "fr3_joint6",
    "fr3_joint7",
    "fr3_finger_joint1",
    "fr3_finger_joint2",
)
_FR3_READY_ARM = (
    0.0,
    -0.7853981633974483,
    0.0,
    -2.356194490192345,
    0.0,
    1.5707963267948966,
    0.7853981633974483,
)
FR3_INITIAL_POSE = list(_FR3_READY_ARM) + [0.04, 0.04]

