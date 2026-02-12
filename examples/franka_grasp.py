"""
Franka Panda grasping example - ball on ground.
"""

import os
from typing import Any, Dict, List, Optional

import numpy as np

from unisis import Unisis


def get_franka_urdf_path() -> str:
    """Get the Franka URDF path from genesis assets."""
    import genesis as gs

    franka_dir = os.path.join(
        os.path.dirname(gs.__file__), "assets/xml/franka_sim/franka_panda.xml"
    )
    return franka_dir


# Joint 1 positive = arm down

# Home - neutral
HOME_JOINTS = [0.0, 0.0, 0.0, -1.57, 0.0, 1.57, 0.785, 0.04, 0.04]

# Extend forward
EXTEND_JOINTS = [0.0, 0.4, 0.0, -1.57, 0.0, 1.57, 0.785, 0.04, 0.04]

# Reach
REACH_JOINTS = [0.0, 0.7, 0.0, -1.57, 0.0, 1.57, 0.785, 0.04, 0.04]

# Lower
PREGRASP_JOINTS = [0.0, 0.9, 0.0, -1.57, 0.0, 1.57, 0.785, 0.04, 0.04]

# Grasp
GRASP_JOINTS = [0.0, 1.0, 0.0, -1.57, 0.0, 1.57, 0.785, 0.0, 0.0]

# Lift - joint 1 negative = up (more)
LIFT_JOINTS = [0.0, -1.0, 0.0, -1.57, 0.0, 1.57, 0.785, 0.0, 0.0]

# Rotate left - more rotation
ROTATE_LEFT_JOINTS = [0.5, -1.0, 0.0, -1.57, 0.0, 0.5, 0.785, 0.0, 0.0]

# Rotate to center
ROTATE_CENTER_JOINTS = [0.0, -1.0, 0.0, -1.57, 0.0, 1.57, 0.785, 0.0, 0.0]

# Hold high
HOLD_JOINTS = [0.0, -1.0, 0.0, -1.57, 0.0, 1.57, 0.785, 0.0, 0.0]


def setup(sim: Unisis) -> None:
    """Setup scene with Franka robot and ball on ground."""
    sim.add_entity(
        {
            "type": "plane",
            "position": [0, 0, 0],
        }
    )

    franka_path = get_franka_urdf_path()
    sim.add_entity(
        {
            "type": "mjcf",
            "file": franka_path,
            "position": [0, 0, 0],
        }
    )

    # Ball on ground
    sim.add_entity(
        {
            "type": "sphere",
            "radius": 0.04,
            "position": [0.75, 0, 0.04],
        }
    )

    print("[Script] Ball at [0.75, 0, 0.04] on ground")


def policy(sim: Unisis, obs: Dict[str, Any]) -> List[float]:
    """Grasp the ball on the ground and lift."""
    frame_idx = obs.get("_frame_index", 0)

    if frame_idx < 50:
        t = frame_idx / 50.0
        action = _interpolate(HOME_JOINTS, EXTEND_JOINTS, t)

    elif frame_idx < 120:
        t = (frame_idx - 50) / 70.0
        action = _interpolate(EXTEND_JOINTS, REACH_JOINTS, t)

    elif frame_idx < 200:
        t = (frame_idx - 120) / 80.0
        action = _interpolate(REACH_JOINTS, PREGRASP_JOINTS, t)
        action[-2:] = [0.04, 0.04]

    elif frame_idx < 240:
        # Close gripper
        t = (frame_idx - 200) / 40.0
        action = _interpolate(PREGRASP_JOINTS, GRASP_JOINTS, t)
        gripper = 0.04 * (1 - t)
        action[-2] = gripper
        action[-1] = gripper

    elif frame_idx < 300:
        # Lift - go up first (60 frames)
        t = (frame_idx - 240) / 60.0
        action = _interpolate(GRASP_JOINTS, LIFT_JOINTS, t)
        action[-2:] = [0.0, 0.0]

    elif frame_idx < 340:
        # Rotate left (40 frames)
        t = (frame_idx - 300) / 40.0
        action = _interpolate(LIFT_JOINTS, ROTATE_LEFT_JOINTS, t)
        action[-2:] = [0.0, 0.0]

    elif frame_idx < 380:
        # Rotate to center (40 frames)
        t = (frame_idx - 340) / 40.0
        action = _interpolate(ROTATE_LEFT_JOINTS, ROTATE_CENTER_JOINTS, t)
        action[-2:] = [0.0, 0.0]

    else:
        # Hold high
        action = HOLD_JOINTS.copy()
        action[-2:] = [0.0, 0.0]

    return action


def _interpolate(start: List[float], end: List[float], t: float) -> List[float]:
    t = max(0.0, min(1.0, t))
    return [s + (e - s) * t for s, e in zip(start, end)]


def reset(sim: Unisis) -> None:
    print("[Script] Episode reset")


RECORD_CONFIG = {
    "language_instruction": "Grasp the ball on the ground and lift it up",
}

CAMERAS = [
    {
        "key": "observation.images",
        "pos": (0, -1.0, 0.5),
        "lookat": (0.4, 0, 0.05),
        "res": (640, 480),
        "fov": 70,
    },
    {
        "key": "observation.images.top",
        "pos": (0, 0, 1.5),
        "lookat": (0.4, 0, 0.05),
        "res": (640, 480),
        "fov": 80,
    },
    {
        "key": "observation.images.side",
        "pos": (1.0, 0, 0.3),
        "lookat": (0.4, 0, 0.05),
        "res": (640, 480),
        "fov": 70,
    },
]


if __name__ == "__main__":
    print(
        "Run with: uv run unisis eval examples/franka_grasp.py --record --repo-id user/franka_grasp --frames 400"
    )
