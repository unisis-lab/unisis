"""
Unitree Go2 quadruped robot example.
This script demonstrates how to control a Unitree Go2 robot to walk.

Usage:
    uv run unisis eval scripts/go2_walk.py --record --repo-id user/go2_walk --frames 600
"""

import os
from unisis import Unisis
from typing import Any, Dict, List
import numpy as np


def get_go2_urdf_path() -> str:
    """Get the Unitree Go2 URDF path from genesis assets."""
    import genesis as gs
    go2_path = os.path.join(
        os.path.dirname(gs.__file__),
        "assets/urdf/go2/urdf/go2.urdf"
    )
    return go2_path


def setup(sim: Unisis) -> None:
    """
    Setup function - configure scene with Go2 robot.
    """
    # Add ground plane
    sim.add_entity({
        "type": "plane",
        "position": [0, 0, 0],
    })

    # Add Go2 robot (using URDF)
    go2_path = get_go2_urdf_path()
    sim.add_entity({
        "type": "urdf",
        "file": go2_path,
        "position": [0, 0, 0.35],  # Go2 standing height
    })

    print("[Script] Added entities: plane, Unitree Go2 robot")


def policy(sim: Unisis, obs: Dict[str, Any]) -> List[float]:
    """
    Policy function - control Go2 robot to trot.

    Go2 has 12 actuated joints:
    - 3 per leg: hip (abad), thigh (hip), calf (knee)
    - Order: FL, FR, BL, BR (Front-Left, Front-Right, Back-Left, Back-Right)

    Trot gait: diagonal pairs move together (FL+BR, FR+BL)

    Args:
        sim: Unisis simulator instance
        obs: Observation dictionary containing entity states

    Returns:
        Action list (12 joint positions)
    """
    frame_idx = obs.get("_frame_index", 0)
    t = frame_idx * 0.06

    # Trot gait parameters
    freq = 2.0  # Step frequency multiplier
    amplitude = 0.4  # Joint amplitude

    # Trot pattern: diagonal pairs in phase
    # FL + BR together, FR + BL together (opposite)

    phase_fl = t * freq
    phase_fr = t * freq + np.pi
    phase_bl = t * freq + np.pi
    phase_br = t * freq

    # Hip (abad) joints - lateral movement
    # Thigh (hip) joints - forward/backward
    # Calf (knee) joints - up/down

    # Go2 joint order typically:
    # FL_hip, FL_thigh, FL_calf, FR_hip, FR_thigh, FR_calf, BL_hip, BL_thigh, BL_calf, BR_hip, BR_thigh, BR_calf

    # Trot gait with knee bending
    action = [
        # Front Left leg
        0.1 * np.sin(phase_fl),           # hip (abad) - slight lateral
        amplitude * np.sin(phase_fl),      # thigh - swing forward/back
        max(0, 0.3 * np.sin(phase_fl)),    # calf - lift during swing

        # Front Right leg (opposite phase)
        -0.1 * np.sin(phase_fr),          # hip (abad)
        amplitude * np.sin(phase_fr),      # thigh
        max(0, 0.3 * np.sin(phase_fr)),    # calf

        # Back Left leg (opposite phase)
        -0.1 * np.sin(phase_bl),          # hip (abad)
        amplitude * np.sin(phase_bl),      # thigh
        max(0, 0.3 * np.sin(phase_bl)),    # calf

        # Back Right leg (same as FL)
        0.1 * np.sin(phase_br),           # hip (abad)
        amplitude * np.sin(phase_br),      # thigh
        max(0, 0.3 * np.sin(phase_br)),    # calf
    ]

    return action


def reset(sim: Unisis) -> None:
    """Reset function - called at the start of each episode."""
    print("[Script] Episode reset")


# Recording configuration
RECORD_CONFIG = {
    "language_instruction": "Trot forward with the quadruped robot",
}

# Camera configuration for multi-view recording
CAMERAS = [
    {
        "key": "observation.images",
        "pos": (0, -1.5, 0.4),  # Side view
        "lookat": (0, 0, 0.35),
        "res": (640, 480),
        "fov": 45,
    },
    {
        "key": "observation.images.top",
        "pos": (0, 0, 1.5),  # Top view
        "lookat": (0, 0, 0.35),
        "res": (640, 480),
        "fov": 50,
    },
    {
        "key": "observation.images.front",
        "pos": (0, -2, 0.5),  # Front view
        "lookat": (0, 0, 0.35),
        "res": (640, 480),
        "fov": 45,
    },
]


if __name__ == "__main__":
    print("This script should be run with: uv run unisis eval scripts/go2_walk.py")
    print("Use --record flag to enable recording")
