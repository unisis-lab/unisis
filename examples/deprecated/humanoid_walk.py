"""
Humanoid walking example.
This script demonstrates how to control a humanoid robot to walk while maintaining balance.

Usage:
    uv run unisis eval examples/humanoid_walk.py --record --repo-id user/humanoid_walk --frames 800
"""

import os
from typing import Any, Dict, List

import numpy as np

from unisis import Unisis


def get_humanoid_xml_path() -> str:
    """Get the humanoid XML path from genesis assets."""
    import genesis as gs

    humanoid_path = os.path.join(
        os.path.dirname(gs.__file__), "assets/xml/humanoid.xml"
    )
    return humanoid_path


def setup(sim: Unisis) -> None:
    """
    Setup function - configure scene with humanoid robot.
    """
    # Add ground plane
    sim.add_entity(
        {
            "type": "plane",
            "position": [0, 0, 0],
        }
    )

    # Add humanoid robot (using MJCF)
    humanoid_path = get_humanoid_xml_path()
    sim.add_entity(
        {
            "type": "mjcf",
            "file": humanoid_path,
            "position": [0, 0, 0.95],
        }
    )

    print("[Script] Added entities: plane, humanoid robot")


def policy(sim: Unisis, obs: Dict[str, Any]) -> List[float]:
    """
    Policy function - control humanoid robot to walk forward with balance.

    The humanoid has ~21 DOF:
    - 7 for free floating base (torso)
    - 3 per leg (hip, knee, ankle)
    - 3 per arm (shoulder, elbow, wrist)

    Walking strategy:
    - Small step sizes to maintain balance
    - Arm swing opposite to legs
    - Knee bend for shock absorption

    Args:
        sim: Unisis simulator instance
        obs: Observation dictionary containing entity states

    Returns:
        Action list (joint positions)
    """
    frame_idx = obs.get("_frame_index", 0)

    # Walking parameters
    step_freq = 0.03  # Step frequency
    step_length = 0.15  # Forward step size
    step_height = 0.1  # Foot lift height
    t = frame_idx * step_freq

    # Phase within a step cycle (0 to 2*pi)
    phase = t % (2 * np.pi)

    # Calculate which leg is swing phase
    # When phase is near 0 or 2*pi: right leg swing
    # When phase is near pi: left leg swing

    # Right leg swing (phase 0 to pi)
    if phase < np.pi:
        right_hip = step_length * np.sin(phase)
        right_knee = step_height * np.sin(phase)  # Lift during swing
        right_ankle = 0.05 * np.sin(phase)  # Ankle adjustment
        left_hip = 0  # Left leg support
        left_knee = 0.05 * np.cos(phase)  # Slight bend for stability
        left_ankle = -0.02 * np.cos(phase)  # Ankle adjustment
    else:
        # Left leg swing (phase pi to 2*pi)
        right_hip = 0  # Right leg support
        right_knee = 0.05 * np.cos(phase - np.pi)  # Slight bend for stability
        right_ankle = -0.02 * np.cos(phase - np.pi)
        left_hip = step_length * np.sin(phase - np.pi)
        left_knee = step_height * np.sin(phase - np.pi)
        left_ankle = 0.05 * np.sin(phase - np.pi)

    # Arm swing opposite to legs
    # When right leg swings, left arm swings forward
    arm_swing = 0.3 * np.cos(t)
    elbow_bend = 0.3 + 0.2 * np.abs(np.sin(t))

    # Forward motion - move torso forward slightly
    forward_pos = 0.02 * np.sin(t) * 10  # Accumulate forward motion
    torso_height = 0.9 + 0.02 * np.sin(t * 2)  # Bob up and down

    # Body tilt for forward walk
    body_tilt = 0.05 * np.sin(t)

    action = [
        # Free joint (floating base) - torso position and orientation
        forward_pos,  # x (forward)
        body_tilt,  # y (slight tilt)
        torso_height,  # z (height)
        1.0,
        0.0,
        0.0,
        0.0,  # quaternion (upright)
        # Right leg
        right_hip,
        right_knee,
        right_ankle,
        # Left leg
        left_hip,
        left_knee,
        left_ankle,
        # Right arm (swing opposite to right leg)
        -arm_swing,
        elbow_bend,
        0.0,
        # Left arm (swing opposite to left leg)
        arm_swing,
        elbow_bend,
        0.0,
    ]

    return action


def reset(sim: Unisis) -> None:
    """Reset function - called at the start of each episode."""
    print("[Script] Episode reset")


# Recording configuration
RECORD_CONFIG = {
    "language_instruction": "Walk forward with alternating leg steps",
}

# Camera configuration for multi-view recording
CAMERAS = [
    {
        "key": "observation.images",
        "pos": (0, -2, 1.0),  # Side view
        "lookat": (0, 0, 0.8),
        "res": (640, 480),
        "fov": 45,
    },
    {
        "key": "observation.images.top",
        "pos": (0, 0, 3),  # Top view
        "lookat": (0, 0, 0.8),
        "res": (640, 480),
        "fov": 50,
    },
    {
        "key": "observation.images.front",
        "pos": (0, -3, 1.2),  # Front view
        "lookat": (0, 0, 0.8),
        "res": (640, 480),
        "fov": 45,
    },
]


if __name__ == "__main__":
    print(
        "This script should be run with: uv run unisis eval examples/humanoid_walk.py"
    )
    print("Use --record flag to enable recording")
