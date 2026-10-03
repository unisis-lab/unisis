"""Ant crawling example.

Run: uv run python -m examples.deprecated.ant_crawl
Configure recording and episode length in main().
"""

import os
from typing import Any, Dict, List

import numpy as np

from unisis import Unisis


def get_ant_xml_path() -> str:
    """Get the ant XML path from genesis assets."""
    import genesis as gs

    ant_path = os.path.join(os.path.dirname(gs.__file__), "assets/xml/ant.xml")
    return ant_path


def setup(sim: Unisis) -> None:
    """
    Setup function - configure scene with ant robot.
    """
    # Add ground plane
    sim.add_entity(
        {
            "type": "plane",
            "position": [0, 0, 0],
        }
    )

    # Add ant robot (using MJCF)
    ant_path = get_ant_xml_path()
    sim.add_entity(
        {
            "type": "mjcf",
            "file": ant_path,
            "position": [0, 0, 0.3],
        }
    )

    print("[Script] Added entities: plane, ant robot")


def policy(sim: Unisis, obs: Dict[str, Any]) -> List[float]:
    """
    Policy function - control ant robot to crawl.

    The ant has a free floating base (7 DOF) + 8 leg joints:
    - 4 hips: hip_1, hip_2, hip_3, hip_4
    - 4 ankles: ankle_1, ankle_2, ankle_3, ankle_4

    Walking pattern: diagonal pairs move together (trot gait).

    Args:
        sim: Unisis simulator instance
        obs: Observation dictionary containing entity states

    Returns:
        Action list (joint positions)
    """
    frame_idx = obs.get("_frame_index", 0)
    t = frame_idx * 0.08  # Speed of crawling

    # Crawling gait - trot pattern (diagonal legs move together)
    # Phase offsets for trot gait
    hip_amp = 0.5  # Hip swing amplitude
    ankle_amp = 0.4  # Ankle lift amplitude

    # Leg order in ant.xml:
    # hip_1 (front_left), ankle_1 (front_left)
    # hip_2 (front_right), ankle_2 (front_right)
    # hip_3 (back_left), ankle_3 (back_left)
    # hip_4 (back_right), ankle_4 (back_right)

    # Trot gait: (front_left + back_right) and (front_right + back_left) move together
    phase1 = t
    phase2 = t + np.pi  # Opposite phase

    # Apply small forward push to torso
    forward_push = 0.1 * np.sin(t)

    action = [
        # Free joint (floating base)
        forward_push,
        0.0,
        0.25,
        1.0,
        0.0,
        0.0,
        0.0,
        # Front left leg (phase 1)
        hip_amp * np.sin(phase1),  # hip_1
        max(0, ankle_amp * np.sin(phase1)),  # ankle_1 (lift only)
        # Front right leg (phase 2)
        hip_amp * np.sin(phase2),  # hip_2
        max(0, ankle_amp * np.sin(phase2)),  # ankle_2 (lift only)
        # Back left leg (phase 2)
        hip_amp * np.sin(phase2),  # hip_3
        max(0, ankle_amp * np.sin(phase2)),  # ankle_3 (lift only)
        # Back right leg (phase 1)
        hip_amp * np.sin(phase1),  # hip_4
        max(0, ankle_amp * np.sin(phase1)),  # ankle_4 (lift only)
    ]

    return action


def reset(sim: Unisis) -> None:
    """Reset function - called at the start of each episode."""
    print("[Script] Episode reset")


# Recording configuration
RECORD_CONFIG = {
    "language_instruction": "Crawl forward on four legs",
}

# Camera configuration for multi-view recording
CAMERAS = [
    {
        "key": "side",
        "pos": (0, -1.5, 0.5),  # Side view
        "lookat": (0, 0, 0.2),
        "res": (640, 480),
        "fov": 45,
    },
    {
        "key": "top",
        "pos": (0, 0, 1.5),  # Top view
        "lookat": (0, 0, 0.2),
        "res": (640, 480),
        "fov": 50,
    },
    {
        "key": "front",
        "pos": (0, -2, 0.3),  # Front view
        "lookat": (0, 0, 0.2),
        "res": (640, 480),
        "fov": 45,
    },
]


def main() -> None:
    from examples.deprecated._policy_example import run_policy_example

    run_policy_example(
        setup=setup,
        policy=policy,
        frames=500,
        reset=reset,
        cameras=CAMERAS,
        task=RECORD_CONFIG["language_instruction"],
        repo_id="user/ant_crawl",
    )


if __name__ == "__main__":
    main()
