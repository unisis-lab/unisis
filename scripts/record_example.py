"""
Example policy that records data in lerobot format.

Usage:
    # Run without recording
    uv run unisis eval scripts/record_example.py --repo-id user/my_dataset

    # Run with recording (uses RECORD_CONFIG from script)
    uv run unisis eval scripts/record_example.py --record --repo-id user/my_dataset

    # Override script language_instruction with CLI
    uv run unisis eval scripts/record_example.py --record --instruction "Pick up the red box" --repo-id user/my_dataset
"""

from unisis import Unisis
from typing import Any, Dict, List
import numpy as np


def setup(sim: Unisis) -> None:
    """
    Setup function - configure scene and entities.
    """
    # Add ground plane
    sim.add_entity({
        "type": "plane",
        "position": [0, 0, 0],
    })

    # Add a box to interact with
    sim.add_entity({
        "type": "box",
        "size": [0.1, 0.1, 0.1],
        "position": [0.5, 0, 0.1],
    })

    # Add a sphere
    sim.add_entity({
        "type": "sphere",
        "radius": 0.05,
        "position": [-0.5, 0, 0.1],
    })

    print("[Script] Added entities: plane, box, sphere")


def policy(sim: Unisis, obs: Dict[str, Any]) -> List[float]:
    """
    Policy function - called every frame.

    The observation 'obs' contains all entity states:
    - obs["entity_plane"]: ground plane
    - obs["entity_box"]: box entity
    - obs["entity_sphere"]: sphere entity

    Each entity has:
    - position: [x, y, z]
    - rotation: [qw, qx, qy, qz] (quaternion)
    - velocity: [vx, vy, vz]

    Returns:
        Action list (7-DOF for robot joints)
    """
    # Get entity states from observation
    box_obs = obs.get("entity_box", {})
    box_pos = box_obs.get("position", [0, 0, 0])
    box_vel = box_obs.get("velocity", [0, 0, 0])

    sphere_obs = obs.get("entity_sphere", {})
    sphere_pos = sphere_obs.get("position", [0, 0, 0])

    # Print observation every 100 frames
    frame_idx = obs.get("_frame_index", 0)
    if frame_idx % 100 == 0:
        print(f"[Policy] Frame {frame_idx}")
        print(f"  Box position: {box_pos}")
        print(f"  Box velocity: {box_vel}")
        print(f"  Sphere position: {sphere_pos}")

    # Simple policy: move towards the box
    # Target: box position, action: velocity command
    target_pos = box_pos

    # Generate smooth sinusoidal motion
    t = frame_idx * 0.01
    action = [
        0.1 * np.sin(t),                    # Joint 1 - oscillate left-right
        0.1 * np.cos(t) * 0.5,              # Joint 2 - oscillate forward-back
        0.05 * np.sin(t * 2),               # Joint 3
        target_pos[0] * 0.1,                # Joint 4 - follow box x
        target_pos[1] * 0.1,                # Joint 5 - follow box y
        target_pos[2] * 0.1,                # Joint 6 - follow box z
        0.0,                                # Joint 7
    ]

    return action


# Recording configuration - can be overridden by CLI arguments
RECORD_CONFIG = {
    "language_instruction": "Push the box towards the sphere",
}

# Optional: Camera configuration for multi-view recording
CAMERAS = [
    {
        "key": "observation.images",
        "pos": (0, -2, 1.5),
        "lookat": (0, 0, 0.5),
        "res": (640, 480),
        "fov": 40,
    },
]


if __name__ == "__main__":
    # Test policy standalone
    print("This script should be run with: uv run unisis eval scripts/record_example.py")
    print("Use --record flag to enable recording")
