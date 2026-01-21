"""
Example policy script for unisis eval.
This script demonstrates how to write a policy that can be run with:
    uv run unisis eval scripts/my_policy.py
    uv run unisis eval scripts/my_policy.py --record --repo-id user/my_dataset

The script can define:
- setup(sim): Configure scene and entities
- policy(sim, obs): Policy function called every frame
- reset(sim): Called at the start of each episode
- RECORD_CONFIG: Optional recording configuration
"""

from unisis import Unisis
from typing import Any, Dict, List


def setup(sim: Unisis) -> None:
    """
    Setup function - called after sim is created and initialized.
    Use this to add entities and configure the scene.

    Args:
        sim: Unisis simulator instance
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

    # Add a sphere - initial position higher to see movement better
    sim.add_entity({
        "type": "sphere",
        "radius": 0.05,
        "position": [-0.5, 0, 0.3],
    })

    print("[Script] Added entities: plane, box, sphere")


def policy(sim: Unisis, obs: Dict[str, Any]) -> List[float]:
    """
    Policy function - called every frame.

    Args:
        sim: Unisis simulator instance
        obs: Observation dictionary containing entity states:
            - obs["entity_plane"]: ground plane
            - obs["entity_box"]: box entity
            - obs["entity_sphere"]: sphere entity

    Returns:
        Action list (7-DOF for robot joints)
    """
    # Get all entity IDs to understand the scene
    entity_ids = [k for k in obs.keys() if k.startswith("entity_")]
    print(f"[Policy] Observed entities: {entity_ids}")

    # Find box entity in observations
    box_obs = obs.get("entity_box", {})
    box_pos = box_obs.get("position", [0, 0, 0])
    print(f"[Policy] Box position: {box_pos}")

    # Example: Simple periodic motion
    t = obs.get("_frame_index", 0)
    import numpy as np
    action = [
        0.1 * np.sin(t * 0.1),  # Joint 1
        0.1 * np.cos(t * 0.1),  # Joint 2
        0.0,                     # Joint 3
        0.0,                     # Joint 4
        0.0,                     # Joint 5
        0.0,                     # Joint 6
        0.0,                     # Joint 7
    ]

    return action


def reset(sim: Unisis) -> None:
    """
    Optional reset function - called when episode starts.

    Args:
        sim: Unisis simulator instance
    """
    print("[Script] Episode reset")


# Optional: Recording configuration
# These can be overridden by CLI arguments
RECORD_CONFIG = {
    "language_instruction": "Manipulate the objects on the table",
}

# Optional: Camera configuration for multi-view recording
# Each camera has: key, pos, lookat, res, fov
CAMERAS = [
    {
        "key": "observation.images",
        "pos": (0, -1.5, 1.0),  # Front view - closer
        "lookat": (0, 0, 0.3),
        "res": (640, 480),
        "fov": 45,
    },
    {
        "key": "observation.images.top",
        "pos": (0, 0, 2.5),  # Top view
        "lookat": (0, 0, 0),
        "res": (640, 480),
        "fov": 50,
    },
    {
        "key": "observation.images.side",
        "pos": (1.5, 0, 0.8),  # Side view - lower
        "lookat": (0, 0, 0.3),
        "res": (640, 480),
        "fov": 45,
    },
]
