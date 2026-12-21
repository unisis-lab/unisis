"""
Example: record a dataset directly from Unisis using the recorder API.

This example:
1. Creates a Unisis simulator
2. Registers a recorder on the simulator
3. Starts an episode
4. Records data automatically on each sim.step()
5. Finalizes the dataset

Recorded dataset repo id:
    test/LerobotDataset

Usage:
    python examples/basic/record_lerobot.py
"""

import argparse
import math

from unisis import Unisis
from unisis.engine.config import Device

_BACKEND_ALIASES = {
    "g": "genesis",
    "genesis": "genesis",
    "n": "newton",
    "newton": "newton",
    "m": "mujoco",
    "mujoco": "mujoco",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Record a minimal LeRobot dataset (Genesis / Newton / MuJoCo)"
    )
    parser.add_argument(
        "-b",
        "--backend",
        choices=tuple(_BACKEND_ALIASES.keys()),
        default="g",
        metavar="g|n|m",
        help="Physics backend: g=genesis (default), n=newton, m=mujoco.",
    )
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--output", default="outputs")
    parser.add_argument("--repo-id", default="test/LerobotDataset")
    args = parser.parse_args()
    if args.frames <= 0:
        parser.error("--frames must be positive")
    backend = _BACKEND_ALIASES[args.backend]
    sim = Unisis(backend=backend, device=Device.CPU if args.cpu else None)
    sim.initialize()

    # Add a minimal static scene before create_scene().
    sim.add_entity(
        {
            "type": "plane",
            "position": [0.0, 0.0, 0.0],
        }
    )
    sim.add_entity(
        {
            "type": "box",
            "size": [0.1, 0.1, 0.1],
            "position": [0.4, 0.0, 0.1],
        }
    )
    sim.add_entity(
        {
            "type": "sphere",
            "radius": 0.06,
            "position": [-0.3, 0.1, 0.1],
        }
    )

    # Keep the scene unbuilt so register_recorder() can attach its scene camera.
    sim.create_scene(show_viewer=False, auto_build=False)

    sim.register_recorder(
        backend="lerobot",
        output_dir=args.output,
        repo_id=args.repo_id,
        task="Observe the box and sphere in the scene",
        fps=30,
        record_timing="after",
        camera_configs=[
            {
                "key": "front",
                "pos": (0.0, -2.0, 1.2),
                "lookat": (0.0, 0.0, 0.3),
                "res": (320, 240),
                "fov": 40,
                "output": ("rgb",),
            }
        ],
    )

    sim.build_scene()

    sim.start_recording_episode(
        episode=0,
        task="Observe the box and sphere in the scene",
    )

    steps = math.ceil(args.frames / (30 * sim.get_sim_dt_seconds()))
    for step_idx in range(steps):
        # There is no robot in this example, but the recorder still stores actions.
        action = [0.0, 0.0, 0.0, float(step_idx) / steps]
        sim.set_recorder_action(action)
        sim.step()

    num_frames = sim.stop_recording_episode()
    dataset_path = sim.finalize_recorder()
    sim.close_scene()

    print(f"[Example] Recorded {num_frames} frames")
    print(f"[Example] Dataset saved to: {dataset_path}")


if __name__ == "__main__":
    main()

"""
python -m lerobot.scripts.lerobot_dataset_viz \
  --repo-id test/LerobotDataset \
  --root outputs/test/LerobotDataset \
  --episode-index 0 \
  --mode local \
  --num-workers 0 \
  --tolerance-s 10 \
  --display-compressed-images false
"""
