"""
Example: record a dataset directly from Unisis using the new recorder API.

This example does not use the CLI recording path. Instead it:
1. Creates a Unisis simulator
2. Registers a recorder on the simulator
3. Starts an episode
4. Records data automatically on each sim.step()
5. Finalizes the dataset

Recorded dataset repo id:
    test/LerobotDataset

Usage:
    python examples/deprecated/record_with_registered_recorder.py
"""

from unisis import Unisis


def main() -> None:
    sim = Unisis(backend="genesis")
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
        output_dir="outputs",
        repo_id="test/LerobotDataset",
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

    for step_idx in range(60):
        # There is no robot in this example, but the recorder still stores actions.
        action = [0.0, 0.0, 0.0, float(step_idx) / 60.0]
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
