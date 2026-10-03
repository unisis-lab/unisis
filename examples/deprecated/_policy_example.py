"""Shared Python API setup for the archived policy examples (no CLI)."""

import time

import numpy as np

from unisis import Unisis


def run_policy_example(
    *,
    setup,
    policy,
    reset=None,
    cameras=(),
    task="",
    repo_id=None,
    frames=100,
    fps=60,
    scene_config=None,
    build_config=None,
):
    """Run one example episode; optionally record it with LeRobotDataset."""
    sim = Unisis(backend="genesis")
    sim.initialize()
    try:
        setup(sim)
        scene_options = {"show_viewer": True, **(scene_config or {})}
        sim.create_scene(**dict(scene_options, auto_build=False))

        def collect_state():
            observation = {}
            for entity in sim.get_entity_manager().get_all_entities():
                entity.update_from_backend()
                observation[f"entity_{entity.id}"] = {
                    "position": entity.position,
                    "rotation": entity.rotation,
                    "velocity": entity.velocity,
                }
            return observation

        def observation_state():
            state = collect_state()
            return [
                float(value)
                for key in sorted(state)
                for field in ("position", "rotation", "velocity")
                for value in np.asarray(state[key][field]).reshape(-1)
            ]

        if repo_id:
            sim.register_recorder(
                output_dir="outputs",
                repo_id=repo_id,
                task=task,
                fps=fps,
                record_timing="before",
                camera_configs=list(cameras),
                observation_state_provider=observation_state,
                backend_config={"use_videos": True},
            )
        sim.build_scene(**(build_config or {}))
        if reset:
            reset(sim)
        if repo_id:
            sim.start_recording_episode()
        try:
            for frame_index in range(frames):
                observation = collect_state()
                observation["_frame_index"] = frame_index
                observation["_episode_index"] = 0
                action = policy(sim, observation)
                if action is not None and len(action):
                    for entity in sim.get_entity_manager().get_all_entities():
                        if entity.type not in {"mjcf", "urdf"}:
                            continue
                        robot = entity.backend_entity
                        if robot is None or not hasattr(robot, "control_dofs_position"):
                            continue
                        indices = [
                            joint.dofs_idx_local[0]
                            for joint in robot.joints
                            if len(joint.dofs_idx_local)
                        ]
                        if indices:
                            targets = np.zeros(len(indices), dtype=np.float32)
                            count = min(len(action), len(indices))
                            targets[:count] = action[:count]
                            robot.control_dofs_position(targets, indices)
                if repo_id:
                    sim.set_recorder_action(action)
                sim.step()
                time.sleep(1 / fps)
        finally:
            if repo_id:
                print(f"Dataset saved to: {sim.finalize_recorder()}")
    finally:
        sim.close_scene()
