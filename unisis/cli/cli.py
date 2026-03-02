"""
Unisis CLI - Command line interface for simulation and evaluation.
"""

import argparse
import importlib.util
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from unisis import Unisis
from unisis.engine.config import Device, load_default
from unisis.engine.data.exporters import LerobotExporter
from unisis.engine.data.recorder import DataRecorder


def _apply_action_to_entities(
    sim: Unisis, action: List[float], frame_idx: int = 0
) -> None:
    """
    Apply action to controllable entities (MJCF/URDF robots).

    Args:
        sim: Unisis simulator instance
        action: List of joint position commands
        frame_idx: Current frame index for debug output
    """
    entities = sim.get_entity_manager().get_all_entities()
    for entity in entities:
        if entity.type in ["mjcf", "urdf"]:
            backend = entity.backend_entity
            if backend is None:
                continue

            # Check if entity has controllable DOFs
            if not hasattr(backend, "joints"):
                continue

            # Collect DOF indices and map action to joints
            dofs_idx = []
            joint_names = []
            for joint in backend.joints:
                if hasattr(joint, "dofs_idx_local") and len(joint.dofs_idx_local) > 0:
                    dofs_idx.append(joint.dofs_idx_local[0])
                    joint_names.append(
                        joint.name
                        if hasattr(joint, "name")
                        else f"joint_{len(dofs_idx)}"
                    )

            if len(dofs_idx) == 0:
                continue

            # Debug: print action info at frame 0 and every 50 frames
            if frame_idx < 3 or frame_idx % 50 == 0:
                print(
                    f"[Action] Frame {frame_idx}: {len(action)} values, {len(dofs_idx)} DOFs"
                )
                print(f"[Action]   action[:3]={list(action[:3])}")
                print(f"[Action]   action[-3:]={list(action[-3:])}")

            # Apply action to joints
            try:
                import numpy as np

                # Pad action if needed, or truncate if too long
                action_array = np.array(action, dtype=np.float32)
                if len(action_array) < len(dofs_idx):
                    # Pad with zeros
                    action_array = np.pad(
                        action_array, (0, len(dofs_idx) - len(action_array))
                    )
                elif len(action_array) > len(dofs_idx):
                    # Truncate
                    action_array = action_array[: len(dofs_idx)]

                # Apply position control
                if hasattr(backend, "control_dofs_position"):
                    backend.control_dofs_position(action_array, dofs_idx)
            except Exception as e:
                print(f"[Action] Error applying control: {e}")


def validate_repo_id(repo_id: str) -> bool:
    """Validate repo-id format (namespace/repo_name)."""
    pattern = r"^[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+$"
    return bool(re.match(pattern, repo_id))


def create_parser() -> argparse.ArgumentParser:
    """Create argument parser."""
    parser = argparse.ArgumentParser(
        prog="unisis",
        description="Unisis - Unified simulation framework for embodied intelligence",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--version",
        action="version",
        version="%(prog)s 0.1.0",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Eval command
    _add_eval_command(subparsers)

    return parser


def _add_eval_command(subparsers) -> argparse.ArgumentParser:
    """Add eval command to subparsers."""
    parser = subparsers.add_parser(
        "eval",
        help="Evaluate a policy/script in simulation",
        description="""
Examples:
  # Run a policy script
  uv run unisis eval examples/my_policy.py

  # Run with recording enabled
  uv run unisis eval examples/my_policy.py --record

  # Record to custom output
  uv run unisis eval examples/my_policy.py --record --output my_data --episode 1

  # Run with custom episode length
  uv run unisis eval examples/my_policy.py --frames 500

  # Use remote LeRobot policy (start server first in another terminal):
  #   Terminal 1: uv run python examples/lerobot_policy_server.py --port 50051
  #   Terminal 2: uv run unisis eval examples/my_policy.py --remote-policy localhost:50051
        """,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Positional: script to run
    parser.add_argument(
        "script",
        type=str,
        help="Python script to run (file path or module name)",
    )

    parser.add_argument(
        "--cpu",
        action="store_true",
        default=False,
        help="Run on CPU forcefully (default: False, run on GPU if available)",
    )

    parser.add_argument(
        "--headless",
        action="store_true",
        default=False,
        help="Run without GUI viewer (default: False, show viewer)",
    )
    parser.add_argument(
        "--unity",
        dest="unity",
        action="store_true",
        default=False,
        help="Run with Unity sync (default: False)",
    )

    # Recording options
    parser.add_argument(
        "--record",
        action="store_true",
        help="Enable recording of the episode",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        help="Dataset name in format 'namespace/repo_name' (e.g., 'user/my_dataset')",
    )
    parser.add_argument(
        "--instruction",
        type=str,
        default="",
        help="Language instruction for the task (used if recording)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=60,
        help="Simulation FPS (default: 60)",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=100,
        help="Number of frames to run (default: 100)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs",
        help="Output directory for recordings (default: outputs)",
    )
    parser.add_argument(
        "--episode",
        type=int,
        default=0,
        help="Starting episode number (default: 0)",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=1,
        help="Number of episodes to run (default: 1)",
    )

    parser.add_argument(
        "--remote-policy",
        type=str,
        default=None,
        metavar="HOST:PORT",
        help="Use remote policy server (e.g. localhost:50051). Start server with: uv run python examples/lerobot_policy_server.py --port 50051",
    )

    return parser


def _load_script(script_path: str) -> Dict[str, Any]:
    """
    Load a script and get its functions and config.

    Args:
        script_path: Path to Python script

    Returns:
        Dictionary with keys: setup, policy, reset, record_config, cameras, scene_config, build_config
    """
    script_file = Path(script_path)

    if script_file.exists():
        # Load from file
        spec = importlib.util.spec_from_file_location("policy_script", script_file)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load script: {script_path}")

        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    else:
        # Try as module name
        try:
            module = importlib.import_module(script_path)
        except ImportError:
            raise ImportError(f"Cannot find script or module: {script_path}")

    return {
        "setup": getattr(module, "setup", None),
        "policy": getattr(module, "policy", None),
        "reset": getattr(module, "reset", None),
        "record_config": getattr(module, "RECORD_CONFIG", None),
        "cameras": getattr(module, "CAMERAS", None),
        "scene_config": getattr(module, "SCENE_CONFIG", None),
        "build_config": getattr(module, "BUILD_CONFIG", None),
    }


def _build_observation_state(obs: Dict[str, Any]) -> List[float]:
    """
    Build a flat state vector from collect_state() entity_* entries for LeRobot observation.state.
    Order: entities sorted by id; each entity contributes position(3), rotation(3 or 4), velocity(3).
    """
    out: List[float] = []
    keys = sorted(k for k in obs if k.startswith("entity_"))
    for k in keys:
        v = obs[k]
        if not isinstance(v, dict):
            continue
        for field in ("position", "rotation", "velocity"):
            x = v.get(field)
            if x is None:
                continue
            if hasattr(x, "tolist"):
                out.extend(x.tolist())
            elif isinstance(x, (list, tuple)):
                out.extend(float(z) for z in x)
            else:
                out.append(float(x))
    return out


def _default_run_policy(sim: Unisis, obs: Dict[str, Any]) -> List[float]:
    """
    Default policy: returns zero actions.

    Args:
        sim: Unisis simulator instance
        obs: Observation dictionary

    Returns:
        Action list (7-DOF zero vector)
    """
    return [0.0] * 7


def cmd_eval(args: argparse.Namespace) -> int:
    """
    Execute eval command.

    Args:
        args: Parsed command line arguments

    Returns:
        Exit code (0 for success, 1 for error)
    """

    if args.frames <= 0:
        args.frames = sys.maxsize

    print("[Unisis] Starting evaluation")
    print(f"[Unisis] Script: {args.script}, Frames: {args.frames}")

    # Load script for setup, policy, and record config
    script_data = {}
    script_setup = None
    script_policy = None
    script_reset = None
    script_record_config = None
    script_cameras = None
    script_scene_config = None
    script_build_config = None

    try:
        script_data = _load_script(args.script)
        script_setup = script_data["setup"]
        script_policy = script_data["policy"]
        script_reset = script_data["reset"]
        script_record_config = script_data["record_config"]
        script_cameras = script_data["cameras"]
        script_scene_config = script_data.get("scene_config")
        script_build_config = script_data.get("build_config")

        print(f"[Unisis] Loaded script: {args.script}")
        if script_setup:
            print("[Unisis] Script has setup function")
        if script_policy:
            print("[Unisis] Script has policy function")
        if script_record_config:
            print("[Unisis] Script has RECORD_CONFIG")
        if script_cameras:
            print(f"[Unisis] Script has {len(script_cameras)} camera(s) configured")
        if script_scene_config:
            print("[Unisis] Script has SCENE_CONFIG")
        if script_build_config:
            print("[Unisis] Script has BUILD_CONFIG")
    except ImportError as e:
        print(f"[Unisis] Error: Could not load script: {e}")
        return 1

    # Merge record config: CLI args override script config
    language_instruction = args.instruction
    if script_record_config:
        if "language_instruction" in script_record_config:
            language_instruction = script_record_config["language_instruction"]
            print(f"[Unisis] Using script language_instruction: {language_instruction}")

    # Setup recorder if enabled
    recorder: Optional[DataRecorder] = None
    if args.record:
        # Validate repo-id format
        if not validate_repo_id(args.repo_id):
            print(f"[Unisis] Error: Invalid repo-id '{args.repo_id}'")
            print("[Unisis] Repo-id must be in format 'namespace/repo_name'")
            print("[Unisis] Example: --repo-id user/my_dataset")
            return 1

        print(f"[Unisis] Repo-id: {args.repo_id}")

        # Use a temporary directory for recording, will be exported to lerobot format
        temp_dir = os.path.join(args.output, ".temp_recording")
        recorder = DataRecorder(
            output_dir=temp_dir,
            max_frames=args.frames,
            language_instruction=language_instruction,
            save_interval=999999,  # Disable auto-flush, only export at end
        )
        print(f"[Unisis] Recording enabled (language: {language_instruction})")

    cfg = load_default()
    service_config = cfg["service"] if args.unity else None

    try:
        backend_device = Device.CPU if args.cpu else None

        # Create simulator
        sim = Unisis(
            backend="genesis",  # TODO: configurable later
            service=service_config,
            device=backend_device,
        )

        print(f"[Unisis] Created simulator with {sim.get_backend().name} backend")

        # Initialize
        try:
            sim.initialize()
            sim.start_sync()
        except RuntimeError as e:
            print(f"[Unisis] Error: {e}")
            print("[Unisis] Try installing genesis: pip install unisis[genesis]")
            return 1

        # Call script setup function if defined (for entities, scene setup, etc.)
        if script_setup:
            print("[Unisis] Running script setup...")
            script_setup(sim)
            print("[Unisis] Script setup complete")
        else:
            print("[Unisis] Warning: Script has no setup function, scene may be empty")

        # Setup cameras: use script CAMERAS if defined, else fallback to CLI args
        cameras = []  # List of (camera_obj, video_key)
        if script_cameras is not None:
            # Use script-defined cameras
            print(f"[Unisis] Setting up {len(script_cameras)} camera(s) from script...")
            for i, cam_cfg in enumerate(script_cameras):
                cam_key = cam_cfg.get("key", f"camera_{i}")
                print(f"[Unisis]  Camera {i}: key={cam_key}, pos={cam_cfg.get('pos')}")

        # Open scene (without build, we'll add cameras first)
        scene_kwargs = {}
        if isinstance(script_scene_config, dict):
            scene_kwargs.update(script_scene_config)
        # CLI headless flag always wins
        scene_kwargs["show_viewer"] = not args.headless
        scene_kwargs["auto_build"] = False
        sim.create_scene(**scene_kwargs)

        # Add cameras before build
        scene = sim.get_scene()
        camera_configs = {}  # video_key -> {width, height, channels}
        if script_cameras:
            for i, cam_cfg in enumerate(script_cameras):
                try:
                    cam_key = cam_cfg.get("key", f"camera_{i}")
                    res = cam_cfg.get("res", (640, 480))
                    camera_obj = scene.add_camera(
                        pos=cam_cfg.get("pos", (0, -2, 1)),
                        lookat=cam_cfg.get("lookat", (0, 0, 0.5)),
                        res=res,
                        fov=cam_cfg.get("fov", 40),
                    )
                    cameras.append((camera_obj, cam_key))
                    camera_configs[cam_key] = {
                        "width": res[0],
                        "height": res[1],
                        "channels": 3,  # Default to RGB
                    }
                    print(f"[Unisis] Camera added: key={cam_key}, res={res}")
                except Exception as e:
                    print(f"[Unisis] Warning: Failed to add camera {i}: {e}")

        print(f"[Unisis] Total cameras: {len(cameras)}")

        # Now build the scene
        build_kwargs = {}
        if isinstance(script_build_config, dict):
            build_kwargs.update(script_build_config)
        sim.build_scene(**build_kwargs)
        print("[Unisis] Scene opened and built")

        # Set up state collector
        def collect_state() -> Dict[str, Any]:
            state = {}
            entities = sim.get_entity_manager().get_all_entities()
            for entity in entities:
                entity.update_from_backend()
                state[f"entity_{entity.id}"] = {
                    "position": entity.position,
                    "rotation": entity.rotation,
                    "velocity": entity.velocity,
                }
            return state

        # Start recording if enabled
        if recorder:
            recorder.set_state_callback(collect_state)
            recorder.set_action_callback(lambda: [0.0] * 7)  # Placeholder
            recorder.start(episode=args.episode)

        # Run episodes loop
        frame_interval = 1.0 / args.fps
        total_episodes = args.num_episodes
        starting_episode = args.episode

        # Track actual FPS across all episodes for lerobot export
        all_episode_elapsed = 0.0
        all_episode_frames = 0

        # Determine policy function to use (remote server or script policy)
        if getattr(args, "remote_policy", None):
            from unisis.learning import RemotePolicyClient

            remote_spec = args.remote_policy.strip()
            if ":" in remote_spec:
                host, port_str = remote_spec.rsplit(":", 1)
                host = host or "localhost"
                port = int(port_str)
            else:
                host = remote_spec or "localhost"
                port = 50051
            remote_client = RemotePolicyClient(host=host, port=port)
            if not remote_client.ready():
                print(
                    f"[Unisis] Error: Remote policy server not running at {host}:{port}."
                )
                print(
                    f"         Start it first: uv run python examples/lerobot_policy_server.py --port {port}"
                )
                return 1
            print(f"[Unisis] Using remote policy at {host}:{port}")
            # Inject language instruction for remote LeRobot policy (e.g. SmolVLA)
            _remote_instruction = getattr(args, "instruction", "") or (
                (script_record_config or {}).get("language_instruction", "")
            )

            def _remote_policy_fn(sim, obs: Dict[str, Any]) -> List[float]:
                obs_send = dict(obs)
                if _remote_instruction and "language_instruction" not in obs_send:
                    obs_send["language_instruction"] = _remote_instruction
                try:
                    return remote_client.get_action(obs_send)
                except Exception as e:
                    details = e.details() if hasattr(e, "details") else str(e)
                    print(f"[Unisis] Error: Remote policy call failed: {details}")
                    print(
                        "         Is the policy server still running? Stop eval (Ctrl+C) and restart the server if needed."
                    )
                    raise SystemExit(1) from e

            policy_fn = _remote_policy_fn
            use_remote_policy = True
            remote_instruction = _remote_instruction
        else:
            policy_fn = script_policy if script_policy else _default_run_policy
            use_remote_policy = False
            remote_instruction = ""

        for episode_idx in range(total_episodes):
            current_episode = starting_episode + episode_idx
            print(f"[Unisis] Starting episode {current_episode + 1}/{total_episodes}")

            # Call script reset function if defined
            if script_reset:
                script_reset(sim)

            # episode_video_paths maps camera_key -> video_path
            episode_video_paths = {}

            if cameras and args.record:
                # Start camera recording for this episode
                # Save to repo-id videos directory (lerobot format: videos/{video_key}/chunk-XXX/file-XXX.mp4)
                repo_videos_dir = os.path.join(args.output, args.repo_id, "videos")
                os.makedirs(repo_videos_dir, exist_ok=True)

                chunk_idx = current_episode // 1000
                file_idx = current_episode % 1000

                for camera_obj, cam_key in cameras:
                    # Use lerobot v3 format: videos/{video_key}/chunk-XXX/file-XXX.mp4
                    episode_video_path = os.path.join(
                        repo_videos_dir,
                        cam_key,
                        f"chunk-{chunk_idx:03d}",
                        f"file-{file_idx:03d}.mp4",
                    )
                    os.makedirs(os.path.dirname(episode_video_path), exist_ok=True)
                    try:
                        camera_obj.start_recording()
                        episode_video_paths[cam_key] = episode_video_path
                        print(f"[Unisis] Camera '{cam_key}' recording started")
                    except Exception as e:
                        print(
                            f"[Unisis] Warning: Failed to start camera '{cam_key}': {e}"
                        )

            # Reset frame counter for each episode
            frame_start_time = time.time()
            for frame_idx in range(args.frames):
                start_time = time.time()

                # Collect observation
                obs = collect_state()

                # Assemble observation for LeRobot/remote: state, images, language_instruction
                obs.setdefault("observation", {})
                obs["observation"]["state"] = _build_observation_state(obs)
                if use_remote_policy and remote_instruction:
                    obs["language_instruction"] = remote_instruction

                # Cameras: render and optionally fill observation.images for remote policy; when recording, add video paths
                if cameras:
                    obs["observation"].setdefault("images", {})
                    for cam_index, (camera_obj, cam_key) in enumerate(cameras):
                        try:
                            camera_obj.render()
                            if args.record and cam_key in episode_video_paths:
                                if "videos" not in obs:
                                    obs["videos"] = {}
                                obs["videos"][cam_key] = episode_video_paths[cam_key]
                            # Get current frame pixels for remote policy (SmolVLA expects camera1/camera2/camera3)
                            img = None
                            if hasattr(camera_obj, "get_image"):
                                img = camera_obj.get_image()
                            elif hasattr(camera_obj, "get_frame"):
                                img = camera_obj.get_frame()
                            if img is not None:
                                key = (
                                    f"camera{cam_index + 1}"
                                    if cam_index < 3
                                    else cam_key
                                )
                                if hasattr(img, "tolist"):
                                    obs["observation"]["images"][key] = img.tolist()
                                elif isinstance(img, (list, tuple)):
                                    obs["observation"]["images"][key] = list(img)
                                else:
                                    obs["observation"]["images"][key] = img
                        except Exception as e:
                            pass  # Silent fail for camera

                # Add frame and episode index to observation
                obs["_frame_index"] = frame_idx
                obs["_episode_index"] = current_episode

                # Get action from policy
                action = policy_fn(sim, obs)

                # Apply action to controllable entities (MJCF/URDF robots)
                if action is not None and len(action) > 0:
                    _apply_action_to_entities(sim, action, frame_idx)

                # Record frame if enabled
                if recorder:
                    has_images = "images" in obs
                    obs_copy = obs.copy()
                    obs_copy["images_keys"] = (
                        list(obs.get("images", {}).keys()) if has_images else []
                    )
                    if frame_idx < 3:
                        print(
                            f"[Unisis] Frame {frame_idx}: obs keys={list(obs.keys())}, has_images={has_images}"
                        )
                    recorder.record_frame(observation=obs, action=action)

                # Step simulation
                sim.step_scene()

                # Print progress
                if (frame_idx + 1) % 50 == 0:
                    print(f"[Unisis] Frame {frame_idx + 1}/{args.frames}")

                # Control frame rate
                elapsed = time.time() - start_time
                sleep_time = max(0, frame_interval - elapsed)
                if sleep_time > 0:
                    time.sleep(sleep_time)

            # End of episode - save all cameras
            if cameras and args.record:
                # Calculate actual FPS based on elapsed time
                episode_elapsed = time.time() - frame_start_time
                actual_fps = (
                    args.frames / episode_elapsed if episode_elapsed > 0 else args.fps
                )

                # Accumulate for overall FPS calculation
                all_episode_elapsed += episode_elapsed
                all_episode_frames += args.frames

                print(f"[Unisis] Episode FPS: {actual_fps:.1f} (target: {args.fps})")

                for camera_obj, cam_key in cameras:
                    if cam_key in episode_video_paths:
                        try:
                            camera_obj.stop_recording(
                                save_to_filename=episode_video_paths[cam_key],
                                fps=actual_fps,  # Use actual FPS
                            )
                            print(
                                f"[Unisis] Camera '{cam_key}' video saved at {actual_fps:.1f} FPS"
                            )
                        except Exception as e:
                            print(
                                f"[Unisis] Warning: Failed to save camera '{cam_key}': {e}"
                            )

            # Stop recorder for this episode
            if recorder:
                num_frames = recorder.stop()
                print(
                    f"[Unisis] Episode {current_episode} complete: {num_frames} frames"
                )

            # Restart for next episode (except last)
            if recorder and episode_idx < total_episodes - 1:
                recorder.start(episode=current_episode + 1)

        # Export all episodes to lerobot format (each episode separately)
        if recorder:
            print(f"[Unisis] Exporting {total_episodes} episodes to lerobot format...")

            # Get all episode directories
            temp_dir = os.path.join(args.output, ".temp_recording")

            # Collect all video keys from cameras
            video_keys = (
                [cam_key for _, cam_key in cameras]
                if cameras
                else ["observation.images"]
            )

            total_episodes_so_far = 0
            total_frames_so_far = 0

            for ep_idx in range(starting_episode, starting_episode + total_episodes):
                episode_dir = os.path.join(temp_dir, f"episode_{ep_idx}")
                frames_file = os.path.join(episode_dir, "frames.jsonl")

                if os.path.exists(frames_file):
                    # Load frames from this episode
                    import json

                    episode_frames = []
                    with open(frames_file, "r") as f:
                        for line in f:
                            line = line.strip()
                            if line:
                                episode_frames.append(json.loads(line))

                    if episode_frames:
                        # Find video paths for all cameras in this episode
                        chunk_idx = ep_idx // 1000
                        file_idx = ep_idx % 1000
                        video_paths = {}

                        for video_key in video_keys:
                            vp = os.path.join(
                                args.output,
                                args.repo_id,
                                "videos",
                                video_key,
                                f"chunk-{chunk_idx:03d}",
                                f"file-{file_idx:03d}.mp4",
                            )
                            if os.path.exists(vp):
                                video_paths[video_key] = vp

                        # First episode is not append, subsequent ones are append
                        is_append = ep_idx > starting_episode

                        # Calculate overall actual FPS from all episodes so far
                        overall_actual_fps = (
                            all_episode_frames / all_episode_elapsed
                            if all_episode_elapsed > 0
                            else args.fps
                        )

                        exporter = LerobotExporter()
                        exporter.export_multi_camera(
                            episode_frames,
                            output_dir=args.output,
                            repo_id=args.repo_id,
                            fps=overall_actual_fps,
                            video_paths=video_paths,
                            episode_index=ep_idx,
                            append=is_append,
                            total_episodes_so_far=total_episodes_so_far,
                            total_frames_so_far=total_frames_so_far,
                            camera_configs=camera_configs,
                        )
                        print(
                            f"[Unisis] Exported episode {ep_idx} with {len(episode_frames)} frames"
                        )

                        total_episodes_so_far += 1
                        total_frames_so_far += len(episode_frames)

            # Clean up temporary recording directory
            if os.path.exists(temp_dir):
                import shutil

                shutil.rmtree(temp_dir)
                print("[Unisis] Cleaned up temporary recording directory")

            print(
                f"[Unisis] Exported {total_episodes} episodes to {args.output}/{args.repo_id}"
            )

        # Cleanup
        sim.close_scene()
        print("[Unisis] Evaluation complete")

        return 0

    except Exception as e:
        print(f"[Unisis] Error during evaluation: {e}")
        import traceback

        traceback.print_exc()
        return 1


def main() -> int:
    """Main entry point."""
    parser = create_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return 0

    if args.command == "eval":
        return cmd_eval(args)
    else:
        print(f"Unknown command: {args.command}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
