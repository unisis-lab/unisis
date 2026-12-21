"""Run the pinned upstream Genesis Microduck environment and its ONNX policy."""

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

UPSTREAM_REVISION = "8d69de4f0bf29495db973eee1dd138540d4adf74"
CAPTURE_OFFSET = (0.48, -0.64, 0.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True, help="Local microduck-rl-genesis checkout")
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--velocity", type=float, nargs=3, default=(0.3, 0, 0), metavar=("VX", "VY", "YAW"))
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("-v", "--vis", action="store_true")
    parser.add_argument("--keyboard", action="store_true", help="Viewer W/S: speed; A/D: turn; Space: stop")
    parser.add_argument("--screenshot", type=Path)
    parser.add_argument("--report", type=Path, default=Path("outputs/microduck/report.json"))
    parser.add_argument("--client", action=argparse.BooleanOptionalAction, default=False,
                        help="Stream upstream physics to UnisisRender using the shared sync plugin")
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds < 1:
        parser.error("--seconds must be finite and at least 1")
    if not all(math.isfinite(v) for v in args.velocity):
        parser.error("--velocity must be finite")
    if args.keyboard and not args.vis:
        parser.error("--keyboard requires --vis")
    upstream = args.upstream.expanduser().resolve()
    if not (upstream / "microduck/velocity_env.py").is_file():
        parser.error("Missing upstream checkout; see examples/robot/microduck/README.md")
    revision = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if revision != UPSTREAM_REVISION:
        parser.error(f"Expected upstream revision {UPSTREAM_REVISION}, got {revision}")
    if subprocess.check_output(["git", "-C", str(upstream), "status", "--porcelain", "--", "microduck", "policies"], text=True).strip():
        parser.error("Upstream physics or policies have local changes; use the pinned clean checkout")
    policy_path = upstream / "policies/velocity.onnx"
    if not policy_path.is_file():
        parser.error("Missing bundled velocity.onnx. This entrypoint never downloads models.")

    import importlib.metadata
    if importlib.metadata.version("genesis-world") != "1.2.2":
        parser.error("This upstream integration requires Genesis 1.2.2; run with --project profiles/microduck")
    import genesis as gs
    import numpy as np
    import onnxruntime as ort
    import torch

    sys.path.insert(0, str(upstream))
    from microduck.velocity_env import MicroduckVelocityEnv

    session = ort.InferenceSession(str(policy_path), providers=["CPUExecutionProvider"])
    if session.get_inputs()[0].shape[-1] != 61 or session.get_outputs()[0].shape[-1] != 14:
        raise ValueError("Expected the upstream 61-observation / 14-action contract")
    gs.init(backend=gs.gpu if args.gpu else gs.cpu, seed=0, logging_level="warning")
    # Keep the horizon above the frame while retaining the whole robot.
    camera_cfg = {"res": (1280, 960), "pos": tuple(np.array(CAPTURE_OFFSET) + (0, 0, 0.13)), "lookat": (0, 0, 0.13), "fov": 42} if args.screenshot else None
    env = None
    sync = None
    try:
        env = MicroduckVelocityEnv(num_envs=1, show_viewer=args.vis, demo=True, camera_cfg=camera_cfg)
        env.place((0, 0, 0.125))
        env.set_twist(*args.velocity)
        if args.client:
            from unisis.engine.config import load_default
            from unisis.engine.sync.plugin import UnitySyncPlugin

            service = load_default()["service"]
            sync = UnitySyncPlugin(host=service.host, port=service.port,
                                   mesh_http_port=service.mesh_http_port,
                                   mesh_url_host=service.mesh_url_host)
            if not sync.start():
                raise RuntimeError("Could not start UnisisRender sync service")
            sync.wrap_scene_step(env.scene)
            sync.register_entity_for_mesh(env.robot)
        command = np.array(args.velocity, dtype=float)
        if args.keyboard:
            from genesis.vis.keybindings import Key, KeyAction, Keybind

            def change_command(axis, increment):
                command[axis] = np.clip(command[axis] + increment, -0.4 if axis == 0 else -1, 0.4 if axis == 0 else 1)
                env.set_twist(*command)

            def stop_command():
                command[:] = 0
                env.set_twist(*command)

            env.scene.viewer.register_keybinds(
                *(Keybind(f"duck_{key.name.lower()}", key, KeyAction.PRESS,
                          callback=change_command, args=(axis, increment))
                  for key, axis, increment in ((Key.W, 0, 0.05), (Key.S, 0, -0.05), (Key.A, 2, 0.2), (Key.D, 2, -0.2))),
                Keybind("duck_stop", Key.SPACE, KeyAction.PRESS, callback=stop_command),
            )
        obs = env._compute_observations()
        start = env.robot.get_pos()[0].cpu().numpy().copy()
        min_height = float(start[2])
        max_tilt = 0.0
        steps = round(args.seconds / env.dt)
        for _ in range(steps):
            tick = time.monotonic()
            if sync is not None:
                # Send meshes on a late connection without changing the upstream
                # actuator model, observation packing, or policy control loop.
                sync.process_commands(env.scene)
            vector = obs["policy"].cpu().numpy()
            if vector.shape != (1, 61) or not np.isfinite(vector).all():
                raise RuntimeError("Invalid Microduck observation")
            action = session.run(None, {session.get_inputs()[0].name: vector})[0]
            if action.shape != (1, 14) or not np.isfinite(action).all():
                raise RuntimeError("Invalid Microduck policy action")
            obs, _, resets, _ = env.step(torch.as_tensor(action, device=env.device))
            if bool(resets.any()):
                raise RuntimeError("Upstream environment reset after an invalid physics state")
            height = float(env.base_pos[0, 2])
            tilt = math.degrees(math.acos(float((-env.projected_gravity[0, 2]).clamp(-1, 1))))
            min_height = min(min_height, height)
            max_tilt = max(max_tilt, tilt)
            if args.vis or args.client:
                time.sleep(max(0, env.dt - (time.monotonic() - tick)))
        end = env.robot.get_pos()[0].cpu().numpy()
        report = {
            "upstream_revision": revision, "backend": "genesis", "genesis_version": "1.2.2",
            "policy": "velocity.onnx", "control_hz": 1 / env.dt,
            "steps": steps, "velocity_command": args.velocity,
            "final_velocity_command": command.tolist(), "keyboard": args.keyboard,
            "displacement_m": (end - start).tolist(), "minimum_height_m": min_height,
            "maximum_tilt_deg": max_tilt, "fell": max_tilt > 70,
            "unisisrender_connected": bool(sync and sync.server.transport.is_connected()),
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
        if args.screenshot:
            from PIL import Image
            target = np.array([*end[:2], 0.13])
            env.cam.set_pose(pos=target + CAPTURE_OFFSET, lookat=target)
            rgb = env.cam.render(rgb=True)[0]
            args.screenshot.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.asarray(rgb)).save(args.screenshot)
        if report["fell"]:
            raise RuntimeError("Microduck fell during rollout; see the saved report")
    finally:
        if sync is not None:
            sync.stop()
        if env is not None:
            env.scene.destroy()
        gs.destroy()


if __name__ == "__main__":
    main()
