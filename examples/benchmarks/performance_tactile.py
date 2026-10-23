"""Benchmark batched tactile simulation and report its simulation-time frequency."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-B", "--n-envs", type=int, default=20)
    parser.add_argument(
        "--warmup", type=float, default=5.0, help="Warmup seconds after grasping."
    )
    parser.add_argument(
        "--duration", type=float, default=15.0, help="Recording seconds."
    )
    device_group = parser.add_mutually_exclusive_group()
    device_group.add_argument("--cpu", action="store_true", help="Use CPU.")
    device_group.add_argument("--gpu", action="store_true", help="Use GPU (default).")
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "output/benchmarks"
    )
    args = parser.parse_args()
    if args.n_envs < 1:
        parser.error("--n-envs must be positive")
    if not math.isfinite(args.warmup) or args.warmup < 0:
        parser.error("--warmup must be finite and nonnegative")
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration must be finite and positive")

    import genesis as gs
    import numpy as np
    from genesis.utils.misc import tensor_to_array

    from unisis import Unisis
    from unisis.engine.config import Device, RigidOptionsConfig, SimOptionsConfig

    try:
        import quadrants as runtime
    except ImportError:
        import taichi as runtime

    sim = Unisis(
        backend="genesis", device=Device.CPU if args.cpu else Device.GPU, service=None
    )
    sim.initialize(performance_mode=True, precision="32", logging_level="warning")
    dt = 0.002
    try:
        sim.add_entity({"id": "ground", "type": "plane"})
        franka = sim.add_entity(
            {
                "id": "franka",
                "type": "mjcf",
                "file": "xml/franka_emika_panda/panda.xml",
            }
        )
        target_object = sim.add_entity(
            {
                "id": "object",
                "type": "box",
                "size": [0.04, 0.04, 0.04],
                "position": [0.5, 0.0, 0.02],
                "density": 300.0,
                "collision": True,
                "surface_color": [0.65, 0.40, 0.20],
            }
        )
        sim.create_scene(
            auto_build=False,
            sim_options=SimOptionsConfig(dt=dt, substeps=4),
            rigid_options=RigidOptionsConfig(
                constraint_timeconst=0.01, box_box_detection=True
            ),
            show_viewer=False,
            show_FPS=False,
            enable_unity_sync=False,
            add_default_ground=False,
        )
        normal = (0.0, -1.0, 0.0)
        lo, hi = (-0.006, 0.0, 0.04), (0.008, 0.0, 0.05)
        handles = []
        for link in ("left_finger", "right_finger"):
            handle = sim.add_entity_sensor(
                franka,
                {
                    "type": "tactile",
                    "link": link,
                    "mode": "elastomer",
                    "layout": "grid_on_plane",
                    "grid_lo": lo,
                    "grid_hi": hi,
                    "normal": normal,
                    "nx": 8,
                    "ny": 8,
                    "probe_radius": 0.002,
                    "track_entity_id": ["object"],
                    "lambda_d": 5000.0,
                    "lambda_s": 4000.0,
                    "dilate_scale": 1.0,
                    "shear_scale": 1.0,
                    "n_sample_points": 1000,
                    "draw_debug": False,
                },
            )
            handles.append(handle)
        started = time.perf_counter()
        sim.build_scene(
            sync_entity_pose=True, n_envs=args.n_envs, env_spacing=(1.0, 1.0)
        )
        runtime.sync()
        build_seconds = time.perf_counter() - started

        def read_frame():
            # One batch frame includes BOTH sensors in EVERY environment.
            peaks = np.zeros((args.n_envs, 2))
            for index, handle in enumerate(handles):
                displacement = np.asarray(sim.get_sensor_output(handle)["displacement"])
                if (
                    displacement.size != args.n_envs * 64 * 3
                    or displacement.shape[-1] != 3
                    or not np.isfinite(displacement).all()
                ):
                    raise RuntimeError("Invalid 8 x 8 tactile frame.")
                displacement = displacement.reshape(args.n_envs, 64, 3)
                peaks[:, index] = np.linalg.norm(displacement, axis=-1).max(axis=1)
            return peaks

        robot = franka.backend_entity
        arm_dofs, finger_dofs = np.arange(7), np.arange(7, 9)
        robot.set_dofs_kp([100.0, 100.0], finger_dofs)
        robot.set_dofs_kv([10.0, 10.0], finger_dofs)
        hand = robot.get_link("hand")
        obj = target_object.backend_entity
        initial_pos = tensor_to_array(obj.get_pos()).reshape(args.n_envs, 3).copy()
        hover = initial_pos.astype(gs.np_float).copy()
        hover[:, 2] = 0.18
        grasp = hover.copy()
        grasp[:, 2] = 0.125
        lift = hover.copy()
        lift[:, 2] = 0.30
        quat = np.tile(
            np.array([0.0, 0.0, 1.0, 0.0], dtype=gs.np_float),
            (args.n_envs, 1),
        )
        qpos = robot.inverse_kinematics(
            link=hand, pos=hover, quat=quat, dofs_idx_local=arm_dofs
        )
        robot.set_qpos(qpos[:, arm_dofs], arm_dofs)
        robot.set_qpos(np.full((args.n_envs, 2), 0.04), finger_dofs)

        print(
            "Preparing grasp and compiling tactile updates (300 steps)...", flush=True
        )
        for step in range(300):
            if step < 40:
                target = hover
            elif step < 100:
                target = hover + (grasp - hover) * ((step - 39) / 60)
            elif step < 150:
                target = grasp
            elif step < 250:
                target = grasp + (lift - grasp) * ((step - 149) / 100)
            else:
                target = lift
            qpos = robot.inverse_kinematics(
                link=hand, pos=target, quat=quat, dofs_idx_local=arm_dofs
            )
            robot.control_dofs_position(qpos[:, arm_dofs], arm_dofs)
            robot.control_dofs_position(-0.03 if step >= 100 else 0.04, finger_dofs)
            sim.step()
            read_frame()
        runtime.sync()
        print(f"Warming up for {args.warmup:g} seconds...", flush=True)
        started = time.perf_counter()
        while time.perf_counter() - started < args.warmup:
            sim.step()
            read_frame()
        runtime.sync()

        print(f"Measuring tactile updates for {args.duration:g} seconds...", flush=True)
        frames = 0
        started = time.perf_counter()
        while time.perf_counter() - started < args.duration:
            sim.step()
            read_frame()
            frames += 1
        runtime.sync()
        elapsed = time.perf_counter() - started
        wall_clock_hz = frames / elapsed
        tactile_hz = 1.0 / dt
        final_pos = tensor_to_array(obj.get_pos()).reshape(args.n_envs, 3)
        if not np.isfinite(final_pos).all():
            raise RuntimeError("Non-finite object position.")
        result = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "backend": "genesis",
            "genesis_version": gs.__version__,
            "device": str(gs.device),
            "n_envs": args.n_envs,
            "dt": dt,
            "performance_mode": True,
            "build_seconds": build_seconds,
            "warmup_seconds": args.warmup,
            "requested_record_seconds": args.duration,
            "elapsed_seconds": elapsed,
            "steps": frames,
            "tactile_hz": tactile_hz,
            "total_fps": wall_clock_hz * args.n_envs,
        }
        args.output_dir.mkdir(parents=True, exist_ok=True)
        output = args.output_dir / f"tactile_{time.time_ns()}.json"
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
        print(f"Results: {output}")
    except KeyboardInterrupt:
        print("Simulation interrupted.")
    finally:
        sim.close_scene(sync_state=False)
        gs.destroy()


if __name__ == "__main__":
    main()
