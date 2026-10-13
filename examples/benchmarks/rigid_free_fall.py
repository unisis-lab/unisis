"""Unisis rigid-body demo: parallel boxes falling onto a plane."""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-B", "--n-envs", type=int, default=1)
    parser.add_argument("--count", type=int, default=9, help="Number of falling boxes.")
    parser.add_argument("--steps", type=int, default=400)
    device_group = parser.add_mutually_exclusive_group()
    device_group.add_argument("--cpu", action="store_true", help="Use CPU (default).")
    device_group.add_argument("--gpu", action="store_true", help="Use GPU.")
    parser.add_argument(
        "-v", "--vis", action="store_true", help="Show the Genesis viewer."
    )
    args = parser.parse_args()
    if args.n_envs < 1 or args.count < 1 or args.steps < 1:
        parser.error("--n-envs, --count, and --steps must be positive")

    import genesis as gs
    import numpy as np

    from unisis import Unisis
    from unisis.engine.config import Device, SimOptionsConfig

    try:
        import quadrants as runtime
    except ImportError:
        import taichi as runtime

    sim = Unisis(
        backend="genesis", device=Device.GPU if args.gpu else Device.CPU, service=None
    )
    sim.initialize(precision="32", logging_level="warning")
    try:
        sim.add_entity({"id": "ground", "type": "plane"})
        side = math.ceil(math.sqrt(args.count))
        boxes = []
        for i in range(args.count):
            col, row = i % side, i // side
            boxes.append(
                sim.add_entity(
                    {
                        "id": f"falling_box_{i}",
                        "type": "box",
                        "size": [0.12, 0.12, 0.12],
                        "position": [
                            0.3 * (col - (side - 1) / 2),
                            0.3 * (row - (side - 1) / 2),
                            0.65 + 0.12 * (i % 4),
                        ],
                        "density": 500.0,
                        "collision": True,
                        "surface_color": [0.3, 0.55, 0.9, 1.0],
                    }
                )
            )
        sim.create_scene(
            auto_build=False,
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(2.0, -2.0, 1.8),
                camera_lookat=(0.0, 0.0, 0.4),
                camera_fov=50,
            ),
            sim_options=SimOptionsConfig(dt=0.01, gravity=(0.0, 0.0, -9.81)),
            show_viewer=args.vis,
            enable_unity_sync=False,
            add_default_ground=False,
        )
        sim.build_scene(
            sync_entity_pose=True, n_envs=args.n_envs, env_spacing=(1.2, 1.2)
        )
        runtime.sync()

        def positions(box) -> np.ndarray:
            value = box.backend_entity.get_pos()
            if hasattr(value, "cpu"):
                value = value.cpu()
            if hasattr(value, "numpy"):
                value = value.numpy()
            return np.asarray(value, dtype=np.float64).reshape(-1, 3)

        initial_positions = [positions(box) for box in boxes]
        sim.step()  # Compile the step path before measuring.
        runtime.sync()
        started = time.perf_counter()
        for _ in range(args.steps):
            sim.step()
        runtime.sync()
        elapsed = time.perf_counter() - started

        final_positions = [positions(box) for box in boxes]
        final_z = np.concatenate([pos[:, 2] for pos in final_positions])
        finite = all(bool(np.isfinite(pos).all()) for pos in final_positions)
        fell = all(
            bool(np.all(final[:, 2] < initial[:, 2] - 0.25))
            for initial, final in zip(initial_positions, final_positions)
        )
        above_ground = bool(np.all(final_z > -0.02))
        check_fall = args.steps * 0.01 >= 0.3
        print(
            f"rigid_free_fall: backend=genesis device={gs.device} n_envs={args.n_envs} "
            f"boxes={args.count} steps={args.steps} elapsed={elapsed:.3f}s "
            f"env_fps={args.steps / elapsed:.1f} total_fps={args.steps * args.n_envs / elapsed:.1f}"
        )
        print(
            f"box_z_range=[{final_z.min():.3f}, {final_z.max():.3f}] "
            f"finite={finite} fell={fell} "
            f"above_ground={above_ground} fall_check={'required' if check_fall else 'diagnostic'}"
        )
        if not (finite and above_ground and (fell or not check_fall)):
            raise RuntimeError("Free-fall state check failed.")
    finally:
        sim.close_scene(sync_state=False)


if __name__ == "__main__":
    main()
