"""Unisis rigid-body demo: a short tower of boxes settling under gravity."""

from __future__ import annotations

import argparse
import sys
import time
from colorsys import hsv_to_rgb
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-B", "--n-envs", type=int, default=1)
    parser.add_argument(
        "--count", type=int, default=5, help="Number of boxes in the tower."
    )
    parser.add_argument("--steps", type=int, default=600)
    device_group = parser.add_mutually_exclusive_group()
    device_group.add_argument("--cpu", action="store_true", help="Use CPU (default).")
    device_group.add_argument("--gpu", action="store_true", help="Use GPU.")
    parser.add_argument(
        "-v", "--vis", action="store_true", help="Show the Genesis viewer."
    )
    args = parser.parse_args()
    if args.n_envs < 1 or args.count < 2 or args.steps < 1:
        parser.error(
            "--n-envs and --steps must be positive; --count must be at least 2"
        )

    import genesis as gs
    import numpy as np

    from unisis import Unisis
    from unisis.engine.config import (
        Device,
        RigidOptionsConfig,
        SimOptionsConfig,
    )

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
        size = 0.08
        boxes = [
            sim.add_entity(
                {
                    "id": f"box_{i}",
                    "type": "box",
                    "size": [size, size, size],
                    "position": [0.0, 0.0, size * (i + 0.5) + 0.002 * i],
                    "density": 500.0,
                    "collision": True,
                    "surface_color": hsv_to_rgb(i / args.count, 0.75, 0.9),
                }
            )
            for i in range(args.count)
        ]
        sim.create_scene(
            auto_build=False,
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(2.0, -2.0, 2.2),
                camera_lookat=(0.0, 0.0, 0.45),
                camera_fov=45,
            ),
            sim_options=SimOptionsConfig(dt=0.01, gravity=(0.0, 0.0, -9.81)),
            rigid_options=RigidOptionsConfig(box_box_detection=True),
            show_viewer=args.vis,
            enable_unity_sync=False,
            add_default_ground=False,
        )
        sim.build_scene(
            sync_entity_pose=True, n_envs=args.n_envs, env_spacing=(0.8, 0.8)
        )
        runtime.sync()

        def positions() -> list[np.ndarray]:
            result = []
            for box in boxes:
                value = box.backend_entity.get_pos()
                if hasattr(value, "cpu"):
                    value = value.cpu()
                if hasattr(value, "numpy"):
                    value = value.numpy()
                result.append(np.asarray(value, dtype=np.float64).reshape(-1, 3))
            return result

        sim.step()  # Compile the step path before measuring.
        runtime.sync()
        started = time.perf_counter()
        for _ in range(args.steps):
            sim.step()
        runtime.sync()
        elapsed = time.perf_counter() - started

        final_pos = positions()
        finite = all(bool(np.isfinite(pos).all()) for pos in final_pos)
        all_above_ground = all(bool(np.all(pos[:, 2] > -0.02)) for pos in final_pos)
        z_values = np.concatenate([pos[:, 2] for pos in final_pos])
        plausible_height = bool(z_values.max() < size * args.count + 0.5)
        print(
            f"rigid_stack: backend=genesis device={gs.device} n_envs={args.n_envs} "
            f"boxes={args.count} steps={args.steps} elapsed={elapsed:.3f}s "
            f"env_fps={args.steps / elapsed:.1f} total_fps={args.steps * args.n_envs / elapsed:.1f}"
        )
        print(
            f"box_z_range=[{z_values.min():.3f}, {z_values.max():.3f}] "
            f"finite={finite} above_ground={all_above_ground} "
            f"plausible_height={plausible_height}"
        )
        if not (finite and all_above_ground and plausible_height):
            raise RuntimeError("Stack state check failed.")
    finally:
        sim.close_scene(sync_state=False)


if __name__ == "__main__":
    main()
