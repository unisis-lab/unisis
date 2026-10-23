"""Drive two MPM elastic spheres into a head-on collision."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _positions(values, tensor_to_array):
    import numpy as np

    positions = tensor_to_array(values, dtype=np.float64)
    return positions[0] if positions.ndim == 3 else positions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    device_group = parser.add_mutually_exclusive_group()
    device_group.add_argument("--cpu", action="store_true", help="Use CPU (default).")
    device_group.add_argument(
        "--gpu", action="store_true", help="Use GPU (Metal or CUDA, float32)."
    )
    parser.add_argument(
        "--steps", type=int, default=180, help="Number of simulation steps."
    )
    parser.add_argument("--vis", action="store_true", help="Open the Genesis viewer.")
    parser.add_argument(
        "--resolution",
        type=int,
        default=5,
        help="Approximate particles across each sphere diameter (default: 5).",
    )
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.resolution < 2:
        parser.error("--resolution must be at least 2")

    import genesis as gs
    import numpy as np
    from genesis.utils.misc import tensor_to_array

    from unisis import Unisis
    from unisis.engine.config import Device, SimOptionsConfig

    try:
        import quadrants as runtime
    except ImportError:
        import taichi as runtime

    radius = 0.08
    initial_x = 0.22
    speed = 0.6
    grid_density = 40.0
    grid_cell_size = 1.0 / grid_density
    particle_size = min(2.0 * radius / args.resolution, 0.8 * grid_cell_size)
    boundary_padding = 3.0 * grid_cell_size
    sim = Unisis(
        backend="genesis", device=Device.GPU if args.gpu else Device.CPU, service=None
    )
    sim.initialize(precision="32", logging_level="warning")
    try:
        sim.add_entity(
            {
                "id": "ground",
                "type": "box",
                "size": [2.0, 2.0, 0.04],
                "position": [0.0, 0.0, -0.02],
                "fixed": True,
                "material": gs.materials.Kinematic(),
                "surface_color": [0.55, 0.58, 0.62],
            }
        )
        elastic = gs.materials.MPM.Elastic(
            E=5.0e4,
            nu=0.4,
            rho=1000.0,
            model="corotation",
            sampler="regular",
        )
        left = sim.add_entity(
            {
                "id": "left_sphere",
                "type": "sphere",
                "position": [-initial_x, 0.0, 0.09],
                "radius": radius,
                "material": elastic,
                "surface_color": [0.95, 0.38, 0.28],
            }
        )
        right = sim.add_entity(
            {
                "id": "right_sphere",
                "type": "sphere",
                "position": [initial_x, 0.0, 0.09],
                "radius": radius,
                "material": gs.materials.MPM.Elastic(
                    E=5.0e4,
                    nu=0.4,
                    rho=1000.0,
                    model="corotation",
                    sampler="regular",
                ),
                "surface_color": [0.28, 0.55, 0.92],
            }
        )
        started = time.perf_counter()
        sim.create_scene(
            auto_build=False,
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(0.15, -0.65, 0.45), camera_lookat=(0.0, 0.0, 0.1)
            ),
            sim_options=SimOptionsConfig(
                dt=1.0 / 60.0, gravity=(0.0, 0.0, -9.81), substeps=20
            ),
            mpm_options=gs.options.MPMOptions(
                grid_density=grid_density,
                particle_size=particle_size,
                lower_bound=(
                    -0.42 - boundary_padding,
                    -0.20 - boundary_padding,
                    -boundary_padding,
                ),
                upper_bound=(
                    0.42 + boundary_padding,
                    0.20 + boundary_padding,
                    0.30 + boundary_padding,
                ),
            ),
            # The floor is visual; the trimmed MPM domain starts at z=0.
            coupler_options=gs.options.LegacyCouplerOptions(rigid_mpm=False),
            show_viewer=args.vis,
            enable_unity_sync=False,
            profiling_options=gs.options.ProfilingOptions(show_FPS=False),
        )
        sim.build_scene(sync_entity_pose=False, n_envs=0)
        build_seconds = time.perf_counter() - started
        left.set_velocity([speed, 0.0, 0.0])
        right.set_velocity([-speed, 0.0, 0.0])
        backend_left = left.backend_entity
        backend_right = right.backend_entity
        initial_left = _positions(backend_left.get_particles_pos(), tensor_to_array)
        initial_right = _positions(backend_right.get_particles_pos(), tensor_to_array)

        sim.step()
        runtime.sync()
        started = time.perf_counter()
        for _ in range(args.steps):
            sim.step()
        runtime.sync()
        elapsed = time.perf_counter() - started

        left_positions = _positions(backend_left.get_particles_pos(), tensor_to_array)
        right_positions = _positions(backend_right.get_particles_pos(), tensor_to_array)
        finite = bool(
            np.isfinite(left_positions).all() and np.isfinite(right_positions).all()
        )
        left_center = left_positions.mean(axis=0)
        right_center = right_positions.mean(axis=0)
        left_center_shift = left_center - initial_left.mean(axis=0)
        right_center_shift = right_center - initial_right.mean(axis=0)
        max_shape_deformation = max(
            np.linalg.norm(
                left_positions - initial_left - left_center_shift, axis=1
            ).max(),
            np.linalg.norm(
                right_positions - initial_right - right_center_shift, axis=1
            ).max(),
        )
        print(
            f"scene=soft_mpm_collision device={gs.device} steps={args.steps} "
            f"resolution={args.resolution} grid_density={grid_density:.0f} "
            f"particle_size={particle_size:.4f}m substeps=20 "
            f"particles={backend_left.n_particles + backend_right.n_particles} "
            f"build_seconds={build_seconds:.3f} elapsed_seconds={elapsed:.3f} "
            f"steps_per_second={args.steps / elapsed:.2f} initial_speed={speed:.2f}m/s"
        )
        print(
            f"finite={finite} left_center_x={left_center[0]:.4f} "
            f"right_center_x={right_center[0]:.4f} "
            f"final_center_separation={right_center[0] - left_center[0]:.4f}m "
            f"left_center_shift={np.linalg.norm(left_center_shift):.4f}m "
            f"right_center_shift={np.linalg.norm(right_center_shift):.4f}m "
            f"max_shape_deformation={max_shape_deformation:.4f}m"
        )
        if not finite:
            raise RuntimeError("soft-collision MPM state contains non-finite positions")
    finally:
        sim.close_scene(sync_state=False)
        gs.destroy()


if __name__ == "__main__":
    main()
