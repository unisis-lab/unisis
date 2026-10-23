"""Drop a small MPM elastic cube onto the Genesis grid boundary."""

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
        help="Approximate particles across the cube width (default: 5).",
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

    cube_size = 0.12
    grid_density = 40.0
    grid_cell_size = 1.0 / grid_density
    particle_size = min(cube_size / args.resolution, 0.8 * grid_cell_size)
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
        cube = sim.add_entity(
            {
                "id": "soft_cube",
                "type": "box",
                "position": [0.0, 0.0, 0.42],
                "size": [cube_size] * 3,
                "material": gs.materials.MPM.Elastic(
                    E=5.0e4,
                    nu=0.4,
                    rho=1000.0,
                    model="corotation",
                    sampler="regular",
                ),
                "surface_color": [0.95, 0.38, 0.28],
            }
        )
        started = time.perf_counter()
        sim.create_scene(
            auto_build=False,
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(0.65, -0.8, 0.62), camera_lookat=(0.0, 0.0, 0.16)
            ),
            sim_options=SimOptionsConfig(
                dt=1.0 / 60.0, gravity=(0.0, 0.0, -9.81), substeps=20
            ),
            mpm_options=gs.options.MPMOptions(
                grid_density=grid_density,
                particle_size=particle_size,
                lower_bound=(
                    -0.4 - boundary_padding,
                    -0.4 - boundary_padding,
                    -boundary_padding,
                ),
                upper_bound=(
                    0.4 + boundary_padding,
                    0.4 + boundary_padding,
                    0.65 + boundary_padding,
                ),
            ),
            # The visual floor meets the trimmed MPM domain at z=0.
            coupler_options=gs.options.LegacyCouplerOptions(rigid_mpm=False),
            show_viewer=args.vis,
            enable_unity_sync=False,
            profiling_options=gs.options.ProfilingOptions(show_FPS=False),
        )
        sim.build_scene(sync_entity_pose=False, n_envs=0)
        build_seconds = time.perf_counter() - started

        backend_cube = cube.backend_entity
        rest_positions = _positions(backend_cube.get_particles_pos(), tensor_to_array)
        sim.step()
        runtime.sync()
        started = time.perf_counter()
        for _ in range(args.steps):
            sim.step()
        runtime.sync()
        elapsed = time.perf_counter() - started

        final_positions = _positions(backend_cube.get_particles_pos(), tensor_to_array)
        center_shift = final_positions.mean(axis=0) - rest_positions.mean(axis=0)
        max_shape_deformation = float(
            np.linalg.norm(
                final_positions - rest_positions - center_shift, axis=1
            ).max()
        )
        finite = bool(np.isfinite(final_positions).all())
        print(
            f"scene=soft_mpm_drop device={gs.device} steps={args.steps} "
            f"resolution={args.resolution} grid_density={grid_density:.0f} "
            f"particle_size={particle_size:.4f}m substeps=20 "
            f"particles={backend_cube.n_particles} build_seconds={build_seconds:.3f} "
            f"elapsed_seconds={elapsed:.3f} steps_per_second={args.steps / elapsed:.2f}"
        )
        print(
            f"finite={finite} initial_center_z={rest_positions[:, 2].mean():.4f} "
            f"final_center_z={final_positions[:, 2].mean():.4f} "
            f"max_particle_displacement="
            f"{np.linalg.norm(final_positions - rest_positions, axis=1).max():.4f}m "
            f"max_shape_deformation={max_shape_deformation:.4f}m"
        )
        if not finite:
            raise RuntimeError("soft-drop MPM state contains non-finite positions")
    finally:
        sim.close_scene(sync_state=False)
        gs.destroy()


if __name__ == "__main__":
    main()
