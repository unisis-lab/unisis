"""Drop a FEM elastic cube onto Genesis' intrinsic tetrahedral floor."""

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
        "--gpu", action="store_true", help="Use CUDA (64-bit; unavailable on macOS)."
    )
    parser.add_argument(
        "--steps", type=int, default=180, help="Number of simulation steps."
    )
    parser.add_argument("--vis", action="store_true", help="Open the Genesis viewer.")
    parser.add_argument(
        "--resolution",
        type=int,
        default=5,
        help="Maximum tetrahedron volume is (cube size / resolution)^3 (default: 5).",
    )
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.resolution < 2:
        parser.error("--resolution must be at least 2")
    if args.gpu and sys.platform == "darwin":
        parser.error(
            "--gpu is unsupported on macOS: 64-bit SAP requires CPU or CUDA, not Metal"
        )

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
    dt = 1.0 / 60.0
    gravity = (0.0, 0.0, -9.81)
    max_tet_volume = (cube_size / args.resolution) ** 3
    sim = Unisis(
        backend="genesis", device=Device.GPU if args.gpu else Device.CPU, service=None
    )
    sim.initialize(precision="64", logging_level="warning")
    try:
        sim.add_entity(
            {
                "id": "ground_visual",
                "type": "box",
                "size": [2.0, 2.0, 0.04],
                "position": [0.0, 0.0, -0.02],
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
                "maxvolume": max_tet_volume,
                "material": gs.materials.FEM.Elastic(
                    E=5.0e4, nu=0.4, rho=1000.0, model="linear_corotated"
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
                dt=dt, gravity=gravity, substeps=4, floor_height=0.0
            ),
            fem_options=gs.options.FEMOptions(
                floor_height=0.0,
                use_implicit_solver=True,
                n_pcg_iterations=80,
                damping_alpha=1.0,
                damping_beta=5.0e-3,
            ),
            coupler_options=gs.options.SAPCouplerOptions(
                fem_floor_contact_type="tet",
                enable_rigid_fem_contact=False,
                enable_fem_self_tet_contact=False,
            ),
            show_viewer=args.vis,
            enable_unity_sync=False,
            profiling_options=gs.options.ProfilingOptions(show_FPS=False),
        )
        sim.build_scene(sync_entity_pose=False, n_envs=0)
        build_seconds = time.perf_counter() - started

        backend_cube = cube.backend_entity
        rest_positions = _positions(backend_cube.get_state().pos, tensor_to_array)
        sim.step()
        runtime.sync()
        started = time.perf_counter()
        for _ in range(args.steps):
            sim.step()
        runtime.sync()
        elapsed = time.perf_counter() - started

        final_positions = _positions(backend_cube.get_state().pos, tensor_to_array)
        displacement = np.linalg.norm(final_positions - rest_positions, axis=1)
        finite = bool(np.isfinite(final_positions).all())
        within_bounds = bool(np.all(np.abs(final_positions) < 2.0))
        print(
            f"scene=soft_fem_drop solver=FEMImplicit/SAP device={gs.device} "
            f"steps={args.steps} resolution={args.resolution} "
            f"max_tet_volume={max_tet_volume:.8g}m^3 "
            f"vertices={backend_cube.n_vertices} tets={backend_cube.n_elements} "
            f"build_seconds={build_seconds:.3f} elapsed_seconds={elapsed:.3f} "
            f"steps_per_second={args.steps / elapsed:.2f}"
        )
        print(
            f"material=linear_corotated E=50000Pa nu=0.4 rho=1000kg/m^3 "
            f"dt={dt:.5f}s gravity_z={gravity[2]:.2f}m/s^2 "
            f"finite={finite} within_bounds={within_bounds} "
            f"initial_center_z={rest_positions[:, 2].mean():.4f} "
            f"final_center_z={final_positions[:, 2].mean():.4f} "
            f"max_vertex_displacement={displacement.max():.4f}m"
        )
        if not finite or not within_bounds:
            raise RuntimeError(
                "FEM drop state is non-finite or outside expected bounds"
            )
    finally:
        sim.close_scene(sync_state=False)
        gs.destroy()


if __name__ == "__main__":
    main()
