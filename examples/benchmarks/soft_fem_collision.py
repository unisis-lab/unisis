"""Drive two FEM elastic spheres into a head-on collision."""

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
        help="Maximum tetrahedron volume is (sphere diameter / resolution)^3 (default: 5).",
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

    radius = 0.08
    initial_x = 0.22
    speed = 0.6
    dt = 1.0 / 60.0
    gravity = (0.0, 0.0, 0.0)
    max_tet_volume = (2.0 * radius / args.resolution) ** 3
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
        left = sim.add_entity(
            {
                "id": "left_sphere",
                "type": "sphere",
                "position": [-initial_x, 0.0, radius + 0.02],
                "radius": radius,
                "maxvolume": max_tet_volume,
                "material": gs.materials.FEM.Elastic(
                    E=5.0e4, nu=0.4, rho=1000.0, model="linear_corotated"
                ),
                "surface_color": [0.95, 0.38, 0.28],
            }
        )
        right = sim.add_entity(
            {
                "id": "right_sphere",
                "type": "sphere",
                "position": [initial_x, 0.0, radius + 0.02],
                "radius": radius,
                "maxvolume": max_tet_volume,
                "material": gs.materials.FEM.Elastic(
                    E=5.0e4, nu=0.4, rho=1000.0, model="linear_corotated"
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
            sim_options=SimOptionsConfig(dt=dt, gravity=gravity, substeps=4),
            fem_options=gs.options.FEMOptions(
                use_implicit_solver=True,
                n_pcg_iterations=80,
                damping_alpha=1.0,
                damping_beta=5.0e-3,
            ),
            coupler_options=gs.options.SAPCouplerOptions(
                fem_floor_contact_type="tet",
                enable_rigid_fem_contact=False,
                enable_fem_self_tet_contact=True,
            ),
            show_viewer=args.vis,
            enable_unity_sync=False,
            profiling_options=gs.options.ProfilingOptions(show_FPS=False),
        )
        sim.build_scene(sync_entity_pose=False, n_envs=0)
        build_seconds = time.perf_counter() - started

        backend_left = left.backend_entity
        backend_right = right.backend_entity
        backend_left.set_velocity([speed, 0.0, 0.0])
        backend_right.set_velocity([-speed, 0.0, 0.0])
        initial_left = _positions(backend_left.get_state().pos, tensor_to_array)
        initial_right = _positions(backend_right.get_state().pos, tensor_to_array)
        sim.step()
        runtime.sync()
        started = time.perf_counter()
        for _ in range(args.steps):
            sim.step()
        runtime.sync()
        elapsed = time.perf_counter() - started

        left_positions = _positions(backend_left.get_state().pos, tensor_to_array)
        right_positions = _positions(backend_right.get_state().pos, tensor_to_array)
        finite = bool(
            np.isfinite(left_positions).all() and np.isfinite(right_positions).all()
        )
        left_center_x = float(left_positions[:, 0].mean())
        right_center_x = float(right_positions[:, 0].mean())
        left_center_shift = left_positions.mean(axis=0) - initial_left.mean(axis=0)
        right_center_shift = right_positions.mean(axis=0) - initial_right.mean(axis=0)
        max_shape_deformation = max(
            np.linalg.norm(
                left_positions - initial_left - left_center_shift, axis=1
            ).max(),
            np.linalg.norm(
                right_positions - initial_right - right_center_shift, axis=1
            ).max(),
        )
        within_bounds = bool(
            np.all(np.abs(left_positions) < 2.0)
            and np.all(np.abs(right_positions) < 2.0)
        )
        print(
            f"scene=soft_fem_collision solver=FEMImplicit/SAP device={gs.device} "
            f"steps={args.steps} resolution={args.resolution} "
            f"max_tet_volume={max_tet_volume:.8g}m^3 "
            f"vertices={backend_left.n_vertices + backend_right.n_vertices} "
            f"tets={backend_left.n_elements + backend_right.n_elements} "
            f"build_seconds={build_seconds:.3f} elapsed_seconds={elapsed:.3f} "
            f"steps_per_second={args.steps / elapsed:.2f}"
        )
        print(
            f"material=linear_corotated E=50000Pa nu=0.4 rho=1000kg/m^3 "
            f"dt={dt:.5f}s gravity_z={gravity[2]:.2f}m/s^2 "
            f"finite={finite} within_bounds={within_bounds} "
            f"initial_speed={speed:.2f}m/s "
            f"left_center_x={left_center_x:.4f} right_center_x={right_center_x:.4f} "
            f"final_center_separation={right_center_x - left_center_x:.4f}m "
            f"left_center_shift={np.linalg.norm(left_center_shift):.4f}m "
            f"right_center_shift={np.linalg.norm(right_center_shift):.4f}m "
            f"max_shape_deformation={max_shape_deformation:.4f}m"
        )
        if not finite or not within_bounds:
            raise RuntimeError(
                "FEM collision state is non-finite or outside expected bounds"
            )
    finally:
        sim.close_scene(sync_state=False)
        gs.destroy()


if __name__ == "__main__":
    main()
