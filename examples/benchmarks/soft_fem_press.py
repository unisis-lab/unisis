"""Compress and release an anchored FEM cube with a moving rigid plate."""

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
    start_z = 0.30
    pressed_z = 0.12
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
                "id": "ground",
                "type": "box",
                "position": [0.0, 0.0, -0.05],
                "size": [1.0, 1.0, 0.1],
                "fixed": True,
                "material": gs.materials.Rigid(
                    rho=1000.0, needs_coup=True, coup_friction=0.6
                ),
                "surface_color": [0.55, 0.58, 0.62],
            }
        )
        cube = sim.add_entity(
            {
                "id": "soft_cube",
                "type": "box",
                "position": [0.0, 0.0, cube_size / 2],
                "size": [cube_size] * 3,
                "maxvolume": max_tet_volume,
                "material": gs.materials.FEM.Elastic(
                    E=5.0e4, nu=0.4, rho=1000.0, model="linear_corotated"
                ),
                "surface_color": [0.95, 0.38, 0.28],
            }
        )
        plate = sim.add_entity(
            {
                "id": "press_plate",
                "type": "box",
                "position": [0.0, 0.0, start_z],
                "size": [0.22, 0.22, 0.04],
                "material": gs.materials.Rigid(
                    rho=1000.0,
                    gravity_compensation=1.0,
                    needs_coup=True,
                    coup_friction=0.6,
                ),
                "surface_color": [0.28, 0.45, 0.85],
            }
        )
        started = time.perf_counter()
        sim.create_scene(
            auto_build=False,
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(0.55, -0.75, 0.55), camera_lookat=(0.0, 0.0, 0.12)
            ),
            sim_options=SimOptionsConfig(dt=dt, gravity=gravity, substeps=8),
            fem_options=gs.options.FEMOptions(
                use_implicit_solver=True,
                enable_vertex_constraints=True,
                n_pcg_iterations=80,
                damping_alpha=1.0,
                damping_beta=5.0e-3,
            ),
            coupler_options=gs.options.SAPCouplerOptions(
                fem_floor_contact_type="tet", enable_rigid_fem_contact=True
            ),
            show_viewer=args.vis,
            enable_unity_sync=False,
            profiling_options=gs.options.ProfilingOptions(show_FPS=False),
        )
        sim.build_scene(sync_entity_pose=False, n_envs=0)
        build_seconds = time.perf_counter() - started

        backend_cube = cube.backend_entity
        rest_positions = _positions(backend_cube.get_state().pos, tensor_to_array)
        bottom_vertices = np.flatnonzero(
            rest_positions[:, 2] <= rest_positions[:, 2].min() + 1.0e-4
        ).astype(np.int32)
        backend_cube.set_vertex_constraints(bottom_vertices)
        rest_height = float(np.ptp(rest_positions[:, 2]))
        backend_plate = plate.backend_entity
        # Drive the dynamic plate with damped forces instead of resetting its
        # pose and velocity against SAP's contact response every frame.
        backend_plate.set_dofs_kp([20000.0] * 3 + [200.0] * 3)
        backend_plate.set_dofs_kv([400.0] * 3 + [10.0] * 3)
        backend_plate.control_dofs_position([0.0, 0.0, start_z, 0.0, 0.0, 0.0])
        sim.step()
        runtime.sync()
        started = time.perf_counter()
        min_height = rest_height
        max_plate_tracking_error = 0.0
        max_plate_tilt = 0.0
        for step in range(args.steps):
            progress = step / max(args.steps - 1, 1)
            if progress < 0.45:
                phase = progress / 0.45
                blend = phase * phase * (3.0 - 2.0 * phase)
                plate_z = start_z + (pressed_z - start_z) * blend
                plate_velocity = (
                    (pressed_z - start_z)
                    * 6.0
                    * phase
                    * (1.0 - phase)
                    / (0.45 * max(args.steps - 1, 1) * dt)
                )
            elif progress < 0.65:
                plate_z = pressed_z
                plate_velocity = 0.0
            else:
                phase = (progress - 0.65) / 0.35
                blend = phase * phase * (3.0 - 2.0 * phase)
                plate_z = pressed_z + (start_z - pressed_z) * blend
                plate_velocity = (
                    (start_z - pressed_z)
                    * 6.0
                    * phase
                    * (1.0 - phase)
                    / (0.35 * max(args.steps - 1, 1) * dt)
                )
            backend_plate.control_dofs_position_velocity(
                [0.0, 0.0, plate_z, 0.0, 0.0, 0.0],
                [0.0, 0.0, plate_velocity, 0.0, 0.0, 0.0],
            )
            sim.step()
            if step % 10 == 0 or step == args.steps - 1:
                sampled = _positions(backend_cube.get_state().pos, tensor_to_array)
                min_height = min(min_height, float(np.ptp(sampled[:, 2])))
                plate_pos = tensor_to_array(backend_plate.get_pos())
                max_plate_tracking_error = max(
                    max_plate_tracking_error, abs(float(plate_pos[2]) - plate_z)
                )
                plate_quat = tensor_to_array(backend_plate.get_quat())
                plate_normal_z = 1.0 - 2.0 * np.sum(plate_quat[1:3] ** 2)
                max_plate_tilt = max(
                    max_plate_tilt,
                    float(np.arccos(np.clip(plate_normal_z, -1.0, 1.0))),
                )
        runtime.sync()
        elapsed = time.perf_counter() - started

        final_positions = _positions(backend_cube.get_state().pos, tensor_to_array)
        displacement = np.linalg.norm(final_positions - rest_positions, axis=1)
        finite = bool(np.isfinite(final_positions).all())
        horizontal_shift = float(
            np.linalg.norm(
                final_positions[:, :2].mean(axis=0) - rest_positions[:, :2].mean(axis=0)
            )
        )
        max_horizontal_displacement = float(
            np.linalg.norm(final_positions[:, :2] - rest_positions[:, :2], axis=1).max()
        )
        within_bounds = bool(np.all(np.abs(final_positions) < 1.0))
        print(
            f"scene=soft_fem_press solver=FEMImplicit/SAP device={gs.device} "
            f"steps={args.steps} resolution={args.resolution} "
            f"max_tet_volume={max_tet_volume:.8g}m^3 "
            f"vertices={backend_cube.n_vertices} tets={backend_cube.n_elements} "
            f"build_seconds={build_seconds:.3f} elapsed_seconds={elapsed:.3f} "
            f"steps_per_second={args.steps / elapsed:.2f} "
            f"plate_stroke={start_z - pressed_z:.3f}m "
            f"max_plate_tracking_error={max_plate_tracking_error:.4f}m "
            f"max_plate_tilt={np.degrees(max_plate_tilt):.3f}deg"
        )
        print(
            f"material=linear_corotated E=50000Pa nu=0.4 rho=1000kg/m^3 "
            f"dt={dt:.5f}s gravity_z={gravity[2]:.2f}m/s^2 "
            f"finite={finite} rest_height={rest_height:.4f}m "
            f"minimum_height_during_press={min_height:.4f}m "
            f"final_height={np.ptp(final_positions[:, 2]):.4f}m "
            f"final_center_z={final_positions[:, 2].mean():.4f} "
            f"max_vertex_displacement={displacement.max():.4f}m "
            f"horizontal_center_shift={horizontal_shift:.4f}m "
            f"max_horizontal_displacement={max_horizontal_displacement:.4f}m "
            f"within_bounds={within_bounds}"
        )
        if not finite or not within_bounds:
            raise RuntimeError(
                "FEM press state is non-finite or outside expected bounds"
            )
    finally:
        sim.close_scene(sync_state=False)
        gs.destroy()


if __name__ == "__main__":
    main()
