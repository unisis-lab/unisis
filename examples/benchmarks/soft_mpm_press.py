"""Locally compress a horizontal, bottom-anchored MPM cylinder with a rigid plate."""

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
        help="Approximate particles across the cylinder diameter (default: 5).",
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

    cylinder_radius = 0.06
    cylinder_height = 0.12
    plate_offset = cylinder_radius / 2
    start_z = 0.30
    pressed_z = 0.10
    grid_density = 80.0
    substeps = 80
    grid_cell_size = 1.0 / grid_density
    particle_size = min(2.0 * cylinder_radius / args.resolution, 0.8 * grid_cell_size)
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
                "position": [0.0, 0.0, -0.05],
                "size": [1.0, 1.0, 0.1],
                "fixed": True,
                "material": gs.materials.Rigid(needs_coup=True, coup_friction=0.6),
                "surface_color": [0.55, 0.58, 0.62],
            }
        )
        cylinder = sim.add_entity(
            {
                "id": "soft_cylinder",
                "type": "cylinder",
                "position": [0.0, 0.0, cylinder_radius],
                "euler": [0.0, 90.0, 0.0],
                "radius": cylinder_radius,
                "height": cylinder_height,
                "material": gs.materials.MPM.Elastic(
                    E=1.0e4,
                    nu=0.4,
                    rho=1000.0,
                    model="corotation",
                    sampler="regular",
                ),
                "surface_color": [0.95, 0.38, 0.28],
            }
        )
        plate = sim.add_entity(
            {
                "id": "press_plate",
                "type": "box",
                # Press an offset region of the cylinder's side.
                "position": [plate_offset, -plate_offset, start_z],
                "size": [0.09, 0.09, 0.02],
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
            sim_options=SimOptionsConfig(
                dt=1.0 / 60.0, gravity=(0.0, 0.0, -9.81), substeps=substeps
            ),
            mpm_options=gs.options.MPMOptions(
                grid_density=grid_density,
                particle_size=particle_size,
                lower_bound=(
                    -0.35 - boundary_padding,
                    -0.35 - boundary_padding,
                    -boundary_padding,
                ),
                upper_bound=(
                    0.35 + boundary_padding,
                    0.35 + boundary_padding,
                    0.42 + boundary_padding,
                ),
            ),
            coupler_options=gs.options.LegacyCouplerOptions(rigid_mpm=True),
            show_viewer=args.vis,
            enable_unity_sync=False,
            profiling_options=gs.options.ProfilingOptions(show_FPS=False),
        )
        sim.build_scene(sync_entity_pose=False, n_envs=0)
        build_seconds = time.perf_counter() - started

        backend_cylinder = cylinder.backend_entity
        rest_positions = _positions(
            backend_cylinder.get_particles_pos(), tensor_to_array
        )
        bottom_particles = np.flatnonzero(
            rest_positions[:, 2] <= rest_positions[:, 2].min() + 1.0e-4
        )
        free = np.ones(backend_cylinder.n_particles, dtype=bool)
        free[bottom_particles] = False
        backend_cylinder.set_free(free)
        rest_height = float(np.ptp(rest_positions[:, 2]))
        pressed_particles = (
            (np.abs(rest_positions[:, 0] - plate_offset) <= 0.045)
            & (np.abs(rest_positions[:, 1] + plate_offset) <= 0.045)
            & (rest_positions[:, 2] >= rest_positions[:, 2].max() - particle_size)
        )
        rest_contact_z = float(rest_positions[pressed_particles, 2].mean())
        min_contact_z = rest_contact_z
        backend_plate = plate.backend_entity
        # Hold all six DOFs: an offset contact must not rotate the press plate.
        # Gains account for this small plate's 0.162 kg mass and low inertia.
        backend_plate.set_dofs_kp([5000.0] * 3 + [50.0] * 3)
        backend_plate.set_dofs_kv([60.0] * 3 + [0.2] * 3)
        backend_plate.control_dofs_position(
            [plate_offset, -plate_offset, start_z, 0.0, 0.0, 0.0]
        )
        sim.step()
        runtime.sync()
        started = time.perf_counter()
        min_height = rest_height
        max_plate_tilt = 0.0
        max_plate_tracking_error = 0.0
        dt = 1.0 / 60.0
        for step in range(args.steps):
            progress = step / max(args.steps - 1, 1)
            if progress < 0.45:
                phase = progress / 0.45
                origin_z, target_z, duration = start_z, pressed_z, 0.45
            elif progress < 0.65:
                phase = 0.0
                origin_z, target_z, duration = pressed_z, pressed_z, 0.20
            else:
                phase = (progress - 0.65) / 0.35
                origin_z, target_z, duration = pressed_z, start_z, 0.35
            blend = phase * phase * (3.0 - 2.0 * phase)
            plate_z = origin_z + (target_z - origin_z) * blend
            plate_velocity = (
                (target_z - origin_z)
                * 6.0
                * phase
                * (1.0 - phase)
                / (duration * max(args.steps - 1, 1) * dt)
            )
            backend_plate.control_dofs_position_velocity(
                [plate_offset, -plate_offset, plate_z, 0.0, 0.0, 0.0],
                [0.0, 0.0, plate_velocity, 0.0, 0.0, 0.0],
            )
            sim.step()
            plate_quat = tensor_to_array(backend_plate.get_quat())
            plate_normal_z = 1.0 - 2.0 * np.sum(plate_quat[1:3] ** 2)
            max_plate_tilt = max(
                max_plate_tilt, float(np.arccos(np.clip(plate_normal_z, -1.0, 1.0)))
            )
            plate_pos = tensor_to_array(backend_plate.get_pos())
            max_plate_tracking_error = max(
                max_plate_tracking_error, abs(float(plate_pos[2]) - plate_z)
            )
            if step % 10 == 0 or step == args.steps - 1:
                sampled = _positions(
                    backend_cylinder.get_particles_pos(), tensor_to_array
                )
                min_height = min(min_height, float(np.ptp(sampled[:, 2])))
                min_contact_z = min(
                    min_contact_z, float(sampled[pressed_particles, 2].mean())
                )
        runtime.sync()
        elapsed = time.perf_counter() - started

        final_positions = _positions(
            backend_cylinder.get_particles_pos(), tensor_to_array
        )
        displacement = np.linalg.norm(final_positions - rest_positions, axis=1)
        finite = bool(np.isfinite(final_positions).all())
        lower_bounds = np.array([-0.35, -0.35, -0.005])
        upper_bounds = np.array([0.35, 0.35, 0.42])
        within_bounds = bool(
            np.all(final_positions >= lower_bounds)
            and np.all(final_positions <= upper_bounds)
        )
        horizontal_shift = float(
            np.linalg.norm(
                final_positions[:, :2].mean(axis=0) - rest_positions[:, :2].mean(axis=0)
            )
        )
        max_horizontal_displacement = float(
            np.linalg.norm(final_positions[:, :2] - rest_positions[:, :2], axis=1).max()
        )
        print(
            f"scene=soft_mpm_press device={gs.device} steps={args.steps} "
            f"resolution={args.resolution} grid_density={grid_density:.0f} "
            f"particle_size={particle_size:.4f}m substeps={substeps} "
            f"particles={backend_cylinder.n_particles} "
            f"fixed_bottom_particles={len(bottom_particles)} "
            f"build_seconds={build_seconds:.3f} elapsed_seconds={elapsed:.3f} "
            f"steps_per_second={args.steps / elapsed:.2f} "
            f"plate_stroke={start_z - pressed_z:.3f}m "
            f"max_plate_tilt={np.degrees(max_plate_tilt):.3f}deg "
            f"max_plate_tracking_error={max_plate_tracking_error:.4f}m "
            f"local_compression={rest_contact_z - min_contact_z:.4f}m"
        )
        print(
            f"finite={finite} rest_height={rest_height:.4f}m "
            f"minimum_height_during_press={min_height:.4f}m "
            f"final_height={np.ptp(final_positions[:, 2]):.4f}m "
            f"final_center_z={final_positions[:, 2].mean():.4f} "
            f"max_particle_displacement={displacement.max():.4f}m "
            f"horizontal_center_shift={horizontal_shift:.4f}m "
            f"max_horizontal_displacement={max_horizontal_displacement:.4f}m "
            f"within_bounds={within_bounds}"
        )
        if not finite:
            raise RuntimeError("soft-press MPM state contains non-finite positions")
        if not within_bounds or horizontal_shift > 0.05:
            raise RuntimeError("soft-press cylinder moved outside its expected bounds")
        if max_plate_tilt > np.radians(5.0):
            raise RuntimeError("Press plate tilted more than 5 degrees")
        if args.steps >= 60 and rest_contact_z - min_contact_z < 0.005:
            raise RuntimeError("Cylinder contact region compressed less than 5 mm")
    finally:
        sim.close_scene(sync_state=False)
        gs.destroy()


if __name__ == "__main__":
    main()
