"""Drop a rigid ball into SPH liquid with Genesis two-way coupling via Unisis."""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

BASIN_X = (-0.56, 0.56)
BASIN_Y = (-0.41, 0.41)
FLOOR_TOP = 0.05


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--particle-size", type=float, default=0.04)
    device_group = parser.add_mutually_exclusive_group()
    device_group.add_argument("--cpu", action="store_true", help="Use CPU (default).")
    device_group.add_argument("--gpu", action="store_true", help="Use GPU.")
    parser.add_argument("--vis", action="store_true", help="Show the Genesis viewer.")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if not math.isfinite(args.particle_size) or args.particle_size <= 0:
        parser.error("--particle-size must be finite and positive")

    import genesis as gs
    import numpy as np
    from genesis.utils.misc import tensor_to_array

    from unisis import Unisis
    from unisis.engine.config import Device, SimOptionsConfig

    try:
        import quadrants as runtime
    except ImportError:
        import taichi as runtime

    sim = Unisis(
        backend="genesis", device=Device.GPU if args.gpu else Device.CPU, service=None
    )
    sim.initialize(seed=0, precision="32", logging_level="warning")
    dt = 0.004
    try:
        # The basin's rigid bottom handles contact; this is its surrounding visible floor.
        sim.add_entity(
            {
                "id": "ground",
                "type": "box",
                "size": [3.0, 3.0, 0.04],
                "position": [0.0, 0.0, -0.07],
                "fixed": True,
                "material": gs.materials.Kinematic(),
                "surface_color": [0.55, 0.58, 0.62],
            }
        )
        for entity_id, size, position in (
            ("basin_floor", (1.2, 0.9, 0.1), (0.0, 0.0, 0.0)),
            ("basin_x_left", (0.04, 0.9, 0.3), (-0.58, 0.0, 0.20)),
            ("basin_x_right", (0.04, 0.9, 0.3), (0.58, 0.0, 0.20)),
            ("basin_y_front", (1.2, 0.04, 0.3), (0.0, -0.43, 0.20)),
            ("basin_y_back", (1.2, 0.04, 0.3), (0.0, 0.43, 0.20)),
        ):
            sim.add_entity(
                {
                    "id": entity_id,
                    "type": "box",
                    "size": size,
                    "position": list(position),
                    "fixed": True,
                    "material": gs.materials.Rigid(needs_coup=True),
                    "surface_color": [0.45, 0.48, 0.52],
                }
            )
        fluid = sim.add_entity(
            {
                "id": "basin_water",
                "type": "box",
                "size": (0.68, 0.5, 0.4),
                "position": [0.0, 0.0, 0.25],
                "material": gs.materials.SPH.Liquid(sampler="regular", mu=0.01),
                "surface_color": [0.25, 0.55, 0.95],
            }
        )
        ball_initial_z = 1.1
        ball = sim.add_entity(
            {
                "id": "rigid_ball",
                "type": "sphere",
                "radius": 0.14,
                "position": [0.0, 0.0, ball_initial_z],
                "material": gs.materials.Rigid(needs_coup=True, coup_friction=0.0),
                "surface_color": [0.9, 0.3, 0.12],
            }
        )
        sim.create_scene(
            auto_build=False,
            sim_options=SimOptionsConfig(dt=dt, substeps=4),
            sph_options=gs.options.SPHOptions(
                particle_size=args.particle_size,
                pressure_solver="DFSPH",
                lower_bound=(BASIN_X[0], BASIN_Y[0], FLOOR_TOP),
                upper_bound=(BASIN_X[1], BASIN_Y[1], 1.8),
            ),
            vis_options=gs.options.VisOptions(visualize_sph_boundary=True),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(2.4, -2.8, 2.0), camera_lookat=(0.0, 0.0, 0.55)
            ),
            show_viewer=args.vis,
            profiling_options=gs.options.ProfilingOptions(show_FPS=False),
            enable_unity_sync=False,
        )
        sim.build_scene(sync_entity_pose=False, n_envs=0)
        fluid_backend = fluid.backend_entity
        ball_backend = ball.backend_entity
        particle_count = int(fluid_backend.n_particles)
        if particle_count == 0:
            raise RuntimeError("SPH fluid initialization produced zero particles")

        sim.step()  # Compile the stepping path before measuring throughput.
        runtime.sync()
        started = time.perf_counter()
        for _ in range(args.steps):
            sim.step()
        runtime.sync()
        elapsed = time.perf_counter() - started

        positions = tensor_to_array(fluid_backend.get_particles_pos())
        velocities = tensor_to_array(fluid_backend.get_particles_vel())
        ball_position = tensor_to_array(ball_backend.get_pos()).reshape(-1)
        ball_velocity = tensor_to_array(ball_backend.get_vel()).reshape(-1)
        finite_state = bool(
            np.isfinite(positions).all()
            and np.isfinite(velocities).all()
            and np.isfinite(ball_position).all()
            and np.isfinite(ball_velocity).all()
        )
        result = {
            "scenario": "fluid_ball_drop",
            "device": str(gs.device),
            "steps": args.steps,
            "warmup_steps": 1,
            "dt": dt,
            "particle_size": args.particle_size,
            "particle_count": particle_count,
            "rigid_fluid_coupling": True,
            "elapsed_seconds": elapsed,
            "steps_per_second": args.steps / elapsed,
            "finite_state": finite_state,
        }
        if finite_state:
            below_floor = int(np.count_nonzero(positions[:, 2] < FLOOR_TOP - 1e-6))
            outside_sides = int(
                np.count_nonzero(
                    (positions[:, 0] < BASIN_X[0] - 1e-6)
                    | (positions[:, 0] > BASIN_X[1] + 1e-6)
                    | (positions[:, 1] < BASIN_Y[0] - 1e-6)
                    | (positions[:, 1] > BASIN_Y[1] + 1e-6)
                )
            )
            result.update(
                fluid_min_z=float(positions[:, 2].min()),
                fluid_max_z=float(positions[:, 2].max()),
                fluid_height=float(np.ptp(positions[:, 2])),
                fluid_layers=float(np.ptp(positions[:, 2]) / args.particle_size),
                ball_z=float(ball_position[2]),
                ball_drop=float(ball_initial_z - ball_position[2]),
                ball_speed=float(np.linalg.norm(ball_velocity)),
                fluid_mean_z=float(positions[:, 2].mean()),
                fluid_mean_speed=float(np.linalg.norm(velocities, axis=1).mean()),
                particles_below_floor=below_floor,
                particles_outside_basin_sides=outside_sides,
                contained_in_basin=below_floor == 0 and outside_sides == 0,
            )
        print(result)
        if not finite_state:
            raise RuntimeError(
                "SPH fluid or rigid ball state contains NaN or Inf values"
            )
        if below_floor or outside_sides:
            raise RuntimeError(
                f"SPH fluid escaped the basin: {below_floor} particles below the floor, "
                f"{outside_sides} outside the sides"
            )
    finally:
        sim.close_scene(sync_state=False)


if __name__ == "__main__":
    main()
