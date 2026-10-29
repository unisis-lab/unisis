"""
Minimal Genesis bolt-into-nut thread test (no Unisis).

Loads ``bolt_leadin.stl`` + ``nut_leadin.stl``, places them with ``set_pos``,
then drives the free bolt with velocity spin and optional helical z lead.

Requires the default simulation dependency group:
  uv sync

Run from repo root:
  uv run python examples/basic/genesis_bolt_nut_screw_g.py
  uv run python examples/basic/genesis_bolt_nut_screw_g.py -v
  uv run python examples/basic/genesis_bolt_nut_screw_g.py --headless --steps 5000
"""

from __future__ import annotations

import argparse
import os
import sys

import genesis as gs
import numpy as np

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

_MESH_DIR = os.path.join(
    _REPO_ROOT,
    "assets",
    "mesh_resource",
    "genesis_example",
    "bolt_nut",
)
BOLT_MESH = os.path.join(_MESH_DIR, "bolt_leadin.stl")
NUT_MESH = os.path.join(_MESH_DIR, "nut_leadin.stl")

SIM_DT = 0.001
SIM_SUBSTEPS = 20
CONSTRAINT_TIMECONST = 4e-3
STEEL_RHO = 7850.0


def drive_screw_with_torque(
    screw,
    scene: gs.Scene,
    *,
    step_dt: float = SIM_DT,
    torque: float = 0.0,
    spin_velocity: float | None = 0.25,
    feed_velocity: float = -1.43e-4,
    helical_lead: bool = True,
    pitch_m: float = 3e-3,
    axial_force: float = 0.0,
    pre_sink_mm: float = 1.2,
    spin_ramp_steps: int = 100,
    xy_kp: float = 2000.0,
    xy_kv: float = 120.0,
    z_kp: float = 180.0,
    spin_kv: float = 120.0,
    feed_kv: float = 80.0,
    horizon: int = 5000,
    settle_steps: int = 50,
    log_every: int = 50,
    return_stats: bool = False,
) -> dict[str, float] | None:
    """Hold bolt xy; spin + helical z lead (velocity on spin, soft z PD when enabled)."""
    screw.set_dofs_velocity(np.zeros(6, dtype=np.float32))
    q_xy = screw.get_dofs_position(dofs_idx_local=(0, 1))
    z_kp_cmd = z_kp if helical_lead else 0.0
    screw.set_dofs_kp((xy_kp, xy_kp, z_kp_cmd, 0.0, 0.0, 0.0))
    screw.set_dofs_kv((xy_kv, xy_kv, feed_kv, 0.0, 0.0, spin_kv))

    use_velocity_spin = spin_velocity is not None
    use_velocity_feed = feed_velocity != 0.0 and use_velocity_spin and not helical_lead
    lead_m_per_rad = pitch_m / (2.0 * np.pi)
    theta = 0.0
    max_abs_spin = 0.0
    min_z = float("inf")
    max_z = float("-inf")

    try:
        screw.control_dofs_position(q_xy, dofs_idx_local=(0, 1))
        for _ in range(settle_steps):
            scene.step()
        if pre_sink_mm > 0.0:
            pos = np.asarray(screw.get_pos(), dtype=np.float64).reshape(-1)
            pos[2] -= pre_sink_mm * 1e-3
            screw.set_pos(pos, zero_velocity=True)
            for _ in range(30):
                scene.step()
        z0 = float(screw.get_pos()[2])
        min_z = max_z = z0
        for i in range(horizon):
            screw.control_dofs_position(q_xy, dofs_idx_local=(0, 1))
            if use_velocity_spin:
                ramp = min(1.0, i / max(spin_ramp_steps, 1))
                spin_cmd = float(spin_velocity) * ramp
                screw.control_dofs_force((0.0, 0.0), dofs_idx_local=(2, 5))
                if helical_lead:
                    theta += spin_cmd * step_dt
                    z_cmd = z0 - theta * lead_m_per_rad
                    screw.control_dofs_position(
                        (float(q_xy[0]), float(q_xy[1]), z_cmd),
                        dofs_idx_local=(0, 1, 2),
                    )
                    screw.control_dofs_velocity((spin_cmd,), dofs_idx_local=(5,))
                elif use_velocity_feed:
                    screw.control_dofs_velocity(
                        (feed_velocity, spin_cmd),
                        dofs_idx_local=(2, 5),
                    )
                else:
                    screw.control_dofs_velocity((spin_cmd,), dofs_idx_local=(5,))
                    screw.control_dofs_force((axial_force,), dofs_idx_local=(2,))
            else:
                screw.control_dofs_force((axial_force, torque), dofs_idx_local=(2, 5))
            scene.step()
            screw_z = float(screw.get_pos()[2])
            spin_vel = float(screw.get_dofs_velocity(dofs_idx_local=(5,))[0])
            max_abs_spin = max(max_abs_spin, abs(spin_vel))
            min_z = min(min_z, screw_z)
            max_z = max(max_z, screw_z)
            if log_every > 0 and i % log_every == 0:
                print(
                    f"step {i:4d}  screw_z = {screw_z * 1e3:6.2f} mm  "
                    f"travel = {(z0 - screw_z) * 1e3:6.2f} mm  "
                    f"spin_vel = {spin_vel:.3f} rad/s"
                )
    finally:
        screw.set_dofs_kp((0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        screw.set_dofs_kv((0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        screw.control_dofs_force((0.0, 0.0), dofs_idx_local=(2, 5))

    if not return_stats:
        return None
    z_final = float(screw.get_pos()[2])
    travel_mm = (z0 - z_final) * 1e3
    pop_mm = (max_z - z0) * 1e3
    flew = pop_mm > 15.0 or max_abs_spin > 60.0 or z_final > z0 + 0.05
    return {
        "travel_mm": travel_mm,
        "pop_mm": pop_mm,
        "max_abs_spin": max_abs_spin,
        "z0_mm": z0 * 1e3,
        "z_final_mm": z_final * 1e3,
        "flew": float(flew),
    }


def _parse_vec3(text: str) -> tuple[float, float, float]:
    parts = [float(x.strip()) for x in text.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("expected three comma-separated floats")
    return parts[0], parts[1], parts[2]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Genesis-only bolt/nut mesh thread drive (no Unisis)."
    )
    parser.add_argument("-c", "--cpu", action="store_true", help="Use CPU (default).")
    parser.add_argument("--gpu", action="store_true", help="Use GPU.")
    parser.add_argument("-v", "--vis", action="store_true", help="Open Genesis viewer.")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="No viewer (same as default without -v).",
    )
    parser.add_argument(
        "--nut-pos",
        type=_parse_vec3,
        default=(0.0, 0.0, 0.02),
        help="Fixed nut position x,y,z in meters (default: 0,0,0.02).",
    )
    parser.add_argument(
        "--screw-pos",
        type=_parse_vec3,
        default=(0.0, 0.0, 0.045),
        help="Bolt initial position x,y,z in meters (default: 0,0,0.045).",
    )
    parser.add_argument(
        "--screw-euler",
        type=_parse_vec3,
        default=(180.0, 0.0, 0.0),
        help="Bolt euler degrees x,y,z (default: 180,0,0).",
    )
    parser.add_argument(
        "--settle",
        type=int,
        default=200,
        help="Physics steps after set_pos before drive.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=5000,
        help="Drive horizon (sim steps).",
    )
    parser.add_argument(
        "--spin-velocity",
        type=float,
        default=0.25,
        help="Target spin rate about local z [rad/s].",
    )
    parser.add_argument(
        "--no-helical",
        action="store_true",
        help="Disable helical z position lead.",
    )
    parser.add_argument(
        "--pre-sink-mm",
        type=float,
        default=1.2,
        help="Teleports bolt down along world z before spin [mm].",
    )
    args = parser.parse_args()

    show_viewer = args.vis and not args.headless
    gs.init(backend=gs.gpu if args.gpu else gs.cpu, precision="32", seed=0)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=SIM_DT,
            substeps=SIM_SUBSTEPS,
            gravity=(0.0, 0.0, -9.81),
        ),
        rigid_options=gs.options.RigidOptions(
            constraint_timeconst=CONSTRAINT_TIMECONST,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.25, 0.25, 0.18),
            camera_lookat=(0.0, 0.0, 0.04),
            camera_fov=40,
            refresh_rate=60,
        ),
        show_viewer=show_viewer,
    )

    scene.add_entity(gs.morphs.Plane())
    steel = gs.materials.Rigid(rho=STEEL_RHO)

    scene.add_entity(
        gs.morphs.Mesh(
            file=NUT_MESH,
            pos=args.nut_pos,
            decimate=False,
            convexify=False,
            fixed=True,
        ),
        material=steel,
        vis_mode="collision",
    )

    screw = scene.add_entity(
        gs.morphs.Mesh(
            file=BOLT_MESH,
            pos=args.screw_pos,
            euler=args.screw_euler,
            decimate=False,
            convexify=False,
        ),
        material=steel,
        vis_mode="collision",
    )

    scene.build()

    screw.set_pos(np.array(args.screw_pos, dtype=np.float64), zero_velocity=True)
    for _ in range(args.settle):
        scene.step()

    print(
        f"nut @ {args.nut_pos}  screw @ {tuple(np.round(screw.get_pos(), 4))}  "
        f"euler={args.screw_euler}"
    )
    stats = drive_screw_with_torque(
        screw,
        scene,
        step_dt=SIM_DT,
        spin_velocity=args.spin_velocity,
        helical_lead=not args.no_helical,
        pre_sink_mm=args.pre_sink_mm,
        horizon=args.steps,
        return_stats=True,
    )
    if stats is not None:
        print("STATS", stats)


if __name__ == "__main__":
    main()
