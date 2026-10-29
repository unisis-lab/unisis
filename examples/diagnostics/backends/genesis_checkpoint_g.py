"""
Genesis scene checkpoint demo — save/load via Unisis :meth:`~unisis.engine.unisis.Unisis.save_checkpoint`.

A box falls under gravity; we snapshot physics at ``--steps-before``, advance further,
then :meth:`~unisis.engine.unisis.Unisis.load_checkpoint` and verify the box pose matches
the snapshot (Unisis entities refreshed from the backend).

Requires the default simulation dependency group:
  uv sync

Run from repo root (headless, CPU):
  uv run python examples/diagnostics/backends/genesis_checkpoint_g.py

With Genesis viewer:
  uv run python examples/diagnostics/backends/genesis_checkpoint_g.py -v

Custom checkpoint path:
  uv run python examples/diagnostics/backends/genesis_checkpoint_g.py --ckpt output/my_snap.gstraj
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

_PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from unisis import Unisis
from unisis.engine.config import (
    CameraConfig,
    Device,
    RigidOptionsConfig,
    SimOptionsConfig,
)

SIM_DT = 0.01
DEFAULT_CKPT = os.path.join(_PROJECT_ROOT, "output", "genesis_checkpoint_demo.gstraj")
POS_TOL = 1e-4


def _pos_array(entity) -> np.ndarray:
    p = entity.get_pos()
    if hasattr(p, "cpu"):
        p = p.cpu()
    if hasattr(p, "numpy"):
        p = p.numpy()
    return np.asarray(p, dtype=np.float64).reshape(-1)[:3]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="genesis_checkpoint_g: save/load Genesis physics checkpoint on Unisis."
    )
    parser.add_argument(
        "-c", "--cpu", action="store_true", help="Use CPU (recommended)."
    )
    parser.add_argument("--gpu", action="store_true", help="Use GPU (explicit opt-in).")
    parser.add_argument("-v", "--vis", action="store_true", help="Open Genesis viewer.")
    parser.add_argument(
        "--ckpt",
        default=DEFAULT_CKPT,
        help=f"Checkpoint file path (default: {DEFAULT_CKPT}).",
    )
    parser.add_argument(
        "--steps-before",
        type=int,
        default=35,
        help="Steps to run before save_checkpoint.",
    )
    parser.add_argument(
        "--steps-after",
        type=int,
        default=120,
        help="Steps to run after save before load_checkpoint.",
    )
    args = parser.parse_args()

    ckpt_path = os.path.abspath(args.ckpt)
    os.makedirs(os.path.dirname(ckpt_path) or ".", exist_ok=True)

    sim = Unisis(
        backend="genesis",
        device=Device.CPU if (args.cpu or not args.gpu) else Device.GPU,
        service=None,
    )
    sim.initialize()

    sim.add_entity({"type": "plane", "position": [0.0, 0.0, 0.0]})
    box = sim.add_entity(
        {
            "id": "falling_box",
            "type": "box",
            "size": [0.12, 0.12, 0.12],
            "position": [0.0, 0.0, 1.2],
            "rotation": [1.0, 0.0, 0.0, 0.0],
            "density": 500.0,
            "collision": True,
            "surface_color": [0.35, 0.55, 0.92, 1.0],
        }
    )

    rigid = RigidOptionsConfig(
        iterations=80,
        ls_iterations=80,
        noslip_iterations=4,
        constraint_timeconst=0.01,
        tolerance=1e-6,
    )
    sim_options = SimOptionsConfig(dt=SIM_DT, gravity=(0.0, 0.0, -9.81))

    sim.create_scene(
        auto_build=False,
        camera=CameraConfig(
            camera_pos=(1.8, -1.8, 1.0),
            camera_lookat=(0.0, 0.0, 0.2),
            camera_fov=50,
            max_FPS=60,
        ),
        sim_options=sim_options,
        rigid_options=rigid,
        show_viewer=args.vis,
        enable_unity_sync=False,
        add_default_ground=False,
    )
    sim.build_scene(sync_entity_pose=True)
    box.set_velocity([0.25, 0.0, -0.4])
    box.sync_to_backend()

    for _ in range(args.steps_before):
        sim.step()

    box.update_from_backend()
    pos_at_save = _pos_array(box)
    step_at_save = sim.get_step_count()
    sim.save_checkpoint(ckpt_path)
    print(f"[genesis_checkpoint_g] saved checkpoint: {ckpt_path}")
    print(f"  step={step_at_save}, box pos={pos_at_save.round(4).tolist()}")

    for _ in range(args.steps_after):
        sim.step()

    box.update_from_backend()
    pos_after_more_steps = _pos_array(box)
    print(
        f"[genesis_checkpoint_g] after {args.steps_after} more steps: "
        f"step={sim.get_step_count()}, box pos={pos_after_more_steps.round(4).tolist()}"
    )

    sim.load_checkpoint(ckpt_path)
    pos_after_load = _pos_array(box)
    step_after_load = sim.get_step_count()

    pos_ok = np.allclose(pos_at_save, pos_after_load, atol=POS_TOL, rtol=0.0)
    step_ok = step_after_load == step_at_save
    drift_before_load = float(np.linalg.norm(pos_after_more_steps - pos_at_save))

    print(f"[genesis_checkpoint_g] after load_checkpoint:")
    print(
        f"  step={step_after_load} (expected {step_at_save}), box pos={pos_after_load.round(4).tolist()}"
    )
    print(f"  position match: {pos_ok} (tol={POS_TOL})")
    print(f"  step count match: {step_ok}")
    print(f"  position drift before load: {drift_before_load:.4f} m")

    sim.close_scene()

    if not pos_ok:
        raise SystemExit(
            "Checkpoint load did not restore box position within tolerance."
        )
    if not step_ok:
        raise SystemExit("Checkpoint load did not restore Unisis step count.")
    if drift_before_load < POS_TOL:
        print(
            "[genesis_checkpoint_g] note: box moved little between save and load; "
            "try a higher drop or more --steps-after."
        )

    print("[genesis_checkpoint_g] OK — checkpoint round-trip verified.")


if __name__ == "__main__":
    main()
