"""
Genesis in-memory backend state demo — :meth:`~unisis.engine.unisis.Unisis.get_backend_state`
and :meth:`~unisis.engine.unisis.Unisis.reset_backend_state`.

Part 1: ``reset_backend_state()`` restores Genesis build-time registered initial state.
Part 2: capture ``SimState``, advance simulation, ``reset_backend_state(state)`` restores
physics and the Unisis step count recorded at capture.

Note: Genesis updates its registered initial state when you call ``reset(state)``; run the
no-arg reset test before ``reset_backend_state(captured_state)`` if you need both behaviors.

Requires the default simulation dependency group:
  uv sync

Run from repo root (headless, CPU):
  uv run python examples/diagnostics/backends/genesis_backend_state_g.py

With Genesis viewer:
  uv run python examples/diagnostics/backends/genesis_backend_state_g.py -v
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
        description=(
            "genesis_backend_state_g: get_backend_state / reset_backend_state on Unisis."
        )
    )
    parser.add_argument(
        "-c", "--cpu", action="store_true", help="Use CPU (recommended)."
    )
    parser.add_argument("--gpu", action="store_true", help="Use GPU (explicit opt-in).")
    parser.add_argument("-v", "--vis", action="store_true", help="Open Genesis viewer.")
    parser.add_argument(
        "--steps-before",
        type=int,
        default=35,
        help="Steps to run before get_backend_state.",
    )
    parser.add_argument(
        "--steps-after",
        type=int,
        default=120,
        help="Steps to run after capture before reset_backend_state(state).",
    )
    args = parser.parse_args()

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
    box.update_from_backend()
    pos_at_build = _pos_array(box)
    step_at_build = sim.get_step_count()

    # --- Part 1: no-arg reset must run before reset(state), which updates Genesis _init_state.
    for _ in range(10):
        sim.step()

    sim.reset_backend_state()
    pos_after_init_reset = _pos_array(box)
    step_after_init_reset = sim.get_step_count()
    init_pos_ok = np.allclose(
        pos_at_build, pos_after_init_reset, atol=POS_TOL, rtol=0.0
    )
    init_step_ok = step_after_init_reset == step_at_build
    print(
        f"[genesis_backend_state_g] after reset_backend_state() (no state): "
        f"step={step_after_init_reset} (expected {step_at_build}), "
        f"box pos={pos_after_init_reset.round(4).tolist()}"
    )
    print(f"  position match: {init_pos_ok}, step count match: {init_step_ok}")

    if not init_pos_ok:
        sim.close_scene()
        raise SystemExit(
            "reset_backend_state() did not restore build-time box position within tolerance."
        )
    if not init_step_ok:
        sim.close_scene()
        raise SystemExit(
            "reset_backend_state() did not reset Unisis step count to build."
        )

    print("[genesis_backend_state_g] OK — initial backend reset verified.")

    box.set_velocity([0.25, 0.0, -0.4])
    box.sync_to_backend()

    for _ in range(args.steps_before):
        sim.step()

    backend_state = sim.get_backend_state()
    step_at_capture = sim.get_step_count()
    pos_at_capture = _pos_array(box)
    print(
        f"[genesis_backend_state_g] captured backend state: "
        f"step={step_at_capture}, box pos={pos_at_capture.round(4).tolist()}"
    )

    for _ in range(args.steps_after):
        sim.step()

    box.update_from_backend()
    pos_after_steps = _pos_array(box)
    drift = float(np.linalg.norm(pos_after_steps - pos_at_capture))
    print(
        f"[genesis_backend_state_g] after {args.steps_after} more steps: "
        f"step={sim.get_step_count()}, box pos={pos_after_steps.round(4).tolist()}, "
        f"drift={drift:.4f} m"
    )

    sim.reset_backend_state(backend_state)
    pos_after_reset = _pos_array(box)
    step_after_reset = sim.get_step_count()
    pos_ok = np.allclose(pos_at_capture, pos_after_reset, atol=POS_TOL, rtol=0.0)
    step_ok = step_after_reset == step_at_capture
    print(
        f"[genesis_backend_state_g] after reset_backend_state(state): "
        f"step={step_after_reset} (expected {step_at_capture}), "
        f"box pos={pos_after_reset.round(4).tolist()}"
    )
    print(f"  position match: {pos_ok}, step count match: {step_ok}")

    sim.close_scene()

    if not pos_ok:
        raise SystemExit(
            "reset_backend_state(state) did not restore box position within tolerance."
        )
    if not step_ok:
        raise SystemExit(
            "reset_backend_state(state) did not restore Unisis step count."
        )
    if drift < POS_TOL:
        print(
            "[genesis_backend_state_g] note: little motion before state reset; "
            "increase --steps-after."
        )

    print("[genesis_backend_state_g] OK — custom backend state round-trip verified.")


if __name__ == "__main__":
    main()
