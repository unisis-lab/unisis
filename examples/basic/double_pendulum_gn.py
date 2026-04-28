"""
Double pendulum (two revolute joints, fixed anchor) — Unisis port of Newton ``basic_pendulum``.

This is **not** a perpetual-motion machine: the solver adds numerical damping / contact
dissipation, so amplitude decays. In an ideal frictionless model, energy would be conserved
up to integration error.

Newton upstream ``basic_pendulum`` is **only** ``ModelBuilder`` code (no bundled URDF).
This repo uses ``assets/basic/double_pendulum/double_pendulum.urdf``, which encodes the same
geometry and transforms as ``newton/.../example_basic_pendulum.py`` (see file header comment).

Pass **Genesis** or **Newton** backend to compare behavior.

Run from repo root (CPU + viewer):
  uv run python examples/basic/double_pendulum_gn.py -b g -c -v
  uv run python examples/basic/double_pendulum_gn.py -b n -c -v

Disable Unity sync:
  uv run python examples/basic/double_pendulum_gn.py -b g -c -v --no-client
"""

from __future__ import annotations

import argparse
import os
import sys
import time

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from unisis import Unisis
from unisis.engine.config import CameraConfig, Device, RigidOptionsConfig, SimOptionsConfig

_BACKEND_ALIASES = {
    "g": "genesis",
    "genesis": "genesis",
    "n": "newton",
    "newton": "newton",
}

URDF_PATH = os.path.join(
    _PROJECT_ROOT, "assets", "basic", "double_pendulum", "double_pendulum.urdf"
)

# Match Newton example_basic_pendulum order of magnitude: ~100 Hz display, small substep.
SIM_DT = 0.01
NEWTON_XPBD_ITERATIONS = 16

# Initial joint angles (rad), hinge axis per URDF joint (aligned with Newton demo axis).
INIT_JOINT_RAD = (0.35, 0.25)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="double_pendulum_gn: planar double pendulum (URDF), backends g/n."
    )
    parser.add_argument(
        "-b",
        "--backend",
        choices=tuple(_BACKEND_ALIASES.keys()),
        default="g",
        metavar="g|n|genesis|newton",
        help="Physics backend: g=genesis (default), n=newton.",
    )
    parser.add_argument("-c", "--cpu", action="store_true", help="Use CPU (recommended).")
    parser.add_argument("--gpu", action="store_true", help="Use GPU (explicit opt-in).")
    parser.add_argument("-v", "--vis", action="store_true", help="Open backend viewer if available.")
    parser.add_argument(
        "--no-client",
        dest="client",
        action="store_false",
        default=True,
        help="Disable Unity sync.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=0,
        help="Stop after this many steps (0 = run until Ctrl+C).",
    )
    args = parser.parse_args()
    backend = _BACKEND_ALIASES[args.backend]

    if not os.path.isfile(URDF_PATH):
        raise FileNotFoundError(f"Missing URDF: {URDF_PATH}")

    sim_kw: dict = {
        "backend": backend,
        "device": Device.CPU if (args.cpu or not args.gpu) else Device.GPU,
    }
    if not args.client:
        sim_kw["service"] = None

    sim = Unisis(**sim_kw)
    sim.initialize()
    sim.start_sync()

    sim.add_entity({"type": "plane", "position": [0.0, 0.0, 0.0]})

    pendulum = sim.add_entity(
        {
            "id": "double_pendulum",
            "type": "urdf",
            "file": URDF_PATH,
            "position": [0.0, 0.0, 0.0],
            "rotation": [1.0, 0.0, 0.0, 0.0],
            "use_fixed_base": True,
        }
    )

    if backend == "newton":
        rigid = RigidOptionsConfig(
            dt=SIM_DT,
            iterations=NEWTON_XPBD_ITERATIONS,
            constraint_solver="Newton",
            enable_collision=True,
            enable_joint_limit=False,
            max_collision_pairs=64,
        )
        sim_options = SimOptionsConfig(dt=SIM_DT, substeps=1, gravity=(0.0, 0.0, -9.81))
        cam_fps = 60
    else:
        rigid = RigidOptionsConfig(
            iterations=80,
            ls_iterations=80,
            noslip_iterations=4,
            constraint_timeconst=0.01,
            tolerance=1e-6,
        )
        sim_options = SimOptionsConfig(dt=SIM_DT, gravity=(0.0, 0.0, -9.81))
        cam_fps = 60

    sim.create_scene(
        auto_build=False,
        camera=CameraConfig(
            camera_pos=(5.5, -5.0, 6.0),
            camera_lookat=(0.0, -2.0, 4.0),
            camera_fov=45,
            max_FPS=cam_fps,
        ),
        sim_options=sim_options,
        rigid_options=rigid,
        show_viewer=args.vis,
        enable_unity_sync=bool(args.client),
        add_default_ground=False,
    )
    sim.build_scene(sync_entity_pose=True)

    n_dof = pendulum.get_joint_count()
    if n_dof < 2:
        raise RuntimeError(f"Expected >= 2 hinge DOFs, got {n_dof}")

    # Passive joints: no PD holding pose (gravity drives motion).
    if hasattr(pendulum, "set_joint_gains"):
        try:
            pendulum.set_joint_gains(
                [0.0] * min(2, n_dof),
                [0.0] * min(2, n_dof),
                [0, 1],
            )
        except Exception as e:
            print(f"[double_pendulum_gn] set_joint_gains (optional): {e}")

    q0 = [float(INIT_JOINT_RAD[0]), float(INIT_JOINT_RAD[1])]
    if hasattr(pendulum, "set_dofs_position"):
        pendulum.set_dofs_position(q0, [0, 1])
    if hasattr(pendulum, "zero_all_dofs_velocity"):
        pendulum.zero_all_dofs_velocity()

    scene = sim.get_scene()
    is_running = True

    def stop() -> None:
        nonlocal is_running
        is_running = False

    if (
        args.vis
        and scene is not None
        and hasattr(scene, "viewer")
        and scene.viewer is not None
    ):
        try:
            from genesis.vis.keybindings import Key, KeyAction, Keybind

            scene.viewer.register_keybinds(
                Keybind("quit", Key.ESCAPE, KeyAction.PRESS, callback=stop),
            )
            print("[double_pendulum_gn] ESC to quit.")
        except Exception:
            pass

    print(
        f"[double_pendulum_gn] backend={backend}, dt={SIM_DT}, URDF={URDF_PATH}. "
        "Ctrl+C to exit."
    )

    step = 0
    try:
        while is_running:
            sim.step()
            time.sleep(SIM_DT)
            step += 1
            if args.steps > 0 and step >= args.steps:
                break
    except KeyboardInterrupt:
        pass
    finally:
        sim.stop_sync()
        sim.close_scene()
        print("[double_pendulum_gn] Done.")


if __name__ == "__main__":
    main()
