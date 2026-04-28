"""
Hinged flap + layout (single MJCF for every backend).

Asset: ``assets/basic/sensor_contact/sensor_contact_scene.xml``

Naming: ``sensor_contact_gnp`` = task ``sensor_contact`` · engines ``g`` / ``n`` / ``p``.

Run from repo root (``-c`` = CPU):
  uv run python examples/basic/sensor_contact_gnp.py -b g -c
  uv run python examples/basic/sensor_contact_gnp.py -b n -c
Add ``-v`` for the backend viewer. Default: finite step count (exits). Use ``--loop`` to run until Ctrl+C.
"""

import os

from unisis import Unisis
from unisis.engine.config import CameraConfig, Device, RigidOptionsConfig, SimOptionsConfig

_BACKEND_ALIASES = {
    "g": "genesis",
    "genesis": "genesis",
    "n": "newton",
    "newton": "newton",
    "p": "pybullet",
    "pybullet": "pybullet",
}

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_MJCF = os.path.join(_ROOT, "assets", "basic", "sensor_contact", "sensor_contact_scene.xml")

# Smaller dt: Genesis MJCF stack (ramps + contacts) goes NaN at 1/240 on long runs.
SIM_DT = 1.0 / 480.0

_HINGE_NAMES = ("Hinge", "/env/Hinge", "env_Hinge")


def _hinge_joint_index(env) -> int:
    for name in _HINGE_NAMES:
        li = env.get_joint_indices([name])
        if li:
            return int(li[0])
    raise RuntimeError("Could not resolve Hinge joint; check MJCF joint name.")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="sensor_contact_gnp: hinge + scene (single MJCF), backends g/n/p."
    )
    parser.add_argument(
        "-b",
        "--backend",
        choices=tuple(_BACKEND_ALIASES.keys()),
        default="g",
        metavar="g|n|p|...",
        help="g=genesis, n=newton, p=pybullet.",
    )
    parser.add_argument("-c", "--cpu", action="store_true", help="Use CPU (recommended).")
    parser.add_argument("--gpu", action="store_true", help="Use GPU (explicit opt-in).")
    parser.add_argument("-v", "--vis", action="store_true", help="Show viewer when available.")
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
        default=12_000,
        metavar="N",
        help="Simulation steps after warm-up (default exits; use --loop for no limit).",
    )
    parser.add_argument(
        "--loop",
        action="store_true",
        help="Run until Ctrl+C (default is finite --steps).",
    )
    args = parser.parse_args()
    backend = _BACKEND_ALIASES[args.backend]

    if not os.path.isfile(_MJCF):
        raise FileNotFoundError(f"Missing MJCF: {_MJCF}")

    dev = Device.CPU if (args.cpu or not args.gpu) else Device.GPU
    if backend == "genesis":
        if not args.client:
            sim = Unisis(backend="genesis", device=dev, service=None)
        else:
            sim = Unisis(backend="genesis", device=dev)
    elif not args.client:
        sim = Unisis(backend=backend, device=dev, service=None)
    else:
        sim = Unisis(backend=backend, device=dev)

    sim.initialize()
    sim.start_sync()

    sim.add_entity(
        {
            "id": "sensor_contact_env",
            "type": "mjcf",
            "file": _MJCF,
            "position": [0.0, 0.0, 0.0],
            "rotation": [1.0, 0.0, 0.0, 0.0],
        }
    )

    sim.create_scene(
        auto_build=False,
        camera=CameraConfig(
            camera_pos=(2.8, -2.2, 2.0),
            camera_lookat=(0.0, 0.0, 1.0),
            camera_fov=50,
            max_FPS=60,
        ),
        sim_options=SimOptionsConfig(dt=SIM_DT, substeps=4, gravity=(0.0, 0.0, -9.81)),
        rigid_options=RigidOptionsConfig(
            iterations=120,
            ls_iterations=120,
            noslip_iterations=4,
            constraint_timeconst=0.01,
            tolerance=1e-6,
        ),
        show_viewer=False,
        enable_unity_sync=False,
        add_default_ground=False,
    )

    sim.build_scene(sync_entity_pose=False)

    print(
        f"[sensor_contact_gnp] backend={backend}, dt={SIM_DT}, mjcf={_MJCF}. "
        f"{'loop (Ctrl+C)' if args.loop else f'{args.steps} steps'}."
    )

    try:
        for _ in range(8):
            sim.step()
        env = sim.get_entity("sensor_contact_env")
        if env is None:
            raise RuntimeError("Missing entity sensor_contact_env")
        hinge_idx = _hinge_joint_index(env)
        for _ in range(3):
            env.control_joint_positions([0.0], joint_indices=[hinge_idx])
            sim.step()
        sim_time = 0.0
        n = 0
        while args.loop or n < args.steps:
            hinge_target = min(sim_time / 300.0, 1.6)
            env.control_joint_positions(
                [hinge_target], joint_indices=[hinge_idx]
            )
            sim.step()
            sim_time += SIM_DT
            n += 1
    except KeyboardInterrupt:
        pass
    finally:
        sim.stop_sync()
        sim.close_scene()
        print("[sensor_contact_gnp] Done.")


if __name__ == "__main__":
    main()
