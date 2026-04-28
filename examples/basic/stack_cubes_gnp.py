"""
Five identical box primitives stacked on the ground — no robot, no URDF.

Use with Unity sync to compare Genesis vs Newton click-forces on the same stack.

Naming: ``stack_cubes_gnp`` = task ``stack_cubes`` · engines ``g``/``n``/``p`` (no robot segment; see ``unisis-demo-naming``).

Run from repo root (CPU + viewer + Genesis):
  uv run python examples/basic/stack_cubes_gnp.py -b g -c -v

Newton:
  uv run python examples/basic/stack_cubes_gnp.py -b n -c -v

Disable Unity sync:
  uv run python examples/basic/stack_cubes_gnp.py -b g -c -v --no-client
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
from unisis.engine.config import (
    CameraConfig,
    Device,
    RigidOptionsConfig,
    ServiceConfig,
    SimOptionsConfig,
    load_default,
)

# Short flags match other examples (e.g. h1_walk_g): g/n/p.
_BACKEND_ALIASES = {
    "g": "genesis",
    "genesis": "genesis",
    "n": "newton",
    "newton": "newton",
    "p": "pybullet",
    "pybullet": "pybullet",
}

SIM_DT = 0.01
N_CUBES = 5
CUBE_SIZE = 0.1
NEWTON_XPBD_ITERATIONS = 12

# Slightly distinct colors (RGBA) so layers are easy to see in the viewer.
_CUBE_COLORS = (
    (0.92, 0.35, 0.28, 1.0),
    (0.95, 0.65, 0.22, 1.0),
    (0.42, 0.72, 0.38, 1.0),
    (0.35, 0.55, 0.92, 1.0),
    (0.75, 0.45, 0.85, 1.0),
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="stack_cubes_gnp: plane + N dynamic boxes (no robot; backends g/n/p)."
    )
    parser.add_argument(
        "-b",
        "--backend",
        choices=tuple(_BACKEND_ALIASES.keys()),
        default="g",
        metavar="g|n|p|genesis|newton|pybullet",
        help="Physics backend: g=genesis (default), n=newton, p=pybullet.",
    )
    parser.add_argument("-c", "--cpu", action="store_true", help="Use CPU (recommended).")
    parser.add_argument("--gpu", action="store_true", help="Use GPU (explicit opt-in).")
    parser.add_argument("-v", "--vis", action="store_true", help="Open backend viewer if available.")
    parser.add_argument(
        "--no-client",
        dest="client",
        action="store_false",
        default=True,
        help="Disable Unity sync (default: sync on when service is in config).",
    )
    parser.add_argument(
        "--unity-port",
        type=int,
        default=8888,
        help="Unity sync TCP port to listen on (overrides config.yaml service.port).",
    )
    parser.add_argument(
        "--mesh-port",
        type=int,
        default=8889,
        help="Mesh HTTP port to serve unity_mesh_data (overrides config.yaml service.mesh_http_port).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=0,
        help="Stop after this many steps (0 = run until Ctrl+C).",
    )
    args = parser.parse_args()
    backend = _BACKEND_ALIASES[args.backend]

    if not args.client:
        print("[stack_cubes_gnp] Unity sync disabled (--no-client).")

    cfg = load_default()
    if args.client:
        base = cfg["service"]
        service = ServiceConfig(
            host=base.host,
            port=int(args.unity_port),
            mesh_http_port=int(args.mesh_port),
            mesh_url_host=base.mesh_url_host,
        )
    else:
        service = None

    sim = Unisis(
        backend=backend,
        device=Device.CPU if (args.cpu or not args.gpu) else Device.GPU,
        service=service,
    )
    sim.initialize()
    sim.start_sync()

    sim.add_entity({"type": "plane", "position": [0.0, 0.0, 0.0]})

    half = CUBE_SIZE * 0.5
    for i in range(N_CUBES):
        z = half + i * CUBE_SIZE
        sim.add_entity(
            {
                "id": f"stack_cube_{i}",
                "type": "box",
                "size": [CUBE_SIZE, CUBE_SIZE, CUBE_SIZE],
                "position": [0.0, 0.0, z],
                "rotation": [1.0, 0.0, 0.0, 0.0],
                "density": 400.0,
                "collision": True,
                "surface_color": list(_CUBE_COLORS[i]),
            }
        )

    if backend == "newton":
        rigid = RigidOptionsConfig(
            dt=SIM_DT,
            iterations=NEWTON_XPBD_ITERATIONS,
            constraint_solver="Newton",
            enable_collision=True,
            enable_joint_limit=False,
            max_collision_pairs=80,
        )
        sim_options = SimOptionsConfig(dt=SIM_DT, substeps=1, gravity=(0.0, 0.0, -9.81))
        cam_fps = 60
    elif backend == "genesis":
        rigid = RigidOptionsConfig(
            iterations=80,
            ls_iterations=80,
            noslip_iterations=4,
            constraint_timeconst=0.01,
            tolerance=1e-6,
        )
        sim_options = SimOptionsConfig(dt=SIM_DT, gravity=(0.0, 0.0, -9.81))
        cam_fps = 60
    else:
        rigid = RigidOptionsConfig()
        sim_options = SimOptionsConfig(dt=SIM_DT, gravity=(0.0, 0.0, -9.81))
        cam_fps = 60

    sim.create_scene(
        auto_build=False,
        camera=CameraConfig(
            camera_pos=(2.2, -2.2, 1.4),
            camera_lookat=(0.0, 0.0, 0.25),
            camera_fov=50,
            max_FPS=cam_fps,
        ),
        sim_options=sim_options,
        rigid_options=rigid,
        show_viewer=args.vis,
        enable_unity_sync=bool(args.client),
        add_default_ground=False,
    )
    sim.build_scene(sync_entity_pose=True)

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
            print("[stack_cubes_gnp] ESC to quit.")
        except Exception:
            pass

    print(
        f"[stack_cubes_gnp] {N_CUBES} cubes (size {CUBE_SIZE} m), dt={SIM_DT}, backend={backend}. "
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
        print("[stack_cubes_gnp] Done.")


if __name__ == "__main__":
    main()
