"""
Minimal tactile sensor demo: box on floor, sensor on bottom face.

What this demo does:
- Adds a box slightly above the ground; the box falls and rests on the plane.
- Attaches a tactile sensor (ElastomerDisplacement / FLOT) on the *bottom face*
  of the box (the face in contact with the floor).
- Each step, get_sensor_output(handle_id) returns displacement at 4x6 probe points.
- With -v (viewer), a live matplotlib window shows the tactile displacement as a
  vector field (engine-agnostic; only matplotlib + numpy). Requires matplotlib.
- With --client (default), Unity sync is enabled: start this demo first, then run
  Unity and connect; tactile overlay appears on the right in Unity.

What the printed numbers are:
- NOT force. They are *displacement* (位移) in meters: the estimated deformation
  of the elastomer at each probe, in 3D. So out["displacement"] has shape (24, 3).
- "displacement magnitude" = L2 norm per probe (how much the surface is displaced).
- Step 0: ~0 (no contact yet). After settling: small non-zero values (e.g. ~4e-5 m)
  from the floor pressing on the bottom face.

Usage:
  uv run python examples/unisis_example/tactile/tactile_demo.py --cpu -v
  uv run python examples/unisis_example/tactile/tactile_demo.py --cpu -v --no-client  # no Unity sync
"""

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
    ServiceConfig,
    SimOptionsConfig,
    load_default,
)
from unisis.utils import get_example_root

_root = get_example_root(__file__)

SIM_DT = 0.002
PRINT_TACTILE_EVERY = 100
BOX_SIZE = 0.08
# Tactile grid on bottom face of box (link-local: z = -BOX_SIZE/2)
GRID_LO = (-BOX_SIZE / 2, -BOX_SIZE / 2, -BOX_SIZE / 2)
GRID_HI = (BOX_SIZE / 2, BOX_SIZE / 2, -BOX_SIZE / 2)
NORMAL = (0.0, 0.0, -1.0)
NX, NY = 4, 6


def main():
    parser = argparse.ArgumentParser(description="Unisis tactile sensor (Genesis) demo")
    parser.add_argument("-v", "--vis", action="store_true", help="Show viewer")
    parser.add_argument("-c", "--cpu", action="store_true", help="Use CPU")
    parser.add_argument(
        "--steps",
        type=int,
        default=500,
        help="Number of simulation steps (default 500)",
    )
    parser.add_argument(
        "--no-client",
        dest="client",
        action="store_false",
        default=True,
        help="Disable Unity sync (enabled by default so Unity can show tactile overlay)",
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
    args = parser.parse_args()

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
    if not args.client:
        print(
            "[Unity] Sync disabled with --no-client; Unity will not receive tactile data."
        )
    sim = Unisis(
        backend="genesis",
        service=service,
        device=Device.CPU if args.cpu else Device.GPU,
    )
    sim.initialize()
    sim.start_sync()

    sim.add_entity({"type": "plane", "position": [0, 0, 0]})
    box_entity = sim.add_entity(
        {
            "type": "box",
            "size": [BOX_SIZE, BOX_SIZE, BOX_SIZE],
            "position": [0.2, 0.0, BOX_SIZE / 2 + 0.02],
            "surface_color": [0.2, 0.5, 0.9],
        }
    )

    sim.create_scene(
        auto_build=False,
        camera=CameraConfig(
            camera_pos=(0.5, -0.5, 0.8),
            camera_lookat=(0.15, 0.0, 0.2),
            camera_fov=40,
            max_FPS=60,
        ),
        sim_options=SimOptionsConfig(dt=SIM_DT, gravity=(0.0, 0.0, -9.81)),
        rigid_options=RigidOptionsConfig(
            iterations=100,
            ls_iterations=100,
            noslip_iterations=5,
            constraint_timeconst=0.01,
            tolerance=1e-6,
        ),
        show_viewer=args.vis,
        enable_unity_sync=args.client,
    )

    links = box_entity.get_links()
    link_name = links[0]["name"] if links else "link_0"

    tactile_handle = sim.add_entity_sensor(
        box_entity,
        {
            "type": "tactile",
            "link": link_name,
            "layout": "grid_on_plane",
            "grid_lo": GRID_LO,
            "grid_hi": GRID_HI,
            "normal": NORMAL,
            "nx": NX,
            "ny": NY,
            "probe_radius": 0.002,
            "dilate_coefficient": 1e1,
            "shear_coefficient": 1e-2,
            "twist_coefficient": 1e-2,
            "draw_debug": args.vis,
        },
    )

    # Engine-agnostic tactile displacement plot (Unisis-only; no Genesis dependency)
    plotter = None
    if args.vis:
        from unisis.sensors.tactile import grid_on_plane
        from unisis.sensors.tactile_plot import (
            TactileDisplacementPlot,
            is_matplotlib_available,
        )

        if is_matplotlib_available():
            pos = grid_on_plane(GRID_LO, GRID_HI, NORMAL, NX, NY)
            plotter = TactileDisplacementPlot(
                pos,
                NORMAL,
                title="Tactile Displacement (box bottom)",
                scale_factor=1.0,
                max_magnitude=1.0e-4,
            )
            if plotter.build():
                print("[Tactile] Live displacement plot window enabled (matplotlib).")
            else:
                plotter = None
        else:
            print("[Tactile] matplotlib not available, skipping displacement plot.")

    sim.build_scene(sync_entity_pose=True)

    print(
        f"[Tactile] Sensor handle={tactile_handle}, link={link_name}, grid {NX}x{NY} (run {args.steps} steps)"
    )

    for step in range(args.steps):
        sim.step()
        out = sim.get_sensor_output(tactile_handle)
        disp = out.get("displacement")
        n_probes = out.get("n_probes", 0)
        if plotter is not None and disp is not None:
            plotter.update(disp)
        if disp is not None and step % PRINT_TACTILE_EVERY == 0:
            mag = np.linalg.norm(disp, axis=-1)
            print(
                f"  step {step}: n_probes={n_probes}, "
                f"displacement magnitude mean={mag.mean():.2e} max={mag.max():.2e}"
            )

    if plotter is not None:
        plotter.close()
    sim.close_scene()
    if args.client:
        sim.stop_sync()
    print("Done.")


if __name__ == "__main__":
    main()
