from __future__ import annotations

"""Minimal Unisis + Newton tube/rack scene for integration debugging.

This file keeps Unisis in the loop while using the Newton backend, so it is the
bridge between raw Newton experiments and the synthesis contact examples.

Run:
    .venv/bin/python examples/synthesis/diff_sim_test/unisis_newton_tube_scene.py

Useful args:
    --cpu             Run Newton/Warp on CPU.
    --headless        Run without the Newton ViewerGL window.
    --steps N         Number of simulation steps to run. Default: 2000.
    --print-every N   Print object poses every N steps. Default: 100.
    --with-franka     Also add the FR3 URDF through Unisis.
"""

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from unisis import Unisis
from unisis.engine.config import Device, ServiceConfig

ASSETS = _PROJECT_ROOT / "assets"
FRANKA_URDF = ASSETS / "franka_emika_panda" / "urdf" / "fr3_franka_hand.urdf"
TUBE_MESH = ASSETS / "mesh_resource" / "lab" / "tube.glb"
RACK_MESH = ASSETS / "mesh_resource" / "lab" / "tube_rack.glb"

TABLE_POS = (0.5, 0.0, 0.11)
TUBE_POS = (0.45, -0.1, 0.45)
CYLINDER_POS = (0.35, -0.1, 0.45)
RACK_POS = (0.55, 0.2, 0.45)
TUBE_EULER_DEG = (0.0, 0.0, 0.0)
CYLINDER_EULER_DEG = (0.0, 90.0, 0.0)
RACK_EULER_DEG = (0.0, 0.0, 0.0)


def _add_scene(sim: Unisis, *, with_franka: bool) -> None:
    if with_franka:
        sim.add_entity(
            {
                "id": "franka",
                "type": "urdf",
                "file": str(FRANKA_URDF),
                "position": [0.0, 0.0, 0.0],
                "use_fixed_base": True,
                "enable_self_collisions": True,
                "ignore_inertial_definitions": True,
            }
        )
    sim.add_entity(
        {
            "id": "table",
            "type": "box",
            "size": [0.5, 0.8, 0.2],
            "position": list(TABLE_POS),
            "gravity_compensation": True,
        }
    )
    sim.add_entity(
        {
            "id": "tube",
            "type": "mesh",
            "file": str(TUBE_MESH),
            "position": list(TUBE_POS),
            "euler": list(TUBE_EULER_DEG),
            "scale": 1.0,
        }
    )
    sim.add_entity(
        {
            "id": "cylinder_tube",
            "type": "cylinder",
            "position": list(CYLINDER_POS),
            "euler": list(CYLINDER_EULER_DEG),
            "radius": 0.025,
            "height": 0.18,
        }
    )
    sim.add_entity(
        {
            "id": "rack",
            "type": "mesh",
            "file": str(RACK_MESH),
            "position": list(RACK_POS),
            "euler": list(RACK_EULER_DEG),
            "scale": 1.0,
        }
    )


def _pose_text(sim: Unisis, entity_id: str) -> str:
    entity = sim.get_entity(entity_id)
    if entity is None:
        return f"{entity_id}=<missing>"
    return f"{entity_id}_pos={entity.position} {entity_id}_quat_wxyz={entity.rotation}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Direct UniSis Newton tube/rack scene."
    )
    parser.add_argument("--cpu", action="store_true", help="Run Newton/Warp on CPU.")
    parser.add_argument("--headless", action="store_true", help="Run without ViewerGL.")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--print-every", type=int, default=100)
    parser.add_argument("--with-franka", action="store_true")
    args = parser.parse_args()

    sim = Unisis(
        backend="newton",
        device=Device.CPU if args.cpu else Device.GPU,
        service=ServiceConfig(
            host="0.0.0.0",
            port=8888,
            mesh_http_port=8080,
            mesh_url_host="<服务器IP>",
        ),
    )
    sim.initialize()
    _add_scene(sim, with_franka=args.with_franka)
    sim.create_scene(
        show_viewer=not args.headless,
        enable_unity_sync=True,
        newton_solver="mujoco",
        nan_recovery="raise",
    )
    print(f"[UnisisNewtonTube] backend=newton franka={args.with_franka}")
    try:
        for step_idx in range(args.steps):
            sim.step()
            if not args.headless and not sim.is_interactive_viewer_running():
                break
            if args.print_every > 0 and step_idx % args.print_every == 0:
                sim.sync_entities_from_scene()
                print(
                    f"step={step_idx} "
                    f"{_pose_text(sim, 'tube')} "
                    f"{_pose_text(sim, 'cylinder_tube')} "
                    f"{_pose_text(sim, 'rack')}"
                )
    finally:
        sim.close_scene(sync_state=False)


if __name__ == "__main__":
    main()
