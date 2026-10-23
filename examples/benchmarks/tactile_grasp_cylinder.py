"""Automatically grasp a cylinder and display the grasp and fingertip tactile images."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=400)
    device_group = parser.add_mutually_exclusive_group()
    device_group.add_argument("--cpu", action="store_true", help="Use CPU.")
    device_group.add_argument("--gpu", action="store_true", help="Use GPU (default).")
    view_group = parser.add_mutually_exclusive_group()
    view_group.add_argument(
        "--viewer",
        "--vis",
        action="store_true",
        dest="vis",
        default=True,
        help="Show the grasp viewer and tactile images (default).",
    )
    view_group.add_argument(
        "--headless", action="store_false", dest="vis", help="Run without windows."
    )
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")

    import genesis as gs
    import numpy as np
    from genesis.utils.misc import tensor_to_array

    from unisis import Unisis
    from unisis.engine.config import Device, RigidOptionsConfig, SimOptionsConfig
    from unisis.sensors import TactileDisplacementPlot, grid_on_plane

    sim = Unisis(
        backend="genesis", device=Device.CPU if args.cpu else Device.GPU, service=None
    )
    sim.initialize(precision="32", logging_level="warning")
    plots = []
    try:
        sim.add_entity({"id": "ground", "type": "plane"})
        franka = sim.add_entity(
            {
                "id": "franka",
                "type": "mjcf",
                "file": "xml/franka_emika_panda/panda.xml",
            }
        )
        target_object = sim.add_entity(
            {
                "id": "object",
                "type": "cylinder",
                "radius": 0.02,
                "height": 0.04,
                "position": [0.5, 0.0, 0.02],
                "density": 300.0,
                "collision": True,
                "surface_color": [0.3, 0.55, 0.9],
            }
        )
        sim.create_scene(
            auto_build=False,
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(1.5, 0.0, 0.7), camera_lookat=(0.4, 0.0, 0.1)
            ),
            sim_options=SimOptionsConfig(dt=0.01, substeps=4),
            rigid_options=RigidOptionsConfig(
                constraint_timeconst=0.01, box_box_detection=True
            ),
            show_viewer=args.vis,
            enable_unity_sync=False,
            add_default_ground=False,
        )
        normal = (0.0, -1.0, 0.0)
        lo, hi = (-0.006, 0.0, 0.04), (0.008, 0.0, 0.05)
        handles = []
        for link in ("left_finger", "right_finger"):
            handle = sim.add_entity_sensor(
                franka,
                {
                    "type": "tactile",
                    "link": link,
                    "mode": "elastomer",
                    "layout": "grid_on_plane",
                    "grid_lo": lo,
                    "grid_hi": hi,
                    "normal": normal,
                    "nx": 8,
                    "ny": 8,
                    "probe_radius": 0.002,
                    "track_entity_id": ["object"],
                    "lambda_d": 5000.0,
                    "lambda_s": 4000.0,
                    "dilate_scale": 1.0,
                    "shear_scale": 1.0,
                    "n_sample_points": 1000,
                    "draw_debug": args.vis,
                },
            )
            handles.append(handle)
        sim.build_scene(sync_entity_pose=True)

        if args.vis:
            for label in ("left", "right"):
                plot = TactileDisplacementPlot(
                    grid_on_plane(lo, hi, normal, 8, 8),
                    normal,
                    title=f"{label}: elastomer (m)",
                    scale_factor=10.0,
                    max_magnitude=0.001,
                    marker_size=90.0,
                )
                plots.append(plot)
                if not plot.build():
                    raise RuntimeError(f"Cannot open the {label} tactile image window.")

        robot = franka.backend_entity
        arm_dofs, finger_dofs = np.arange(7), np.arange(7, 9)
        robot.set_dofs_kp([100.0, 100.0], finger_dofs)
        robot.set_dofs_kv([10.0, 10.0], finger_dofs)
        hand = robot.get_link("hand")
        obj = target_object.backend_entity
        initial_pos = tensor_to_array(obj.get_pos()).reshape(3).copy()
        hover = np.array([*initial_pos[:2], 0.18], dtype=gs.np_float)
        grasp = np.array([*initial_pos[:2], 0.125], dtype=gs.np_float)
        lift = np.array([*initial_pos[:2], 0.30], dtype=gs.np_float)
        quat = np.array([0.0, 0.0, 1.0, 0.0], dtype=gs.np_float)
        qpos = robot.inverse_kinematics(
            link=hand, pos=hover, quat=quat, dofs_idx_local=arm_dofs
        )
        robot.set_qpos(qpos[arm_dofs], arm_dofs)
        robot.set_qpos([0.04, 0.04], finger_dofs)

        peaks = np.zeros(2)
        phase_before = None
        print(
            f"Automatic grasp: {Path(__file__).stem} "
            f"device={gs.device} steps={args.steps}"
        )
        for step in range(args.steps):
            if step < 40:
                phase, target = "hover", hover
            elif step < 100:
                phase = "descend"
                target = hover + (grasp - hover) * ((step - 39) / 60)
            elif step < 150:
                phase, target = "close", grasp
            elif step < 250:
                phase = "lift"
                target = grasp + (lift - grasp) * ((step - 149) / 100)
            else:
                phase, target = "hold", lift
            if phase != phase_before:
                print(f"step={step} phase={phase}")
                phase_before = phase
            qpos = robot.inverse_kinematics(
                link=hand, pos=target, quat=quat, dofs_idx_local=arm_dofs
            )
            robot.control_dofs_position(qpos[arm_dofs], arm_dofs)
            robot.control_dofs_position(-0.03 if step >= 100 else 0.04, finger_dofs)
            sim.step()
            for index, handle in enumerate(handles):
                displacement = sim.get_sensor_output(handle)["displacement"]
                if not np.isfinite(displacement).all():
                    raise RuntimeError("Non-finite tactile reading.")
                magnitude = float(np.linalg.norm(displacement, axis=-1).max())
                peaks[index] = max(peaks[index], magnitude)
                if plots and step % 5 == 0:
                    plots[index].update(displacement)
            if step % 25 == 0:
                print(
                    f"step={step} peak_left={peaks[0]:.6f}m peak_right={peaks[1]:.6f}m"
                )

        final_pos = tensor_to_array(obj.get_pos()).reshape(3)
        if not np.isfinite(final_pos).all():
            raise RuntimeError("Non-finite object position.")
        lifted = float(final_pos[2] - initial_pos[2])
        print(
            f"{Path(__file__).stem}: lift={lifted:.4f}m lifted={lifted > 0.05} "
            f"peak_left={peaks[0]:.6f}m peak_right={peaks[1]:.6f}m "
            f"touch_detected={bool((peaks > 0).any())}"
        )
    except KeyboardInterrupt:
        print("Simulation interrupted.")
    finally:
        for plot in plots:
            plot.close()
        sim.close_scene(sync_state=False)
        gs.destroy()


if __name__ == "__main__":
    main()
