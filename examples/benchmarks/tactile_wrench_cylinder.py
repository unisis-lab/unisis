"""Automatically grasp a cylinder and display six-axis fingertip contact force and torque curves."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def contact_wrench(contacts, link_idx, origin, rotation):
    """Contact wrench on one finger, in its local axes about the tactile pad center.

    Only pass contacts between the robot and the grasped object. World-frame
    forces on either side of each contact are converted to finger-local axes.
    """
    import numpy as np

    is_a = contacts["link_a"] == link_idx
    is_b = contacts["link_b"] == link_idx
    selected = is_a | is_b
    force = (
        contacts["force_a"][selected] * is_a[selected, None]
        + contacts["force_b"][selected] * is_b[selected, None]
    ) @ rotation
    # Same pad center as the displacement demo's 8 x 8 sensor grid, in meters.
    lever = (contacts["position"][selected] - origin) @ rotation
    lever -= np.array([0.001, 0.0, 0.045])
    return np.concatenate((force.sum(axis=0), np.cross(lever, force).sum(axis=0)))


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
        help="Show the grasp viewer and six-axis force curves (default).",
    )
    view_group.add_argument(
        "--headless", action="store_false", dest="vis", help="Run without windows."
    )
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")

    import genesis as gs
    import numpy as np
    from genesis.utils.geom import quat_to_R
    from genesis.utils.misc import tensor_to_array

    from unisis import Unisis
    from unisis.engine.config import Device, RigidOptionsConfig, SimOptionsConfig

    sim = Unisis(
        backend="genesis", device=Device.CPU if args.cpu else Device.GPU, service=None
    )
    sim.initialize(precision="32", logging_level="warning")
    plt = None
    fig = None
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
        sim.build_scene(sync_entity_pose=True)
        history = np.zeros((args.steps, 2, 6))
        times = (np.arange(args.steps) + 1) * 0.01
        if args.vis:
            import matplotlib

            if sys.platform == "darwin":
                matplotlib.use("macosx")
            import matplotlib.pyplot as plt

            plt.ion()
            fig, axes = plt.subplots(3, 2, figsize=(11, 8), sharex=True)
            fig.suptitle("Fingertip contact wrench (local axes, about pad center)")
            lines = []
            for component, ax in zip((0, 3, 1, 4, 2, 5), axes.flat):
                label = ("Fx", "Fy", "Fz", "Mx", "My", "Mz")[component]
                unit = "N" if component < 3 else "N m"
                ax.set_title(f"{label} ({unit})")
                ax.set_xlim(0, args.steps * 0.01)
                ax.grid(True, alpha=0.3)
                (left,) = ax.plot([], [], label="Left finger")
                (right,) = ax.plot([], [], label="Right finger")
                lines.append((component, ax, left, right))
            axes[0, 0].legend(loc="upper right")
            axes[-1, 0].set_xlabel("Simulation time (s)")
            axes[-1, 1].set_xlabel("Simulation time (s)")
            fig.tight_layout(rect=(0, 0, 1, 0.95))
            plt.show(block=False)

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

        fingers = [robot.get_link(name) for name in ("left_finger", "right_finger")]
        peaks = np.zeros((2, 6))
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
            contacts = {
                key: tensor_to_array(value)
                for key, value in robot.get_contacts(with_entity=obj).items()
            }
            for index, finger in enumerate(fingers):
                origin = tensor_to_array(finger.get_pos()).reshape(3)
                rotation = quat_to_R(tensor_to_array(finger.get_quat()).reshape(4))
                history[step, index] = contact_wrench(
                    contacts, finger.idx, origin, rotation
                )
            if not np.isfinite(history[step]).all():
                raise RuntimeError("Non-finite fingertip wrench.")
            peaks = np.maximum(peaks, np.abs(history[step]))
            if fig is not None:
                if not plt.fignum_exists(fig.number):
                    break
                if step % 5 == 0 or step == args.steps - 1:
                    for component, ax, left, right in lines:
                        values = history[: step + 1, :, component]
                        left.set_data(times[: step + 1], values[:, 0])
                        right.set_data(times[: step + 1], values[:, 1])
                        low, high = float(values.min()), float(values.max())
                        margin = max(
                            (high - low) * 0.1, 0.01 if component < 3 else 1e-4
                        )
                        ax.set_ylim(low - margin, high + margin)
                    fig.canvas.draw_idle()
                    plt.pause(0.001)
            if step % 25 == 0:
                print(f"step={step} wrench [Fx Fy Fz Mx My Mz] (N, N m):")
                print(np.array2string(history[step], precision=5, suppress_small=True))

        final_pos = tensor_to_array(obj.get_pos()).reshape(3)
        if not np.isfinite(final_pos).all():
            raise RuntimeError("Non-finite object position.")
        lifted = float(final_pos[2] - initial_pos[2])
        print(
            f"{Path(__file__).stem}: lift={lifted:.4f}m lifted={lifted > 0.05} "
            f"peak_force={peaks[:, :3].max():.6f}N "
            f"peak_torque={peaks[:, 3:].max():.6f}N*m"
        )
        if fig is not None and plt.fignum_exists(fig.number):
            print("Grasp complete. Close the force curve window to exit.")
            plt.ioff()
            plt.show(block=True)
    except KeyboardInterrupt:
        print("Simulation interrupted.")
    finally:
        if plt is not None and fig is not None:
            plt.close(fig)
        sim.close_scene(sync_state=False)
        gs.destroy()


if __name__ == "__main__":
    main()
