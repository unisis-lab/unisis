"""M8 screw and fixed steel hex weld nut preview.

The meshes come from assets/mesh_resource/screw and are authored in millimeters, so this
example scales them by 0.001. The screw axis is already local Z. The weld nut's threaded
axis is local Y in the OBJ, so it is rotated 90 degrees about X to align with the screw.

Current status:
- The default `--drive-mode helix` is a no-collision preview. It directly couples screw
  yaw and axial travel by the M8 coarse pitch, so the motion looks like a screw moving
  through a nut, but it does not test physical thread contact.
- `--drive-mode contact` is the collision-enabled experimental version. It still has
  obvious jitter/instability because these imported thread meshes have almost zero
  clearance and are difficult for non-convex mesh contact to solve robustly.

As with bolt_nut_self_screw.py, decimate=False and convexify=False are important in the
contact mode because the thread geometry must remain available to collision detection.
The nut is enlarged only in its radial axes. Do not uniformly scale it to add clearance,
because that also changes the thread pitch.
"""

import argparse
import math
import os

import genesis as gs

M8_COARSE_PITCH = 0.00125
SIM_DT = 0.002


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--vis", action="store_true", default=True)
    parser.add_argument("-g", "--gpu", action="store_true", default=False)
    parser.add_argument(
        "--drive-mode",
        choices=("helix", "contact"),
        default="helix",
        help="helix is a no-collision preview; contact is the jittery experimental collision version",
    )
    parser.add_argument(
        "--pitch",
        type=float,
        default=M8_COARSE_PITCH,
        help="thread pitch used by helix drive [m/rev]",
    )
    parser.add_argument(
        "--angular-speed",
        type=float,
        default=-4.0 * math.pi,
        help="helix drive angular speed about z [rad/s]",
    )
    parser.add_argument(
        "--torque", type=float, default=-0.08, help="driving torque about z [N*m]"
    )
    parser.add_argument(
        "--axial-force",
        type=float,
        default=-0.25,
        help="small preload along z so the thread flanks stay engaged [N]",
    )
    parser.add_argument(
        "--pause-before-drive",
        action="store_true",
        help="pause after build so the initial mesh alignment can be inspected",
    )
    args = parser.parse_args()

    if abs(args.torque) > 0.3:
        raise ValueError(
            f"--torque magnitude must be <= 0.3 N*m to keep the contact stable, got {args.torque}"
        )
    if args.pitch <= 0.0:
        raise ValueError(f"--pitch must be positive, got {args.pitch}")

    gs.init(backend=gs.gpu if args.gpu else gs.cpu, precision="32", seed=0)

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=SIM_DT,
            substeps=40,
        ),
        rigid_options=gs.options.RigidOptions(
            constraint_timeconst=1e-3,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(0.08, -0.11, 0.075),
            camera_lookat=(0.0, 0.0, 0.025),
            camera_fov=35,
            max_FPS=100,
        ),
        show_viewer=args.vis,
        show_FPS=True,
    )

    scene.add_entity(gs.morphs.Plane())

    steel = gs.materials.Rigid(
        rho=7850.0,
        gravity_compensation=1.0 if args.drive_mode == "helix" else 0.0,
    )

    nut = scene.add_entity(
        gs.morphs.Mesh(
            pos=(0.0, 0.0, 0.024),
            euler=(90.0, 0.0, 0.0),
            file="assets/mesh_resource/screw/93337A210_Steel Hex Weld Nut.obj",
            scale=(0.00103, 0.001, 0.00103),
            decimate=False,
            convexify=False,
            fixed=True,
        ),
        material=steel,
        vis_mode="collision",
    )

    # The screw's threaded shank spans roughly z=[-15, 10] mm in mesh space, with the head
    # above it. Placing the screw center at the nut center pre-engages the threads.
    screw = scene.add_entity(
        gs.morphs.Mesh(
            pos=(0.0, 0.0, 0.026),
            euler=(0.0, 0.0, 90.0),
            file="assets/mesh_resource/screw/screw-M8-30.obj",
            scale=0.001,
            decimate=False,
            convexify=False,
            collision=args.drive_mode == "contact",
        ),
        material=steel,
        vis_mode="visual" if args.drive_mode == "helix" else "collision",
    )

    scene.build()
    if args.pause_before_drive:
        input("Press Enter to start driving the screw...")

    horizon = 1200 if "PYTEST_VERSION" not in os.environ else 5
    if args.drive_mode == "helix":
        drive_screw_by_helix(
            scene, screw, args.pitch, args.angular_speed, SIM_DT, horizon
        )
        return

    # A real driver keeps the screw coaxial. Without this light guide, the free rigid body
    # can yaw into the nut and the contact solver ejects it before the helix has a chance
    # to convert torque into axial travel.
    guide_dofs = (0, 1, 3, 4)
    guide_target = screw.get_dofs_position(dofs_idx_local=guide_dofs)
    screw.set_dofs_kp((800.0, 800.0, 0.15, 0.15), dofs_idx_local=guide_dofs)
    screw.set_dofs_kv((30.0, 30.0, 0.01, 0.01), dofs_idx_local=guide_dofs)

    z0 = float(screw.get_pos()[2])
    drive_enabled = True
    for i in range(horizon):
        screw_z = float(screw.get_pos()[2])

        # Latch the driver off before the screw is nearly out of thread engagement.
        if args.torque < 0.0:
            if screw_z < 0.010:
                drive_enabled = False
        else:
            if screw_z > 0.038:
                drive_enabled = False

        drive_ratio = min((i + 1) / 150.0, 1.0) if drive_enabled else 0.0
        screw.control_dofs_position(guide_target, dofs_idx_local=guide_dofs)
        screw.control_dofs_force(
            (args.axial_force, args.torque * drive_ratio),
            dofs_idx_local=(2, 5),
        )
        scene.step()
        if i % 100 == 0:
            print(
                f"step {i:4d}  screw_z = {screw_z * 1e3:6.2f} mm  travel = {(screw_z - z0) * 1e3:6.2f} mm"
            )


def drive_screw_by_helix(scene, screw, pitch, angular_speed, dt, horizon):
    z0 = float(screw.get_pos()[2])
    theta = 0.0
    drive_enabled = True

    for i in range(horizon):
        if drive_enabled:
            theta += angular_speed * dt

        screw_z = z0 + pitch * theta / (2.0 * math.pi)
        if angular_speed < 0.0 and screw_z < 0.010:
            screw_z = 0.010
            drive_enabled = False
        elif angular_speed > 0.0 and screw_z > 0.038:
            screw_z = 0.038
            drive_enabled = False

        yaw = math.radians(90.0) + theta
        screw.set_pos((0.0, 0.0, screw_z), zero_velocity=True)
        screw.set_quat(_quat_from_yaw(yaw), zero_velocity=True)
        scene.step()

        if i % 100 == 0:
            print(
                f"step {i:4d}  screw_z = {screw_z * 1e3:6.2f} mm  travel = {(screw_z - z0) * 1e3:6.2f} mm"
            )


def _quat_from_yaw(yaw):
    half_yaw = 0.5 * yaw
    return (math.cos(half_yaw), 0.0, 0.0, math.sin(half_yaw))


if __name__ == "__main__":
    main()
