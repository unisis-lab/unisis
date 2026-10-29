"""
Franka keyed grasp + left-finger GelSight speckle. MP4: LEFT=3D camera, RIGHT=speckle.

Reuses tuned motion from franka_grasp_kinematic_g.py (precomputed IK, no per-step IK).

Run:
  uv run python examples/sensors/tactile/franka_grasp_kinematic_gelsight_g.py
  uv run python examples/sensors/tactile/franka_grasp_kinematic_gelsight_g.py --steps 120
Log: tail -f /tmp/franka_gelsight_kinematic_compare.log
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

import genesis as gs
import genesis.utils.geom as gu
import numpy as np
from genesis.utils.misc import tensor_to_array

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from examples.sensors.tactile import franka_gelsight_auto_g as gsg
from examples.sensors.tactile import franka_grasp_kinematic_g as kin

OUT_MP4 = (
    Path(__file__).resolve().parent / "output" / "franka_gelsight_kinematic_compare.mp4"
)
LOG_EVERY_SIM_S = 1.0


def _finger_pose_at_grasp_ready() -> tuple[np.ndarray, np.ndarray]:
    """Mini build: left_finger pose at tuned hover (matches kinematic grasp)."""
    probe = gs.Scene(sim_options=gs.options.SimOptions(dt=1.0 / 60))
    gsg._add_floor(probe)
    franka = probe.add_entity(gs.morphs.MJCF(file="xml/franka_emika_panda/panda.xml"))
    probe.build(n_envs=0)
    ee = franka.get_link(kin.EE_LINK)
    motors = np.arange(franka.n_dofs - 2)
    gx, gy = kin._grasp_xy()
    pre_pos = np.array([gx, gy, kin.ROBOT_INIT_HEIGHT], dtype=np.float64)
    q = franka.inverse_kinematics(
        link=ee, pos=pre_pos, quat=kin.GRASP_QUAT, dofs_idx_local=motors
    )
    franka.set_qpos(q)
    probe.step()
    return gsg._finger_pose(franka, franka.get_link(gsg.LEFT_FINGER))


def _log(msg: str) -> None:
    print(msg, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-v", "--vis", action="store_true")
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Cap simulation steps (60 Hz); omit to run full --seconds clip",
    )
    args = parser.parse_args()

    gs.init(
        backend=gs.gpu if args.gpu else gs.cpu,
        precision="64",
        logging_level="info",
    )

    speckle = gsg._make_speckle_texture()
    t0 = time.monotonic()

    with tempfile.TemporaryDirectory() as tmp:
        tex_path = Path(tmp) / "speckle.png"
        gsg._save_texture(speckle, tex_path)
        tex_surface = gs.surfaces.Default(
            diffuse_texture=gs.textures.ImageTexture(image_path=str(tex_path)),
            vis_mode="visual",
            smooth=True,
        )

        scene = gs.Scene(
            sim_options=gs.options.SimOptions(
                dt=1.0 / 60, substeps=2, gravity=(0.0, 0.0, -9.81)
            ),
            rigid_options=gs.options.RigidOptions(enable_self_collision=False),
            fem_options=gs.options.FEMOptions(
                use_implicit_solver=True,
                pcg_threshold=1e-8,
                n_pcg_iterations=120,
                enable_vertex_constraints=True,
                damping_alpha=1.0,
                damping_beta=5e-3,
            ),
            coupler_options=gs.options.SAPCouplerOptions(
                enable_rigid_fem_contact=gsg.FRANKA_ENABLE_RIGID_FEM_CONTACT,
                fem_floor_contact_type="none",
                pcg_threshold=1e-8,
            ),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=gsg.CAM_POS,
                camera_lookat=gsg.CAM_LOOKAT,
                refresh_rate=60,
            ),
            show_viewer=args.vis,
        )

        gsg._add_floor(scene)
        franka = scene.add_entity(
            gs.morphs.MJCF(file="xml/franka_emika_panda/panda.xml")
        )
        scene.add_entity(
            morph=gs.morphs.Sphere(
                radius=kin.SPHERE_RADIUS,
                pos=(*kin.SPHERE_INIT_XY, kin.SPHERE_RADIUS),
            ),
            material=gs.materials.Rigid(rho=300.0, friction=0.6, coup_friction=0.6),
            surface=gs.surfaces.Default(color=(1.0, 0.5, 0.5, 1.0)),
        )

        finger_link = franka.get_link(gsg.LEFT_FINGER)
        _log("[1/4] Probing left_finger pose at tuned hover...")
        f_trans, f_quat = _finger_pose_at_grasp_ready()
        pad_center_world = gsg._pad_center_world(f_trans, f_quat)

        gel_pad = scene.add_entity(
            morph=gs.morphs.Box(
                size=gsg.PAD_SIZE_LOCAL,
                pos=tuple(pad_center_world.tolist()),
                quat=tuple(float(x) for x in f_quat),
                nobisect=False,
                maxvolume=gsg.PAD_MAXVOLUME,
            ),
            material=gs.materials.FEM.Elastic(
                E=gsg.PAD_FEM_E,
                nu=0.45,
                rho=1000.0,
                model="linear_corotated",
                friction_mu=0.6,
            ),
            surface=gs.surfaces.Default(color=(0.35, 0.35, 0.35, 1.0)),
        )
        vis_pad = scene.add_entity(
            morph=gs.morphs.Box(
                size=gsg.PAD_SIZE_LOCAL,
                pos=tuple(pad_center_world.tolist()),
                quat=tuple(float(x) for x in f_quat),
                fixed=True,
            ),
            material=gs.materials.Rigid(),
            surface=tex_surface,
        )

        cam = scene.add_camera(
            res=(gsg.PANEL_RES, gsg.PANEL_RES),
            pos=gsg.CAM_POS,
            lookat=gsg.CAM_LOOKAT,
            fov=40,
            GUI=False,
        )

        scene.build(n_envs=0)

        motors_dof = np.arange(franka.n_dofs - 2)
        fingers_dof = np.arange(franka.n_dofs - 2, franka.n_dofs)
        ee_link = franka.get_link(kin.EE_LINK)
        all_dof = np.arange(franka.n_dofs)
        franka.set_dofs_kp(
            [4500, 4500, 3500, 3500, 2000, 2000, 2000, 40, 40],
            dofs_idx_local=all_dof,
        )
        franka.set_dofs_kv(
            [450, 450, 350, 350, 200, 200, 200, 8, 8],
            dofs_idx_local=all_dof,
        )

        sim_hz = 60
        full_horizon = int(args.seconds * sim_hz)
        if args.steps is not None:
            horizon = min(full_horizon, max(1, args.steps))
        else:
            horizon = full_horizon
        build_seconds = horizon / sim_hz
        _log(
            f"[2/4] Precomputing keyed trajectory "
            f"({build_seconds:.2f}s / {args.seconds:.0f}s sim, {horizon} steps)..."
        )
        arm_traj, finger_traj, _ = kin._build_keyed_trajectory(
            franka, ee_link, motors_dof, sim_hz, build_seconds
        )

        gx, gy = kin._grasp_xy()
        q0 = franka.inverse_kinematics(
            link=ee_link,
            pos=np.array([gx, gy, kin.ROBOT_INIT_HEIGHT]),
            quat=kin.GRASP_QUAT,
            dofs_idx_local=motors_dof,
        )
        franka.set_qpos(q0)
        franka.control_dofs_position(q0[motors_dof], motors_dof)
        franka.control_dofs_position(kin.FINGER_OPEN, fingers_dof)

        trans0, quat0 = gsg._finger_pose(franka, finger_link)
        rest_world = tensor_to_array(gel_pad.init_positions, dtype=np.float64)
        mount_rest_local = gsg._world_to_local(rest_world, trans0, quat0)
        tris = np.asarray(gel_pad.surface_triangles, dtype=np.int64)
        pad_contact = gsg._build_pad_contact_face(mount_rest_local, tris)
        n_shell, n_contact_free = gsg._mount_pad_shell(
            gel_pad, mount_rest_local, franka, finger_link
        )
        _log(
            f"  Settling pad (shell pinned={n_shell}, contact free={n_contact_free})..."
        )
        rest_world, rest_local = gsg._settle_pad_on_finger(
            scene,
            gel_pad,
            franka,
            finger_link,
            motors_dof,
            fingers_dof,
            q0,
            kin.FINGER_OPEN,
            mount_rest_local,
        )
        gsg._sync_visual_pad(vis_pad, franka, finger_link)

        _log(
            f"  shell_pinned={n_shell} contact_free={n_contact_free} "
            f"fem_verts={gel_pad.n_vertices} maxvolume={gsg.PAD_MAXVOLUME:.2e} "
            f"EE_TOWARD_ROBOT={kin.EE_TOWARD_ROBOT}"
        )

        _log("[3/4] Building rest speckle panel (finger-local)...")
        rest_img = gsg._rasterize_speckle_rest(pad_contact, speckle)
        warper = gsg._build_warper(pad_contact, rest_img)

        frame_stride = max(1, int(round(sim_hz / gsg.VIDEO_FPS)))
        if "PYTEST_VERSION" in os.environ:
            horizon = 40
            frame_stride = 8

        frames: list[np.ndarray] = []
        gsg._sync_visual_pad(vis_pad, franka, finger_link)
        rgb0, _, _, _ = cam.render(rgb=True, force_render=True)
        frames.append(
            gsg._compose_frame(rgb0, warper.warp(rest_local, rest_local, pad_contact))
        )
        _log(
            f"[4/4] Sim + record: {horizon}/{full_horizon} steps, "
            f"MP4 layout LEFT=3D RIGHT=speckle @ {gsg.VIDEO_FPS:.0f} fps -> {OUT_MP4}"
        )

        log_stride = max(1, int(round(LOG_EVERY_SIM_S * sim_hz)))
        last_log = time.monotonic()

        for step in range(horizon):
            franka.control_dofs_position(arm_traj[step], motors_dof)
            franka.control_dofs_position(float(finger_traj[step]), fingers_dof)
            gsg._mount_pad_shell(gel_pad, mount_rest_local, franka, finger_link)
            scene.step()

            if (step + 1) % frame_stride != 0:
                continue

            gsg._sync_visual_pad(vis_pad, franka, finger_link)
            pos_local = gsg._pad_positions_local(
                gel_pad, franka, finger_link, rest_local
            )
            gsg._update_warper(warper, pos_local, rest_local, pad_contact)
            speckle_img = warper.warp(pos_local, rest_local, pad_contact)
            rgb, _, _, _ = cam.render(rgb=True, force_render=True)
            frames.append(gsg._compose_frame(rgb, speckle_img))

            if step % log_stride == 0 or step == horizon - 1:
                t_sim = step / sim_hz
                pct = 100.0 * (step + 1) / horizon
                d_y = np.linalg.norm(
                    (pos_local - rest_local)[pad_contact.contact_vert_idx, 1]
                )
                wall = time.monotonic() - t0
                _log(
                    f"  progress {pct:5.1f}%  t={t_sim:.1f}s/{args.seconds:.0f}s  "
                    f"frames={len(frames)}  pad_y_disp={d_y * 1e3:.2f}mm  wall={wall:.0f}s"
                )
                last_log = time.monotonic()

        _log(f"Encoding MP4 ({len(frames)} frames)...")
        gsg._write_mp4(OUT_MP4, frames, gsg.VIDEO_FPS)
        _log(f"Done. wall={time.monotonic() - t0:.0f}s  -> {OUT_MP4}")


if __name__ == "__main__":
    main()
