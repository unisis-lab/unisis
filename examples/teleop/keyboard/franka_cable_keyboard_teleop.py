# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

###########################################################################
# Franka cable keyboard teleop (cloned from newton.examples franka_cable_ik_pick_place)
#
# Same MuJoCo arm + VBD cable + SolverCoupledProxy stack as the official
# pick-and-place demo, but EE / gripper targets come from keyboard instead
# of scripted keyframes.
#
# Keys (ViewerGL camera still uses WASD/QE — do not reuse those):
#   I/K  +Y / -Y     J/L  -X / +X     U/O  +Z / -Z
#   [/]  yaw left / right about world Z
#   C    close gripper     V  open gripper
#   R    reset EE above cable
#
# Run (CPU default):
#   uv run python examples/teleop/keyboard/franka_cable_keyboard_teleop.py --device cpu
###########################################################################

from __future__ import annotations

import math

import newton
import newton.examples
import newton.ik as ik
import newton.utils
import numpy as np
import warp as wp
from newton.solvers import SolverMuJoCo, SolverVBD
from newton.solvers.experimental.coupled import SolverCoupled, SolverCoupledProxy

# EE teleop rates (world frame). Avoid WASD/QE — those drive the ViewerGL camera.
_EE_SPEED_M_S = 0.22
_EE_YAW_RAD_S = 1.2
_CONTROLS_HELP = (
    "KEYBOARD TELEOP: I/K ±Y  J/L ±X  U/O ±Z  [/] yaw  C close  V open  R reset"
)

# Initial Franka joint configuration (7 arm + 2 finger).
FRANKA_Q = [
    -3.6802115e-03,
    2.3901723e-02,
    3.6804110e-03,
    -2.3683236e00,
    -1.2918962e-04,
    2.3922248e00,
    7.8549200e-01,
    0.04,
    0.04,
]

# Cable: 19 capsule segments spaced 0.02 m (20 nodes), radius 0.005 m, per IsaacLab.
CABLE_CENTER = wp.vec3(0.5, 0.0, 0.256)
CABLE_LENGTH = 0.38
CABLE_CONTACT_KE = 1.0e4
CABLE_CONTACT_KD = 1.0e-5 * CABLE_CONTACT_KE

# Top-down gripper orientation: 180 deg about world x flips the hand z-axis to -z.
GRIPPER_DOWN = (1.0, 0.0, 0.0, 0.0)  # (qx, qy, qz, qw)

# Finger joint targets [m] (per finger). The fingers solve in MuJoCo where the cable is
# absent, so a full close ratchets shut through the lagged proxy contact and extrudes the
# thin cable. Instead the grasp closes to GRIP_CLOSE to capture, then holds GRIP_HOLD (just
# under the cable radius) so the fingers pinch firmly without ratcheting past it.
GRIP_OPEN = 0.04
GRIP_CLOSE = 0.0
GRIP_HOLD = 0.0  # held finger position once grasped
GRIP_FORCE = 1500.0  # gripper effort limit [N] (IsaacLab panda_hand)
GRIP_STIFFNESS = 1000.0  # finger PD stiffness [N/m] (IsaacLab panda_hand)


@wp.kernel
def set_gripper_q(
    joint_q: wp.array2d[float], finger_pos: wp.array[float], idx0: int, idx1: int
):
    world_idx = wp.tid()
    joint_q[world_idx, idx0] = finger_pos[world_idx]
    joint_q[world_idx, idx1] = finger_pos[world_idx]


@wp.kernel
def set_task_targets(
    target_positions: wp.array[wp.vec3],
    target_rotations: wp.array[wp.vec4],
    finger_pos: wp.array[float],
    pos: wp.vec3,
    rot: wp.vec4,
    grip_width: float,
):
    world_idx = wp.tid()
    target_positions[world_idx] = pos
    target_rotations[world_idx] = rot
    finger_pos[world_idx] = grip_width


def _find_label_index(labels: list[str], suffix: str) -> int:
    for index, label in enumerate(labels):
        if label.endswith(suffix):
            return index
    raise ValueError(f"Could not find label ending in {suffix!r}")


class Example:
    def __init__(self, viewer, args):
        self.viewer = viewer
        self.sim_time = 0.0
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.sim_substeps = max(1, int(args.substeps))
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.use_graph = bool(args.graph_capture)
        self.world_count = max(1, int(args.world_count))
        self.payload_segments = max(2, int(args.payload_segments))
        self.payload_radius = float(args.payload_radius)
        # Working-surface height: the cable rests on it and the arm is mounted on it.
        self.surface_z = float(CABLE_CENTER[2]) - self.payload_radius

        self._build_scene()
        self.use_graph = self.use_graph and self.device.is_cuda
        self.control = self.model.control()
        self._build_solvers(args)
        self._build_ik()

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.collision_pipeline = newton.CollisionPipeline(
            self.model,
            broad_phase="explicit",
            shape_pairs_filtered=self._ground_shape_pairs(),
        )
        self.contacts = self.collision_pipeline.contacts()
        self.solver.prepare_contacts(self.contacts)

        newton.examples.configure_coupled_view(self, args)
        if self.world_count > 1:
            self.viewer.set_world_offsets((1.1, 1.1, 0.0))
        if isinstance(self.viewer, newton.viewer.ViewerGL):
            scale = max(1.0, float(np.sqrt(self.world_count)))
            self.viewer.set_camera(
                pos=wp.vec3(0.9 * scale, -1.4 * scale, 0.9 * scale),
                pitch=-22.0,
                yaw=120.0,
            )
            if hasattr(self.viewer.camera, "look_at"):
                self.viewer.camera.look_at(wp.vec3(0.45, 0.0, 0.28))

        newton.eval_fk(
            self.model, self.model.joint_q, self.model.joint_qd, self.state_0
        )
        newton.eval_fk(
            self.model, self.model.joint_q, self.model.joint_qd, self.state_1
        )

        print(_CONTROLS_HELP, flush=True)
        self.capture()

    # ------------------------------------------------------------------
    # Scene
    # ------------------------------------------------------------------
    @staticmethod
    def _add_franka(builder, base_z):
        """Add the Franka FR3 arm URDF mounted on the working surface and seed its config."""
        builder.add_urdf(
            newton.utils.download_asset("franka_emika_panda")
            / "urdf/fr3_franka_hand.urdf",
            xform=wp.transform(wp.vec3(0.0, 0.0, base_z), wp.quat_identity()),
            floating=False,
            enable_self_collisions=False,
            parse_visuals_as_colliders=False,
            force_show_colliders=False,
        )
        builder.joint_q[: len(FRANKA_Q)] = FRANKA_Q
        builder.joint_target_q[: len(FRANKA_Q)] = FRANKA_Q

    def _build_scene(self):
        template = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        template.rigid_gap = 0.01
        SolverMuJoCo.register_custom_attributes(template)
        SolverVBD.register_custom_attributes(template)
        self._emit_template(template)

        bodies_per_world = template.body_count
        joints_per_world = template.joint_count
        shapes_per_world = template.shape_count

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        builder.rigid_gap = template.rigid_gap
        builder.replicate(template, world_count=self.world_count)
        self._expand_world_indices(bodies_per_world, joints_per_world, shapes_per_world)

        # Working surface (cable rests on it).
        plane_cfg = newton.ModelBuilder.ShapeConfig(
            ke=CABLE_CONTACT_KE, kd=CABLE_CONTACT_KD, mu=1.0, margin=0.0, gap=0.01
        )
        self.ground_shapes = [
            builder.add_ground_plane(
                height=self.surface_z,
                cfg=plane_cfg,
                label="cable_ground_plane",
            )
        ]

        builder.color()
        self.model = builder.finalize()
        self.device = self.model.device

        # Uniform rigid contact material across all shapes (IsaacLab NewtonModelCfg).
        self.model.shape_material_ke.fill_(CABLE_CONTACT_KE)
        self.model.shape_material_kd.fill_(CABLE_CONTACT_KD)
        self.model.shape_material_mu.fill_(1.0)

        # Keyboard teleop target (TCP pose + finger width), not scripted keyframes.
        self._init_teleop_target()

    def _emit_template(self, builder):
        franka_body_start = builder.body_count
        franka_joint_start = builder.joint_count
        franka_shape_start = builder.shape_count

        # Franka arm, mounted on the working surface.
        self._add_franka(builder, self.surface_z)
        # IsaacLab FRANKA_PANDA_HIGH_PD_CFG gains (arm joints 1-4 / 5-7) plus stiff gripper.
        builder.joint_target_ke[:7] = [400.0] * 7
        builder.joint_target_kd[:7] = [80.0] * 7
        builder.joint_target_ke[7:9] = [GRIP_STIFFNESS, GRIP_STIFFNESS]
        builder.joint_target_kd[7:9] = [100.0, 100.0]
        builder.joint_effort_limit[:4] = [87.0] * 4
        builder.joint_effort_limit[4:7] = [12.0] * 3
        builder.joint_effort_limit[7:9] = [GRIP_FORCE, GRIP_FORCE]
        builder.joint_armature[:7] = [1.0e-3] * 7
        builder.joint_armature[7:9] = [0.0, 0.0]

        self.franka_bodies = list(range(franka_body_start, builder.body_count))
        self.franka_joints = list(range(franka_joint_start, builder.joint_count))
        self.franka_shapes = list(range(franka_shape_start, builder.shape_count))

        # Full per-body gravity compensation on the arm (IsaacLab gravcomp=1.0), so the
        # low-PD actuators do not fight gravity sag during task-space tracking.
        gravcomp = builder.custom_attributes["mujoco:gravcomp"]
        if gravcomp.values is None:
            gravcomp.values = {}
        for body in self.franka_bodies:
            gravcomp.values[body] = 1.0

        # VBD cable.
        payload_body_start = builder.body_count
        payload_joint_start = builder.joint_count
        payload_shape_start = builder.shape_count
        cable_cfg = newton.ModelBuilder.ShapeConfig(
            density=100.0,
            ke=CABLE_CONTACT_KE,
            kd=CABLE_CONTACT_KD,
            mu=1.0,
            margin=0.0,
            gap=0.01,
        )
        points, quats = newton.utils.create_straight_cable_points_and_quaternions(
            start=CABLE_CENTER - wp.vec3(0.5 * CABLE_LENGTH, 0.0, 0.0),
            direction=wp.vec3(1.0, 0.0, 0.0),
            length=CABLE_LENGTH,
            num_segments=self.payload_segments,
            twist_total=0.0,
        )
        stretch_stiffness = 1.0e6
        bend_stiffness = 5.0e-4
        builder.add_rod(
            positions=points,
            quaternions=quats,
            radius=self.payload_radius,
            body_frame_origin="start",
            cfg=cable_cfg,
            stretch_stiffness=stretch_stiffness,
            stretch_damping=1.0e-1,
            bend_stiffness=bend_stiffness,
            bend_damping=2.0e-3 * bend_stiffness,
            label="vbd_cable",
        )
        self.payload_bodies = list(range(payload_body_start, builder.body_count))
        self.payload_joints = list(range(payload_joint_start, builder.joint_count))
        self.payload_shapes = list(range(payload_shape_start, builder.shape_count))
        self.payload_body_count_per_world = len(self.payload_bodies)
        self.payload_mid_body_offset = self.payload_body_count_per_world // 2

        # Gripper bodies exposed to VBD as proxies for cable contact.
        self.gripper_bodies = [
            body
            for body in self.franka_bodies
            if "hand" in builder.body_label[body]
            or "finger" in builder.body_label[body]
        ]
        if not self.gripper_bodies:
            raise RuntimeError(
                "Could not locate Franka gripper bodies for proxy coupling"
            )

    def _expand_world_indices(
        self, bodies_per_world: int, joints_per_world: int, shapes_per_world: int
    ):
        def expand(ids: list[int], stride: int) -> list[int]:
            return [
                world * stride + id_ for world in range(self.world_count) for id_ in ids
            ]

        self.franka_bodies = expand(self.franka_bodies, bodies_per_world)
        self.franka_joints = expand(self.franka_joints, joints_per_world)
        self.franka_shapes = expand(self.franka_shapes, shapes_per_world)
        self.payload_bodies = expand(self.payload_bodies, bodies_per_world)
        self.payload_joints = expand(self.payload_joints, joints_per_world)
        self.payload_shapes = expand(self.payload_shapes, shapes_per_world)
        self.gripper_bodies = expand(self.gripper_bodies, bodies_per_world)

    # ------------------------------------------------------------------
    # Solvers
    # ------------------------------------------------------------------
    def _build_solvers(self, args):
        mujoco_contact_budget = max(64, 16 * self.world_count)
        self.solver = SolverCoupledProxy(
            model=self.model,
            entries=[
                SolverCoupled.Entry(
                    name="mjc",
                    solver=lambda v: SolverMuJoCo(
                        model=v,
                        solver="newton",
                        integrator="implicitfast",
                        cone="elliptic",
                        iterations=int(args.mujoco_iterations),
                        ls_iterations=int(args.mujoco_ls_iterations),
                        use_mujoco_contacts=False,
                        njmax=max(256, 64 * self.world_count),
                        nconmax=mujoco_contact_budget,
                    ),
                    bodies=self.franka_bodies,
                    joints=self.franka_joints,
                ),
                SolverCoupled.Entry(
                    name="vbd",
                    solver=lambda v: SolverVBD(
                        model=v,
                        iterations=int(args.vbd_iterations),
                        rigid_avbd_beta=float(args.vbd_rigid_avbd_beta),
                        rigid_contact_k_start=float(args.vbd_rigid_contact_k_start),
                        rigid_contact_history=False,
                    ),
                    bodies=self.payload_bodies,
                    joints=self.payload_joints,
                ),
            ],
            coupling=SolverCoupledProxy.Config(
                proxies=[
                    SolverCoupledProxy.Proxy(
                        source="mjc",
                        destination="vbd",
                        bodies=self.gripper_bodies,
                        mass_scale=float(args.mass_scale),
                        mode=args.coupling_mode,
                        collision_pipeline=lambda model: (
                            newton.examples.create_collision_pipeline(
                                model, broad_phase="explicit"
                            )
                        ),
                        collide_interval=1,
                    ),
                ],
                iterations=int(args.proxy_iterations),
            ),
        )

    def _ground_shape_pairs(self) -> wp.array:
        dynamic_shapes = set(self.franka_shapes) | set(self.payload_shapes)
        ground_shapes = set(self.ground_shapes)
        pairs = [
            (int(a), int(b))
            for a, b in self.model.shape_contact_pairs.numpy()
            if ({int(a), int(b)} & dynamic_shapes)
            and ({int(a), int(b)} & ground_shapes)
        ]
        if not pairs:
            raise RuntimeError("No robot- or cable-ground contact pairs were generated")
        return wp.array(
            np.asarray(pairs, dtype=np.int32), dtype=wp.vec2i, device=self.model.device
        )

    # ------------------------------------------------------------------
    # IK
    # ------------------------------------------------------------------
    def _build_ik(self):
        # IK runs on a standalone Franka-only model so the solver does not see the
        # cable's articulated bodies. The Franka is added first in the coupled model,
        # so its coords (0 .. n_coords) line up with this model's coords.
        ik_builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        self._add_franka(ik_builder, self.surface_z)
        self.ik_model = ik_builder.finalize(device=self.device)

        self.n_coords = self.ik_model.joint_coord_count
        self.ik_joint_q = wp.clone(
            self.model.joint_q.reshape((self.world_count, -1))[:, : self.n_coords]
        )
        self.control_joint_target_q = self.control.joint_target_q.reshape(
            (self.world_count, -1)
        )
        self.finger_idx0 = self.n_coords - 2
        self.finger_idx1 = self.n_coords - 1
        self.finger_pos_buf = wp.full(
            self.world_count, GRIP_OPEN, dtype=float, device=self.device
        )
        hand_body = _find_label_index(self.ik_model.body_label, "fr3_hand")

        target_pos = wp.vec3(*self.ee_pos.tolist())
        target_rot = wp.vec4(*self.ee_quat_xyzw.tolist())
        self.ik_target_positions = wp.array(
            [target_pos] * self.world_count, dtype=wp.vec3, device=self.device
        )
        self.ik_target_rotations = wp.array(
            [target_rot] * self.world_count, dtype=wp.vec4, device=self.device
        )

        # Tool offset reaches the TCP between the fingers (IsaacLab body_offset 0.107).
        self.pos_obj = ik.IKObjectivePosition(
            link_index=hand_body,
            link_offset=wp.vec3(0.0, 0.0, 0.107),
            target_positions=self.ik_target_positions,
        )
        self.rot_obj = ik.IKObjectiveRotation(
            link_index=hand_body,
            link_offset_rotation=wp.quat_identity(),
            target_rotations=self.ik_target_rotations,
        )
        joint_limit_lower = wp.clone(
            self.model.joint_limit_lower.reshape((self.world_count, -1))[
                :, : self.n_coords
            ]
        )
        joint_limit_upper = wp.clone(
            self.model.joint_limit_upper.reshape((self.world_count, -1))[
                :, : self.n_coords
            ]
        )
        self.joint_limits_obj = ik.IKObjectiveJointLimit(
            joint_limit_lower=joint_limit_lower.flatten(),
            joint_limit_upper=joint_limit_upper.flatten(),
            weight=10.0,
        )
        self.ik_solver = ik.IKSolver(
            model=self.ik_model,
            n_problems=self.world_count,
            objectives=[self.pos_obj, self.rot_obj, self.joint_limits_obj],
            lambda_initial=0.05,
            jacobian_mode=ik.IKJacobianType.ANALYTIC,
        )
        self.ik_iters = 24

    # ------------------------------------------------------------------
    # Keyboard teleop
    # ------------------------------------------------------------------
    def _init_teleop_target(self):
        cx, cy, cz = (
            float(CABLE_CENTER[0]),
            float(CABLE_CENTER[1]),
            float(CABLE_CENTER[2]),
        )
        self._ee_home = np.array([cx, cy, cz + 0.20], dtype=np.float32)
        self.ee_pos = self._ee_home.copy()
        self.ee_yaw = 0.0
        self.ee_quat_xyzw = self._quat_gripper_down_yawed(self.ee_yaw)
        self.grip_width = float(GRIP_OPEN)
        self._workspace_lo = np.array(
            [0.18, -0.40, float(self.surface_z) + 0.01], dtype=np.float32
        )
        self._workspace_hi = np.array(
            [0.75, 0.40, float(self.surface_z) + 0.55], dtype=np.float32
        )

    @staticmethod
    def _quat_gripper_down_yawed(yaw_rad: float) -> np.ndarray:
        """Top-down gripper (180° about X) composed with world-Z yaw. Returns xyzw."""
        half = 0.5 * float(yaw_rad)
        yaw = np.array(
            [0.0, 0.0, math.sin(half), math.cos(half)], dtype=np.float32
        )  # xyzw
        down = np.asarray(GRIPPER_DOWN, dtype=np.float32)
        # Hamilton product yaw ⊗ down (xyzw).
        x1, y1, z1, w1 = yaw
        x2, y2, z2, w2 = down
        return np.array(
            [
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            ],
            dtype=np.float32,
        )

    def _key_down(self, name: str | int) -> bool:
        viewer = self.viewer
        if viewer is None or not hasattr(viewer, "is_key_down"):
            return False
        gui = getattr(viewer, "gui", None)
        if gui is not None and hasattr(gui, "should_ignore_keyboard_input"):
            try:
                if gui.should_ignore_keyboard_input():
                    return False
            except Exception:
                pass
        try:
            return bool(viewer.is_key_down(name))
        except Exception:
            return False

    def _apply_keyboard_teleop(self):
        dt = float(self.frame_dt)
        step = _EE_SPEED_M_S * dt
        if self._key_down("i"):
            self.ee_pos[1] += step
        if self._key_down("k"):
            self.ee_pos[1] -= step
        if self._key_down("j"):
            self.ee_pos[0] -= step
        if self._key_down("l"):
            self.ee_pos[0] += step
        if self._key_down("u"):
            self.ee_pos[2] += step
        if self._key_down("o"):
            self.ee_pos[2] -= step
        try:
            import pyglet

            bracket_l = pyglet.window.key.BRACKETLEFT
            bracket_r = pyglet.window.key.BRACKETRIGHT
        except Exception:
            bracket_l = bracket_r = None
        if bracket_l is not None and self._key_down(bracket_l):
            self.ee_yaw += _EE_YAW_RAD_S * dt
        if bracket_r is not None and self._key_down(bracket_r):
            self.ee_yaw -= _EE_YAW_RAD_S * dt
        if self._key_down("c"):
            self.grip_width = float(GRIP_CLOSE)
        if self._key_down("v"):
            self.grip_width = float(GRIP_OPEN)
        if self._key_down("r"):
            self.ee_pos = self._ee_home.copy()
            self.ee_yaw = 0.0
            self.grip_width = float(GRIP_OPEN)

        self.ee_pos = np.clip(self.ee_pos, self._workspace_lo, self._workspace_hi)
        self.ee_quat_xyzw = self._quat_gripper_down_yawed(self.ee_yaw)

    def update_ik_targets(self):
        """Read keyboard EE target and push into IK arrays (CPU, before graph launch)."""
        self._apply_keyboard_teleop()
        wp.launch(
            set_task_targets,
            dim=self.world_count,
            inputs=[
                self.ik_target_positions,
                self.ik_target_rotations,
                self.finger_pos_buf,
                wp.vec3(*self.ee_pos.tolist()),
                wp.vec4(*self.ee_quat_xyzw.tolist()),
                float(self.grip_width),
            ],
            device=self.device,
        )

    # ------------------------------------------------------------------
    # Simulation
    # ------------------------------------------------------------------
    def capture(self):
        self.graph = None
        if self.use_graph:
            with wp.ScopedDevice(self.device), wp.ScopedCapture() as capture:
                self.simulate()
            if capture.graph is None:
                raise RuntimeError(f"Graph capture failed on device {self.device}")
            self.graph = capture.graph

    def simulate(self):
        # GPU IK solve, then write solved arm joints + gripper width to PD targets.
        self.ik_solver.step(self.ik_joint_q, self.ik_joint_q, iterations=self.ik_iters)
        wp.launch(
            set_gripper_q,
            dim=self.world_count,
            inputs=[
                self.ik_joint_q,
                self.finger_pos_buf,
                self.finger_idx0,
                self.finger_idx1,
            ],
            device=self.device,
        )
        wp.copy(
            dest=self.control_joint_target_q[:, : self.n_coords], src=self.ik_joint_q
        )

        for _ in range(self.sim_substeps):
            self.state_0.clear_forces()
            newton.examples.apply_coupled_viewer_forces(self, self.state_0)
            self.collision_pipeline.collide(self.state_0, self.contacts)
            self.solver.step(
                self.state_0, self.state_1, self.control, self.contacts, self.sim_dt
            )
            newton.eval_ik(
                self.model, self.state_1, self.state_1.joint_q, self.state_1.joint_qd
            )
            self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self):
        self.update_ik_targets()
        if self.graph is not None:
            with wp.ScopedDevice(self.device):
                wp.capture_launch(self.graph)
        else:
            self.simulate()
        self.sim_time += self.frame_dt

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        newton.examples.log_coupled_view(self, self.contacts)
        self.viewer.end_frame()

    def test_final(self):
        if self.use_graph:
            assert self.graph is not None, (
                "Graph capture was requested but no graph was captured"
            )

        body_q = self.state_0.body_q.numpy()
        body_qd = self.state_0.body_qd.numpy()
        assert np.all(np.isfinite(body_q)), "Body positions contain NaN or inf values"
        assert np.all(np.isfinite(body_qd)), "Body velocities contain NaN or inf values"

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        newton.examples.add_coupled_view_args(parser)
        newton.examples.add_world_count_arg(parser)
        parser.add_argument(
            "--substeps",
            type=int,
            default=10,
            help="Coupled substeps per rendered frame.",
        )
        parser.add_argument(
            "--proxy-iterations",
            type=int,
            default=1,
            help="Proxy relaxation passes per substep.",
        )
        parser.add_argument(
            "--mass-scale",
            type=float,
            default=1.0,
            help="Scale factor for MuJoCo effective mass/inertia used by VBD proxy bodies.",
        )
        parser.add_argument(
            "--coupling-mode",
            type=str,
            choices=["lagged", "staggered"],
            default="lagged",
            help="Proxy transfer mode.",
        )
        parser.add_argument(
            "--payload-segments", type=int, default=19, help="Number of cable segments."
        )
        parser.add_argument(
            "--payload-radius", type=float, default=0.005, help="Cable radius [m]."
        )
        parser.add_argument(
            "--vbd-iterations",
            type=int,
            default=20,
            help="VBD iterations per coupled substep.",
        )
        parser.add_argument(
            "--vbd-rigid-avbd-beta",
            type=float,
            default=1.0e2,
            help="VBD AVBD penalty ramp rate per iteration (0 disables ramping).",
        )
        parser.add_argument(
            "--vbd-rigid-contact-k-start",
            type=float,
            default=1.0e3,
            help="VBD body-particle contact penalty seed when AVBD ramping is enabled.",
        )
        parser.add_argument(
            "--mujoco-iterations",
            type=int,
            default=100,
            help="MuJoCo solver iterations.",
        )
        parser.add_argument(
            "--mujoco-ls-iterations",
            type=int,
            default=20,
            help="MuJoCo line-search iterations.",
        )
        parser.add_argument(
            "--no-graph-capture",
            action="store_false",
            dest="graph_capture",
            default=True,
            help="Disable graph capture.",
        )
        return parser


if __name__ == "__main__":
    parser = Example.create_parser()
    # Interactive teleop: default CPU, long run (close the viewer window to exit).
    parser.set_defaults(num_frames=100000, device="cpu")
    viewer, args = newton.examples.init(parser)
    example = Example(viewer, args)
    newton.examples.run(example, args)
