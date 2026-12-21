"""Newton ViewerGL + H1 URDF (floating base). Optional --policy loads the H1 policy.

Coordinates (plain terms):
- ``body_q``: world pose of each rigid *link* (where each mesh/box is). One row per body.
- ``joint_q``: scalar angles (and floating-base position+quaternion) that define the robot pose;
  the name ``q`` is standard in robotics for "configuration", not "quality".
- ``eval_ik``: after XPBD moves ``body_q``, recompute ``joint_q`` from body poses (inverse of FK).
"""

from __future__ import annotations

import argparse
import os
import sys

import newton
import newton.viewer as nv
import numpy as np
import warp as wp

_PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from unisis.utils import resolve_asset_path_preset


def _norm_joint_name(name: str) -> str:
    return str(name).strip().lower().rsplit("/", 1)[-1].rsplit("::", 1)[-1]


def _build_scene(cpu: bool):
    """URDF + XPBD setup aligned with ``newton.examples.basic.example_basic_urdf`` (XPBD branch).

    Configures joint-drive and contact defaults separately from the policy's leg PD.
    """
    from examples.robot.runners.h1_policy_runner import (
        DEFAULT_H1_LEG_10,
        H1_POLICY_JOINT_ORDER,
    )

    urdf = resolve_asset_path_preset("h1", project_root=os.path.abspath("."))
    builder = newton.ModelBuilder()
    builder.default_body_armature = 0.01
    builder.default_joint_cfg.armature = 0.01
    builder.default_joint_cfg.target_ke = 2000.0
    builder.default_joint_cfg.target_kd = 1.0
    builder.default_shape_cfg.mu = 1.0

    builder.add_urdf(
        urdf,
        xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
        floating=True,
        enable_self_collisions=False,
        ignore_inertial_definitions=True,
    )

    labels = [str(x) for x in builder.joint_label]
    label_to_q = {
        _norm_joint_name(lab): int(builder.joint_q_start[i])
        for i, lab in enumerate(labels)
    }
    label_to_qd = {
        _norm_joint_name(lab): int(builder.joint_qd_start[i])
        for i, lab in enumerate(labels)
    }
    for name, q_val in zip(H1_POLICY_JOINT_ORDER, DEFAULT_H1_LEG_10):
        key = _norm_joint_name(name)
        if key not in label_to_q or key not in label_to_qd:
            continue
        qi = label_to_q[key]
        qdi = label_to_qd[key]
        builder.joint_q[qi] = float(q_val)
        builder.joint_target_q[qdi] = float(q_val)

    scene = newton.ModelBuilder()
    scene.add_builder(builder)
    scene.add_ground_plane(cfg=builder.default_shape_cfg)

    model = scene.finalize(device="cpu" if cpu else None)
    # Extra iterations reduce visible constraint error when contacts + large impulses fight joint drives.
    solver = newton.solvers.SolverXPBD(model, iterations=16)
    state_0 = model.state()
    state_1 = model.state()
    control = model.control()
    collision_pipeline = newton.CollisionPipeline(model)
    contacts = collision_pipeline.contacts()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    return model, solver, state_0, state_1, control, collision_pipeline, contacts


def _find_base_body_index(body_labels: list[str]) -> int:
    for i, label in enumerate(body_labels):
        if "pelvis" in _norm_joint_name(label):
            return i
    return 0


def _leg_indices_for_policy(model):
    from examples.robot.runners.h1_policy_runner import H1_POLICY_JOINT_ORDER

    labels = [str(x) for x in model.joint_label]
    q_starts = model.joint_q_start.numpy()
    qd_starts = model.joint_qd_start.numpy()
    label_to_q = {
        _norm_joint_name(lab): int(q_starts[i]) for i, lab in enumerate(labels)
    }
    label_to_qd = {
        _norm_joint_name(lab): int(qd_starts[i]) for i, lab in enumerate(labels)
    }
    q_indices = []
    qd_indices = []
    for name in H1_POLICY_JOINT_ORDER:
        key = _norm_joint_name(name)
        if key not in label_to_q or key not in label_to_qd:
            continue
        q_indices.append(label_to_q[key])
        qd_indices.append(label_to_qd[key])

    return (
        np.asarray(q_indices, dtype=np.int32),
        np.asarray(qd_indices, dtype=np.int32),
    )


def _policy_path() -> str:
    from unisis.utils import get_example_root

    root = get_example_root(__file__, path_depth=3)
    return os.path.abspath(os.path.join(root, "assets", "h1_policies", "motion.pt"))


# Policy-only leg PD gains (used only when --policy).
H1_POLICY_LEG_KP = [150, 150, 150, 200, 40, 150, 150, 150, 200, 40]
H1_POLICY_LEG_KD = [2, 2, 2, 4, 2, 2, 2, 2, 4, 2]


class NativeH1PolicyController:
    """Only constructed when --policy; sets PD on leg DOFs for position targets."""

    def __init__(
        self, model, policy_path: str, q_indices, qd_indices, base_body_idx: int
    ):
        import numpy as np
        from newton import JointTargetMode

        from examples.robot.runners.h1_policy_runner import (
            DEFAULT_H1_LEG_10,
            H1PolicyRunner,
        )

        self.runner = H1PolicyRunner(policy_path, default_height=1.0)
        self.q_indices = np.asarray(q_indices, dtype=np.int32)
        self.qd_indices = np.asarray(qd_indices, dtype=np.int32)
        self.base_body_idx = int(base_body_idx)

        kps = H1_POLICY_LEG_KP
        kds = H1_POLICY_LEG_KD
        targets = model.joint_target_q.numpy().copy()
        for i in range(min(10, len(self.qd_indices))):
            qdi = int(self.qd_indices[i])
            targets[qdi] = float(DEFAULT_H1_LEG_10[i])
            model.joint_target_ke[qdi] = float(kps[i])
            model.joint_target_kd[qdi] = float(kds[i])
            model.joint_target_mode[qdi] = int(JointTargetMode.POSITION)
        model.joint_target_q.assign(targets)

    def set_debug(self, frames: int) -> None:
        self.runner.set_debug(frames, label="newton-native")

    def step(
        self, model, state, control, cmd_vx: float, cmd_vy: float, cmd_yaw: float
    ) -> None:
        import numpy as np
        import torch

        from examples.robot.runners.h1_policy_runner import (
            ACTION_SCALE,
            CONTROL_DT,
            DEFAULT_H1_LEG_10,
            PHASE_PERIOD,
        )

        def _quat_xyzw_to_rotmat(q: np.ndarray) -> np.ndarray:
            x, y, z, w = [float(v) for v in q[:4]]
            xx, yy, zz = x * x, y * y, z * z
            xy, xz, yz = x * y, x * z, y * z
            wx, wy, wz = w * x, w * y, w * z
            return np.array(
                [
                    [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
                    [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
                    [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
                ],
                dtype=np.float32,
            )

        q = state.joint_q.numpy()
        qd = state.joint_qd.numpy()
        dof_pos_10 = np.asarray(q[self.q_indices[:10]], dtype=np.float32)
        dof_vel_10 = np.asarray(qd[self.qd_indices[:10]], dtype=np.float32)

        body_q = state.body_q.numpy()[self.base_body_idx]
        body_qd = state.body_qd.numpy()[self.base_body_idx]
        gravity = (
            _quat_xyzw_to_rotmat(np.asarray(body_q[3:7], dtype=np.float32)).T
            @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
        ).astype(np.float32)
        ang_vel = np.asarray(body_qd[3:6], dtype=np.float32)

        commands = np.array([cmd_vx, cmd_vy, cmd_yaw], dtype=np.float32)
        phase = (self.runner._step_count * CONTROL_DT) % PHASE_PERIOD / PHASE_PERIOD
        obs = self.runner._build_obs_41(
            ang_vel,
            gravity,
            commands,
            dof_pos_10,
            dof_vel_10,
            self.runner._last_actions,
            phase,
        )
        self.runner._step_count += 1

        obs_t = torch.from_numpy(obs).float().unsqueeze(0)
        with torch.no_grad():
            out = self.runner._policy(obs_t)
        action = out[0] if isinstance(out, (tuple, list)) else out
        action = action.cpu().numpy().flatten()[:10].astype(np.float32)
        self.runner._last_actions[:] = action

        target_10 = DEFAULT_H1_LEG_10 + action * ACTION_SCALE
        targets = control.joint_target_q.numpy().copy()
        targets[self.qd_indices[:10]] = target_10[: len(self.qd_indices[:10])]
        control.joint_target_q.assign(targets)
        model.joint_target_q.assign(targets)

        if self.runner._debug_frames_remaining > 0:
            print(
                f"[H1PolicyDebug][newton-native] step={self.runner._step_count - 1} "
                f"cmd={self.runner._fmt(commands[:3], precision=3)} phase={phase:.4f}"
            )
            print(
                f"[H1PolicyDebug][newton-native] gravity={self.runner._fmt(gravity)} "
                f"ang_vel={self.runner._fmt(ang_vel)}"
            )
            print(
                f"[H1PolicyDebug][newton-native] dof_pos={self.runner._fmt(dof_pos_10)}"
            )
            print(
                f"[H1PolicyDebug][newton-native] dof_vel={self.runner._fmt(dof_vel_10)}"
            )
            print(f"[H1PolicyDebug][newton-native] action={self.runner._fmt(action)}")
            print(
                f"[H1PolicyDebug][newton-native] target={self.runner._fmt(target_10)} "
                f"midx={self.qd_indices[:10].tolist()}"
            )
            self.runner._debug_frames_remaining -= 1


def main():
    parser = argparse.ArgumentParser(description="Native Newton H1 GL demo")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--num-frames", type=int, default=500)
    parser.add_argument(
        "--policy",
        action="store_true",
        default=False,
        help="Load H1 policy and leg PD for position tracking.",
    )
    parser.add_argument("--cmd-vx", type=float, default=0.35)
    parser.add_argument("--cmd-vy", type=float, default=0.0)
    parser.add_argument("--cmd-yaw", type=float, default=0.0)
    parser.add_argument("--debug-policy-frames", type=int, default=0)
    parser.add_argument(
        "--dt", type=float, default=0.02, help="Simulation timestep (seconds)."
    )
    parser.add_argument(
        "--push-step",
        type=int,
        default=10,
        help="1-based timestep index to apply a one-shot pelvis force (0 = disabled).",
    )
    parser.add_argument(
        "--push-dvx",
        type=float,
        default=1.2,
        help="One-shot pelvis linear velocity delta in world +X (m/s). Visible default; joint drives eat small forces.",
    )
    parser.add_argument("--push-dvy", type=float, default=0.0)
    parser.add_argument("--push-dvz", type=float, default=0.0)
    parser.add_argument(
        "--push-fx",
        type=float,
        default=0.0,
        help="Optional pelvis force (N) this step; 0 = force off. Small values vs stiff joint drives look like nothing.",
    )
    parser.add_argument("--push-fy", type=float, default=0.0)
    parser.add_argument("--push-fz", type=float, default=0.0)
    args = parser.parse_args()

    model, solver, state_0, state_1, control, collision_pipeline, contacts = _build_scene(args.cpu)
    viewer = nv.ViewerGL(headless=False)
    viewer.set_model(model)

    policy = None
    if args.policy:
        q_indices, qd_indices = _leg_indices_for_policy(model)
        base_body_idx = _find_base_body_index(list(model.body_label))
        try:
            policy = NativeH1PolicyController(
                model, _policy_path(), q_indices, qd_indices, base_body_idx
            )
            if args.debug_policy_frames > 0:
                policy.set_debug(args.debug_policy_frames)
            print("[INFO] H1 policy loaded in native Newton demo.")
        except Exception as e:
            print(f"[WARNING] Policy load failed: {e}; running without policy.")
            policy = None

    pelvis_body_idx = _find_base_body_index(list(model.body_label))
    push_applied = False

    sim_time = 0.0
    try:
        for step_i in range(max(1, int(args.num_frames))):
            if policy is not None:
                policy.step(
                    model,
                    state_0,
                    control,
                    cmd_vx=args.cmd_vx,
                    cmd_vy=args.cmd_vy,
                    cmd_yaw=args.cmd_yaw,
                )
            state_0.clear_forces()
            if not push_applied and args.push_step > 0 and step_i == args.push_step - 1:
                bqd = state_0.body_qd.numpy().copy()
                # spatial_vector: first 3 = linear vel, last 3 = angular vel (world).
                bqd[pelvis_body_idx, 0] += float(args.push_dvx)
                bqd[pelvis_body_idx, 1] += float(args.push_dvy)
                bqd[pelvis_body_idx, 2] += float(args.push_dvz)
                state_0.body_qd.assign(bqd)
                use_f = (
                    float(args.push_fx) != 0.0
                    or float(args.push_fy) != 0.0
                    or float(args.push_fz) != 0.0
                )
                if use_f:
                    bf = state_0.body_f.numpy().copy()
                    bf[pelvis_body_idx, 0] += float(args.push_fx)
                    bf[pelvis_body_idx, 1] += float(args.push_fy)
                    bf[pelvis_body_idx, 2] += float(args.push_fz)
                    state_0.body_f.assign(bf)
                push_applied = True
                imp = (
                    float(args.dt)
                    * (
                        float(args.push_fx) ** 2
                        + float(args.push_fy) ** 2
                        + float(args.push_fz) ** 2
                    )
                    ** 0.5
                )
                print(
                    "[INFO] One-shot push: body "
                    f"{pelvis_body_idx} ({model.body_label[pelvis_body_idx]}), "
                    f"dV_linear=({args.push_dvx:.3f}, {args.push_dvy:.3f}, {args.push_dvz:.3f}) m/s"
                    + (
                        f", F_world=({args.push_fx:.1f}, {args.push_fy:.1f}, {args.push_fz:.1f}) N, "
                        f"|F|dt≈{imp:.1f} N·s"
                        if use_f
                        else ""
                    )
                )
            collision_pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, args.dt)
            state_0, state_1 = state_1, state_0
            # XPBD updates maximal coordinates; sync generalized coordinates (see test_body_force for XPBD).
            newton.eval_ik(model, state_0, state_0.joint_q, state_0.joint_qd)
            sim_time += args.dt
            viewer.begin_frame(sim_time)
            viewer.log_state(state_0)
            viewer.log_contacts(contacts, state_0)
            viewer.end_frame()
    finally:
        viewer.close()


if __name__ == "__main__":
    main()
