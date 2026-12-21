"""Explicit Newton official-OSC transfer for the LIBERO policy examples.

The official controller supplies all operational-space dynamics. Its axis-angle
error and partial-inertia nullspace differ from robosuite, and this transfer
does not add Coriolis compensation. Genesis and the explicit IK path are separate.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from examples.policies.libero_gripper import (
    GRASP_CENTER_IN_HAND,
    LiberoPolicyEvalEnv,
)
from examples.synthesis.eval.eval_common import (
    DEFAULT_NUM_STEPS_WAIT,
    DEFAULT_REPLAY_HZ,
)
from unisis.synthesis.env.base_env import _normalize_quat_wxyz, _to_numpy_action

CONTROL_MODE = "newton_official_osc_pose_delta"


class NewtonOSCPolicyEvalEnv(LiberoPolicyEvalEnv):
    """Execute physical hand-pose deltas with Newton's official TCP controller.

    Callers keep using ``policy_to_hand_delta`` and ``sync_reference=True``.
    Reset uses the existing IK warmup before restoring OSC arm-force control;
    the independent native-rate finger position servos run in both phases.
    """

    CONTROL_MODE = CONTROL_MODE
    TOOL_SITE = "libero_official_osc_tcp"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._osc = None
        self._osc_enabled = False
        self._osc_site_added = False

    def build_for_policy_eval(self, *, replay_hz: float = DEFAULT_REPLAY_HZ) -> None:
        if self.config.backend != "newton":
            raise ValueError("Newton official OSC requires the Newton backend")
        if not self._scene_created:
            raise RuntimeError("Create the scene before building Newton official OSC")
        if not np.isclose(replay_hz, 20.0, rtol=0, atol=1e-12):
            raise ValueError("LIBERO official OSC requires 20 Hz policy actions")
        if self._scene_built:
            if self._osc is None:
                raise RuntimeError("Build the TCP site before finalizing the OSC scene")
            return
        if not self._osc_site_added:
            import warp as wp

            scene = self.sim.get_scene()
            adapter = self.require_robot_adapter()
            backend = adapter.robot_entity._backend_entity
            hand = adapter.get_ee_link_name()
            matches = [
                i for i in range(backend.body_start, backend.body_end)
                if scene.builder.body_label[i].split("/")[-1] == hand
            ]
            if len(matches) != 1:
                raise ValueError("Newton official OSC requires one uncollapsed authored hand body")
            scene.builder.add_site(
                matches[0],
                xform=wp.transform(GRASP_CENTER_IN_HAND, wp.quat_identity()),
                label=self.TOOL_SITE,
            )
            self._osc_site_added = True
        super().build_for_policy_eval(replay_hz=replay_hz)
        self._configure_osc()
        self._start_osc_episode()

    def _configure_osc(self) -> None:
        # Keep Newton optional: importing the policy examples on Genesis must
        # not import Newton, initialize Warp, or allocate controller buffers.
        import newton
        from newton.controllers import ControllerOperationalSpace

        self._osc_scene = self.sim.get_scene()
        scene = self._osc_scene
        model = scene.model
        if not isinstance(scene.solver, newton.solvers.SolverSteel) or scene.solver.drive_mode != "rows":
            raise ValueError("Newton official OSC requires Steel drive_mode='rows'")
        if not model.device.is_cpu:
            raise ValueError("This LIBERO official-OSC transfer is validated for Steel CPU")
        if not np.isclose(self.get_sim_dt_seconds(), 0.002, rtol=0, atol=1e-12) or self.action_substeps != 25:
            raise ValueError("LIBERO official OSC requires 25 physics steps of 0.002 s per action")
        self._osc_adapter = self.require_robot_adapter()
        self._osc_robot = self._osc_adapter.robot_entity
        self._osc_arm = list(self._osc_adapter.get_motion_joint_indices())
        if len(self._osc_arm) != 7 or set(self._osc_arm).intersection(self._osc_adapter.fingers_dof):
            raise ValueError("Newton official OSC must control seven arm DOFs independently of the fingers")
        backend = self._osc_robot._backend_entity
        compensation = scene._body_gravity_compensation
        if compensation is None or not np.all(compensation[backend.body_start:backend.body_end] == 1):
            raise ValueError("Newton official OSC requires robot body gravity_compensation=1")
        arm_names = set(self._osc_adapter.joint_names[:7])
        arm_joints = [
            i for i in range(backend.joint_index_start, backend.joint_index_end)
            if model.joint_label[i].split("/")[-1] in arm_names
        ]
        self._osc = ControllerOperationalSpace(
            model,
            joints=arm_joints,
            tool_sites=self.TOOL_SITE,
            motion_stiffness=150.0,
            motion_damping=2 * np.sqrt(150.0),
            use_inertia_decoupling=True,
            use_partial_inertia_decoupling=True,
            use_gravity_compensation=False,
            use_null_space_control=True,
            null_space_stiffness=10.0,
            null_space_damping=2 * np.sqrt(10.0),
        )
        self._osc_global_dofs = np.asarray([backend._global_dof_indices[i] for i in self._osc_arm])
        if not np.array_equal(self._osc.qd_start.numpy(), self._osc_global_dofs):
            raise ValueError("Official OSC joint selection differs from the adapter's arm order")
        self._osc_input, self._osc_output = self._osc.input(), self._osc.output()
        self._osc_limits = model.joint_effort_limit.numpy()[self._osc_global_dofs]
        if not np.array_equal(self._osc_limits, [87, 87, 87, 87, 12, 12, 12]):
            raise ValueError("LIBERO Panda OSC requires arm force limits of 87/12 N m")

    def _start_osc_episode(self) -> None:
        if self._osc is None:
            raise RuntimeError("Build Newton official OSC before resetting the episode")
        self._osc_null_reference = self._osc_adapter.get_current_qpos()[self._osc_arm].copy()
        self._osc_input.joint_q_des_null.assign(self._osc_null_reference)
        self._osc_input.joint_qd_des_null.zero_()
        self._osc_input.desired_twist_operational.zero_()
        self._osc_substeps = 0
        self._osc_clipped_substeps = 0
        self._osc_max_raw_torque = 0.0
        self._osc_max_applied_torque = 0.0
        self._osc_robot.control_joint_forces(np.zeros(7), self._osc_arm)
        self.sync_action_state()
        self._osc_enabled = True

    def reset_episode(
        self,
        *,
        settle_steps: int,
        num_steps_wait: int = DEFAULT_NUM_STEPS_WAIT,
    ) -> None:
        # Parent warmup dynamically calls self.step_action. Keep that entire
        # reset/settle/warmup on the saved position-control baseline.
        self._osc_enabled = False
        super().reset_episode(settle_steps=settle_steps, num_steps_wait=num_steps_wait)
        self._start_osc_episode()

    def step_action(self, action: Any, *, sync_reference: bool = False) -> dict[str, Any]:
        if not self._osc_enabled:
            return super().step_action(action, sync_reference=sync_reference)
        values = _to_numpy_action(action)
        if values.shape != (7,) or not np.isfinite(values).all():
            raise ValueError("Official OSC requires seven finite physical hand-delta action values")
        if sync_reference or self._action_reference_ee_pos is None or self._action_reference_ee_quat is None:
            self.sync_action_state()
        delta = values.copy()
        if self.libero_y_flip:
            delta[1] *= -1
            delta[4] *= -1
        current_quat = _normalize_quat_wxyz(self._action_reference_ee_quat)
        rotation = Rotation.from_quat(current_quat[[1, 2, 3, 0]])
        target_hand = self._action_reference_ee_pos + delta[:3]
        target_rotation = Rotation.from_rotvec(delta[3:6]) * rotation
        target_xyzw = target_rotation.as_quat()
        target_quat = target_xyzw[[3, 0, 1, 2]]
        # policy_to_hand_delta already accounts for the moving TCP offset.
        # Convert that hand target back to the controlled physical TCP once.
        target_tcp = target_hand + target_rotation.apply(GRASP_CENTER_IN_HAND)
        self._osc_input.desired_tool_pose_operational.assign(
            np.r_[target_tcp, target_xyzw].astype(np.float32)[None, :]
        )
        gripper = self._require_libero_gripper()
        gripper.set_command(float(delta[6]))
        self._action_reference_ee_pos = target_hand.copy()
        self._action_reference_ee_quat = target_quat.copy()
        for _ in range(self.action_substeps):
            # Steel swaps state buffers; bind current state on every 2 ms tick.
            self._osc_input.joint_q = self._osc_scene.state_0.joint_q
            self._osc_input.joint_qd = self._osc_scene.state_0.joint_qd
            self._osc.step(inputs=self._osc_input, outputs=self._osc_output, dt=0.002)
            torque = self._osc_output.joint_f.numpy()
            if not np.isfinite(torque).all():
                raise RuntimeError("Official OSC produced nonfinite arm torques")
            self._osc_max_raw_torque = max(self._osc_max_raw_torque, float(np.max(np.abs(torque))))
            self._osc_clipped_substeps += int(np.any(np.abs(torque) > self._osc_limits))
            self._osc_robot.control_joint_forces(torque, self._osc_arm)
            applied = self._osc_scene.control.joint_f.numpy()[self._osc_global_dofs]
            if np.any(np.abs(applied) > self._osc_limits + 1e-5):
                raise RuntimeError("OSC arm command exceeded its configured force limits")
            self._osc_max_applied_torque = max(self._osc_max_applied_torque, float(np.max(np.abs(applied))))
            self._before_action_substep(self._osc_adapter)
            self.step()
            self._osc_substeps += 1
            self._osc_scene.solver.check_constraint_capacity()
            if not np.isfinite(self._osc_scene.state_0.joint_q.numpy()).all():
                raise RuntimeError("Newton official OSC produced nonfinite joint state")
        actual_hand, actual_quat = self._osc_adapter.get_ee_pose()
        actual_hand = np.asarray(actual_hand, dtype=np.float64).reshape(3)
        actual_quat = _normalize_quat_wxyz(actual_quat)
        actual_rotation = Rotation.from_quat(actual_quat[[1, 2, 3, 0]])
        actual_tcp = actual_hand + actual_rotation.apply(GRASP_CENTER_IN_HAND)
        self._action_reference_gripper_opening = float(gripper.finger_targets.sum())
        return {
            "target_ee_pos": target_hand.copy(),
            "target_ee_quat": target_quat.copy(),
            "actual_ee_pos": actual_hand,
            "actual_ee_quat": actual_quat,
            "target_gripper_opening": self._action_reference_gripper_opening,
            "actual_gripper_opening": float(self._osc_adapter.get_gripper_opening()),
            "target_tcp_pos": target_tcp,
            "actual_tcp_pos": actual_tcp,
            "tracking_error_m": float(np.linalg.norm(actual_tcp - target_tcp)),
            "rotation_tracking_error_rad": float((target_rotation * actual_rotation.inv()).magnitude()),
        }

    def controller_metadata(self) -> dict[str, Any]:
        if self._osc is None:
            raise RuntimeError("Build Newton official OSC before reading controller metadata")
        return {
            "public_class": "newton.controllers.ControllerOperationalSpace",
            "actual_class": type(self._osc).__module__ + "." + type(self._osc).__name__,
            "control_mode": self.CONTROL_MODE,
            "enabled": self._osc_enabled,
            "task_gain": 150.0,
            "task_damping": float(2 * np.sqrt(150.0)),
            "inertia_decoupling": True,
            "partial_inertia_decoupling": True,
            "orientation_error": "shortest_axis_angle",
            "nullspace_enabled": True,
            "nullspace_projector": "kinematic_moore_penrose",
            "nullspace_gain": 10.0,
            "nullspace_damping": float(2 * np.sqrt(10.0)),
            "nullspace_reference": "measured arm q after existing IK reset/settle",
            "nullspace_reference_q": self._osc_null_reference.tolist(),
            "body_gravity_compensation": 1.0,
            "controller_gravity_compensation": False,
            "coriolis_compensation_added": False,
            "controlled_global_dofs": self._osc.qd_start.numpy().tolist(),
            "tool_body": self._osc.tool_body.numpy().tolist(),
            "tool_transform_body_xyzw": self._osc.tool_transform_body.numpy().tolist(),
            "tool_orientation": "same as observation hand frame",
            "target_update_hz": 20,
            "controller_update_hz": 500,
            "target_integration": "measured hand pose when sync_reference=True; previous target otherwise",
            "rotation_action": "world-frame left multiplication",
            "arm_force_limits_Nm": self._osc_limits.tolist(),
            "force_limit_path": "NewtonEntity.control_joint_forces",
            "executed_osc_substeps": self._osc_substeps,
            "clipped_substeps": self._osc_clipped_substeps,
            "max_raw_torque_Nm": self._osc_max_raw_torque,
            "max_applied_torque_Nm": self._osc_max_applied_torque,
        }

    def close(self) -> None:
        self._osc_enabled = False
        try:
            super().close()
        finally:
            self._osc = None
            self._osc_site_added = False
