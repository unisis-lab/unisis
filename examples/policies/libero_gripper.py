"""LIBERO Panda gripper actuation for the simulation-transfer examples.

The native PandaGripper integrates a signed command by 0.01 at every 2 ms
physics step, then maps [-1, 1] to each position actuator's 4 cm range.
The constants below follow robosuite 1.4's panda_gripper.py / panda_gripper.xml.
Genesis uses positive opening coordinates for both fingers, so the second
native actuator target is sign-flipped here. Arm control remains the IK adapter.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from examples.synthesis.eval.eval_common import (
    DEFAULT_NUM_STEPS_WAIT,
    DEFAULT_REPLAY_HZ,
    PolicyEvalEnv,
)

# Physical Panda grasp center, expressed in the observation hand frame.
GRASP_CENTER_IN_HAND = np.array([0.0, 0.0, 0.103])


class LiberoGripperController:
    """Reproduce the native command ramp and position-servo configuration."""

    PHYSICS_DT = 0.002
    SPEED = 0.01
    FINGER_RANGE = 0.04

    def __init__(self, adapter: Any, *, physics_dt: float, backend: str = "genesis") -> None:
        if not np.isclose(physics_dt, self.PHYSICS_DT, atol=1e-12, rtol=0):
            raise ValueError("LIBERO gripper transfer requires a 0.002 s physics timestep")
        if backend not in {"genesis", "newton"}:
            raise ValueError(f"Unsupported LIBERO gripper backend: {backend}")
        self.backend_name = backend
        self.backend = adapter.robot_entity if backend == "newton" else adapter.get_backend_robot()
        self.fingers = list(adapter.fingers_dof)
        if len(self.fingers) != 2:
            raise ValueError("LIBERO Panda gripper requires two finger DOFs")
        self.joint_frictionloss = 0.0 if backend == "newton" else 1.0
        if backend == "newton":
            # Steel CPU has no joint dry-friction solver. Keep this transfer
            # difference explicit; do not substitute velocity damping for it.
            self.backend.set_joint_gains([1000.0] * 2, [0.0] * 2, self.fingers)
            self.backend.set_joint_force_range([-20.0] * 2, [20.0] * 2, self.fingers)
            self.backend.set_joint_passive_properties(
                damping=100.0, armature=1.0, frictionloss=0.0,
                joint_indices=self.fingers,
            )
        else:
            self._configure_genesis()
        self.reset()

    def _configure_genesis(self) -> None:
        self.backend.set_dofs_kp([1000.0, 1000.0], dofs_idx_local=self.fingers)
        # Native actuator has no velocity feedback; damping is a passive joint property.
        self.backend.set_dofs_kv([0.0, 0.0], dofs_idx_local=self.fingers)
        self.backend.set_dofs_force_range(
            [-20.0, -20.0], [20.0, 20.0], dofs_idx_local=self.fingers
        )
        self.backend.set_dofs_damping([100.0, 100.0], dofs_idx_local=self.fingers)
        self.backend.set_dofs_armature([1.0, 1.0], dofs_idx_local=self.fingers)
        self.backend.set_dofs_frictionloss([1.0, 1.0], dofs_idx_local=self.fingers)

    def reset(self) -> None:
        # Robosuite resets current_action to zero independently of measured qpos.
        # The existing open-gripper warmup advances this to fully open before inference.
        self.current_action = np.zeros(2, dtype=np.float64)
        self.command = 0.0

    def set_command(self, command: float) -> None:
        if not np.isfinite(command):
            raise ValueError("Gripper command must be finite")
        self.command = float(command)

    @property
    def finger_targets(self) -> np.ndarray:
        return 0.5 * self.FINGER_RANGE * (
            1.0 + self.current_action * np.array([1.0, -1.0])
        )

    def advance(self) -> None:
        self.current_action = np.clip(
            self.current_action
            + np.array([-1.0, 1.0]) * self.SPEED * np.sign(self.command),
            -1.0,
            1.0,
        )
        # This must be the final finger command before physics. A force-control
        # call would replace POSITION mode, not add holding force to the servo.
        if self.backend_name == "newton":
            self.backend.control_joint_positions(self.finger_targets, self.fingers)
        else:
            self.backend.control_dofs_position(
                self.finger_targets, dofs_idx_local=self.fingers
            )


class LiberoPolicyEvalEnv(PolicyEvalEnv):
    """Policy-only gripper semantics; generic recorded-action replay is unchanged."""

    NEWTON_LIGHT_DIRECTION = (0.0, -0.15, -1.0)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.libero_gripper: LiberoGripperController | None = None
        self._moving_policy_cameras: dict[str, dict[str, Any]] = {}
        self.policy_camera_lighting: dict[str, dict[str, Any]] = {}

    def _resolve_scene_entity_config(self, entity_config: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        config = super()._resolve_scene_entity_config(entity_config, **kwargs)
        if config.get("type") == "mjcf" and config.get("file"):
            from examples.policies.convert_libero_assets import validate_visual_asset

            validate_visual_asset(config["file"])
        if self.config.backend == "newton" and config.get("id") == "floor":
            # Preserve LIBERO's authored floor geometry and texture. The Newton
            # scene disables its additional ground plane explicitly.
            config["ignore_names"] = []
            config["preserve_mjcf_plane_textures"] = True
        return config

    def attach_policy_cameras(self) -> None:
        if self.config.backend != "newton":
            return super().attach_policy_cameras()
        if not self._scene_created or self._scene_built:
            raise RuntimeError("Attach policy cameras after scene creation and before build")
        for raw in self.config.dataset_camera_configs:
            key = str(raw["key"])
            kind = str(raw.get("kind", "entity" if key == "wrist" else "scene"))
            config = self._get_dataset_camera_defaults(key, kind)
            config.update(raw)
            # Newton does not import source MJCF lights. Preserve the ambient
            # baseline unless a directional-light comparison is requested.
            config.setdefault("light_direction", None)
            config.setdefault("light_shadows", False)
            self.policy_camera_lighting[key] = {
                "direction": list(config["light_direction"]) if config["light_direction"] is not None else None,
                "shadows": bool(config["light_shadows"]),
            }
            if kind == "entity":
                self._moving_policy_cameras[key] = dict(config)
            elif kind != "scene":
                raise ValueError(f"Unsupported policy camera kind: {kind}")
            self._policy_camera_handles[key] = self.sim.add_scene_camera(
                {k: v for k, v in config.items() if k not in {"key", "kind", "link", "robot"}}
            )
        if not {"front", "wrist"}.issubset(self._policy_camera_handles):
            raise RuntimeError("Both front and wrist policy cameras are required")

    def _read_camera_rgb(self, camera_key: str) -> np.ndarray:
        if camera_key in self._moving_policy_cameras:
            config = self._moving_policy_cameras[camera_key]
            robot_name = config.get("robot")
            adapter = self.require_robot_adapter() if robot_name is None else self.get_robot_adapter(robot_name)
            if adapter is None:
                raise KeyError(f"Unknown policy-camera robot: {robot_name}")
            link = config.get("link", "auto")
            link = adapter.get_ee_link_name() if link == "auto" else link
            position, quaternion = adapter.robot_entity.get_link_pose(link)
            rotation = self._quat_to_rotmat_wxyz(quaternion)
            position = np.asarray(position)
            camera = self.sim.get_sensor(self._policy_camera_handles[camera_key]).backend_obj
            camera.set_pose(
                pos=position + rotation @ np.asarray(config["pos"]),
                lookat=position + rotation @ np.asarray(config["lookat"]),
                up=rotation @ np.asarray(config["up"]),
            )
        return super()._read_camera_rgb(camera_key)

    def build_for_policy_eval(self, *, replay_hz: float = DEFAULT_REPLAY_HZ) -> None:
        super().build_for_policy_eval(replay_hz=replay_hz)
        if self.libero_gripper is None:
            self.libero_gripper = LiberoGripperController(
                self.require_robot_adapter(), physics_dt=self.get_sim_dt_seconds(),
                backend=self.config.backend,
            )

    def reset_episode(
        self,
        *,
        settle_steps: int,
        num_steps_wait: int = DEFAULT_NUM_STEPS_WAIT,
    ) -> None:
        self._require_libero_gripper().reset()
        super().reset_episode(settle_steps=settle_steps, num_steps_wait=num_steps_wait)

    def _require_libero_gripper(self) -> LiberoGripperController:
        if self.libero_gripper is None:
            raise RuntimeError("Build the policy environment before gripper control")
        return self.libero_gripper

    def _control_gripper(
        self, adapter: Any, target_opening: float, *, gripper_action: float = -1.0
    ) -> None:
        self._require_libero_gripper().set_command(gripper_action)

    def _before_action_substep(self, adapter: Any) -> None:
        self._require_libero_gripper().advance()

    def step_action(
        self, action: Any, *, sync_reference: bool = False
    ) -> dict[str, Any]:
        state = super().step_action(action, sync_reference=sync_reference)
        # The native target ramps; the generic replay target is binary open/closed.
        state["target_gripper_opening"] = float(
            self._require_libero_gripper().finger_targets.sum()
        )
        return state
