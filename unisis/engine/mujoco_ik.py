"""Mink-based Franka / Panda IK helpers for the MuJoCo Unisis backend.

Ported from the proven ego2robot ``FrankaIK`` worker, adapted so Unisis teleop
can target the ``hand`` body pose (position + wxyz quaternion) without the
ego2robot canonical-gripper axis remapping.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np


def _load_mink_mujoco():
    try:
        import mink
        import mujoco
    except ImportError as exc:
        raise RuntimeError(
            "MuJoCo Mink IK requires packages `mink` and `mujoco` "
            "(install via `uv sync` or `uv sync --extra mujoco`)"
        ) from exc
    return mink, mujoco


def quat_wxyz_to_rotation_matrix(quat_wxyz: np.ndarray) -> np.ndarray:
    """Convert a (w, x, y, z) unit quaternion to a 3x3 rotation matrix."""
    q = np.asarray(quat_wxyz, dtype=float).reshape(4)
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


class FrankaMinkIK:
    """Differential IK for a Panda / Franka MJCF using Mink ``FrameTask``.

    Mink ``Configuration`` owns its ``MjData``. Prefer binding the Unisis scene
    to ``configuration.data`` so IK writes and ``mj_step`` share one state.
    """

    def __init__(
        self,
        model: Any = None,
        *,
        xml_path: Path | str | None = None,
        configuration: Any = None,
        eef_frame: str = "hand",
        eef_frame_type: str = "body",
        tcp_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
        dt: float = 0.01,
        max_iters: int = 40,
        tol: float = 1e-4,
    ) -> None:
        self.mink, self.mujoco = _load_mink_mujoco()
        if configuration is not None:
            self.configuration = configuration
            self.model = configuration.model
        elif model is not None:
            self.model = model
            self.configuration = self.mink.Configuration(model)
        elif xml_path is not None:
            self.model = self.mujoco.MjModel.from_xml_path(str(xml_path))
            self.configuration = self.mink.Configuration(self.model)
        else:
            raise ValueError("FrankaMinkIK requires model, xml_path, or configuration")
        self.task = self.mink.FrameTask(
            frame_name=eef_frame,
            frame_type=eef_frame_type,
            position_cost=1.0,
            orientation_cost=1.0,
            lm_damping=1.0,
        )
        self.posture_task = None
        self.tcp_offset = np.asarray(tcp_offset, dtype=float)
        self.limits = [self.mink.ConfigurationLimit(self.model)]
        self.dt = float(dt)
        self.max_iters = int(max_iters)
        self.tol = float(tol)
        self.eef_frame = str(eef_frame)
        # Prefer daqp (ships with mink/qpsolvers); fall back to quadprog if present.
        self.qp_solver = "daqp"
        try:
            import qpsolvers

            available = set(qpsolvers.available_solvers)
            if "daqp" in available:
                self.qp_solver = "daqp"
            elif "quadprog" in available:
                self.qp_solver = "quadprog"
        except Exception:
            pass

    @property
    def data(self) -> Any:
        return self.configuration.data

    def adopt_qpos(self, qpos: np.ndarray) -> None:
        """Copy an external qpos into the Mink configuration and forward kinematics."""
        q = np.asarray(qpos, dtype=float).reshape(-1)
        if q.size != self.model.nq:
            raise ValueError(f"qpos length {q.size} != model.nq {self.model.nq}")
        self.configuration.update(q)
        self.mujoco.mj_forward(self.model, self.data)

    def reset_home(self) -> None:
        """Apply the Menagerie ``home`` keyframe while preserving free-body poses."""
        key_id = self.mujoco.mj_name2id(self.model, self.mujoco.mjtObj.mjOBJ_KEY, "home")
        if key_id < 0:
            self.configuration.update(self.model.qpos0.copy())
        else:
            qpos = self.model.key_qpos[key_id].copy()
            for joint_id in range(self.model.njnt):
                if self.model.jnt_type[joint_id] == self.mujoco.mjtJoint.mjJNT_FREE:
                    address = int(self.model.jnt_qposadr[joint_id])
                    qpos[address : address + 7] = self.model.qpos0[address : address + 7]
            self.configuration.update(qpos)
        self.mujoco.mj_forward(self.model, self.data)

    def _snapshot_free_qpos(self) -> dict[int, np.ndarray]:
        out: dict[int, np.ndarray] = {}
        data = self.data
        for joint_id in range(self.model.njnt):
            if self.model.jnt_type[joint_id] == self.mujoco.mjtJoint.mjJNT_FREE:
                address = int(self.model.jnt_qposadr[joint_id])
                out[joint_id] = data.qpos[address : address + 7].copy()
        return out

    def _restore_free_qpos(self, snapshot: dict[int, np.ndarray]) -> None:
        data = self.data
        for joint_id, values in snapshot.items():
            address = int(self.model.jnt_qposadr[joint_id])
            data.qpos[address : address + 7] = values

    def solve(
        self,
        position: np.ndarray,
        rotation_matrix: np.ndarray,
        *,
        posture_target: np.ndarray | None = None,
        posture_cost: np.ndarray | float | None = None,
        init_qpos: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float, bool]:
        """Solve IK toward a world-frame EE pose.

        Args:
            position: Desired EE frame origin (or TCP if ``tcp_offset`` is set).
            rotation_matrix: Desired 3x3 rotation of the EE frame.
            posture_target: Optional full-model qpos for a soft posture task.
            posture_cost: Scalar or per-DoF posture costs.
            init_qpos: Optional seed; defaults to the current configuration.

        Returns:
            ``(qpos, position_error, converged)``
        """
        if init_qpos is not None:
            self.adopt_qpos(init_qpos)
        free_snapshot = self._snapshot_free_qpos()
        rotation = np.asarray(rotation_matrix, dtype=float).reshape(3, 3)
        position = np.asarray(position, dtype=float).reshape(3)
        frame_position = position - rotation @ self.tcp_offset
        target = self.mink.SE3.from_rotation_and_translation(
            self.mink.SO3.from_matrix(rotation),
            frame_position,
        )
        self.task.set_target(target)
        tasks = [self.task]
        if posture_target is not None:
            cost = np.asarray(
                0.0 if posture_cost is None else posture_cost,
                dtype=float,
            )
            if self.posture_task is None:
                self.posture_task = self.mink.PostureTask(
                    self.model, cost=cost, gain=0.7
                )
            else:
                self.posture_task.set_cost(cost)
            self.posture_task.set_target(np.asarray(posture_target, dtype=float))
            tasks.append(self.posture_task)
        converged = False
        for _ in range(self.max_iters):
            velocity = self.mink.solve_ik(
                self.configuration,
                tasks,
                self.dt,
                self.qp_solver,
                limits=self.limits,
            )
            self.configuration.integrate_inplace(velocity, self.dt)
            error = self.task.compute_error(self.configuration)
            if float(np.linalg.norm(error)) < self.tol:
                converged = True
                break
        self._restore_free_qpos(free_snapshot)
        data = self.data
        self.mujoco.mj_forward(self.model, data)
        frame_id = self.mujoco.mj_name2id(
            self.model, self.mujoco.mjtObj.mjOBJ_BODY, self.eef_frame
        )
        if frame_id < 0:
            position_error = float("inf")
        else:
            actual_tcp = (
                data.xpos[frame_id]
                + data.xmat[frame_id].reshape(3, 3) @ self.tcp_offset
            )
            position_error = float(np.linalg.norm(actual_tcp - position))
        return self.configuration.q.copy(), position_error, converged

    def solve_pose_wxyz(
        self,
        position: np.ndarray,
        quat_wxyz: np.ndarray | None = None,
        **kwargs: Any,
    ) -> tuple[np.ndarray, float, bool]:
        """Solve IK from a world position and optional wxyz quaternion."""
        if quat_wxyz is None:
            # Keep current EE orientation when orientation is omitted.
            frame_id = self.mujoco.mj_name2id(
                self.model, self.mujoco.mjtObj.mjOBJ_BODY, self.eef_frame
            )
            if frame_id < 0:
                rotation = np.eye(3)
            else:
                self.mujoco.mj_forward(self.model, self.data)
                rotation = self.data.xmat[frame_id].reshape(3, 3).copy()
        else:
            rotation = quat_wxyz_to_rotation_matrix(quat_wxyz)
        return self.solve(position, rotation, **kwargs)


def bind_franka_mink_ik(
    model: Any,
    data: Any,
    *,
    eef_frame: str = "hand",
    configuration: Any = None,
) -> FrankaMinkIK:
    """Create a Mink IK helper and sync it from an existing ``MjData``."""
    solver = FrankaMinkIK(
        model=model,
        configuration=configuration,
        eef_frame=eef_frame,
    )
    if configuration is None:
        # Mink owns a new MjData; seed it from Unisis then caller should adopt it.
        solver.adopt_qpos(np.asarray(data.qpos, dtype=float).copy())
    return solver
