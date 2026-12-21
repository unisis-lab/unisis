"""State reset, checkpointing, residual force clear, and control snapshot mixin for GenesisEngine."""

import logging
import os
from typing import Any, Union

import numpy as np

from unisis.engine.genesis_helpers import _genesis_backend_errors, _is_robot_entity

logger = logging.getLogger(__name__)


class _GenesisStateMixin:
    """Genesis scene state reset, checkpoints, and robot control snapshots."""

    def clear_scene_residual_state(self, scene: Any) -> None:
        """
        Clear residual physics state so that after reset_scene() the next step
        does not apply leftover state from before reset. Cleared state includes:

        - External forces/torques (apply_links_external_wrench): if the engine
          keeps them across steps, they would otherwise still be applied after
          pose/velocity restore and can push the robot or objects.
        - Any other RigidSolver buffers that persist per step (engine-specific).
        """
        if scene is None or not hasattr(scene, "sim"):
            return
        sim = getattr(scene, "sim", None)
        if sim is None:
            return
        rigid_solver = getattr(sim, "rigid_solver", None)
        if rigid_solver is None:
            # Try scene.sim.solvers and find RigidSolver
            try:
                gs = self._get_genesis_module()
                RigidSolver = getattr(
                    getattr(gs, "engine", None), "RigidSolver", None
                ) or getattr(gs, "RigidSolver", None)
                solvers = getattr(sim, "solvers", None) or []
                for s in solvers:
                    if RigidSolver is not None and isinstance(s, RigidSolver):
                        rigid_solver = s
                        break
            except _genesis_backend_errors() as exc:
                logger.debug("Genesis RigidSolver probe skipped: %s", exc)
        if rigid_solver is None:
            return
        try:
            rigid_solver.clear_external_force()
        except _genesis_backend_errors() as exc:
            logger.debug("clear_external_force skipped: %s", exc)

    def save_checkpoint(self, scene: Any, path: Union[str, os.PathLike]) -> None:
        """Write a Genesis trajectory checkpoint via ``Scene.save_checkpoint``."""
        if scene is None:
            raise ValueError("scene is None")
        if not hasattr(scene, "save_checkpoint"):
            raise NotImplementedError("Genesis scene does not provide save_checkpoint")
        scene.save_checkpoint(path)

    def load_checkpoint(self, scene: Any, path: Union[str, os.PathLike]) -> int:
        """Restore into the existing scene, preserving entity and camera bindings."""
        if scene is None:
            raise ValueError("scene is None")
        from genesis.recorders.trajectory import STEPS_FIELD, Trajectory

        # Scene.load_checkpoint creates a new scene; Trajectory can restore in place.
        trajectory = Trajectory(path, scene=scene)
        trajectory.seek(-1)
        return int(np.asarray(trajectory.frame(-1)[STEPS_FIELD]).max())

    def get_backend_state(self, scene: Any) -> Any:
        """Return Genesis ``SimState`` (delegates to ``Scene.get_state``)."""
        if scene is None:
            raise ValueError("scene is None")
        if not hasattr(scene, "get_state"):
            raise NotImplementedError("Genesis scene does not provide get_state")
        return scene.get_state()

    def reset_backend_state(
        self,
        scene: Any,
        state: Any = None,
        *,
        envs_idx: Any = None,
    ) -> None:
        """Reset Genesis scene (delegates to ``Scene.reset``)."""
        if scene is None:
            raise ValueError("scene is None")
        if not hasattr(scene, "reset"):
            raise NotImplementedError("Genesis scene does not provide reset")
        if envs_idx is not None:
            scene.reset(state, envs_idx)
        else:
            scene.reset(state)

    @staticmethod
    def _tensor_to_float_list(value: Any) -> list[float]:
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        return [float(x) for x in np.asarray(value, dtype=np.float64).reshape(-1)]

    def capture_control_snapshot(
        self,
        scene: Any,
        entity_manager: Any,
    ) -> dict[str, Any] | None:
        """Capture per-robot control mode and target/force vectors."""
        del scene
        snapshot: dict[str, Any] = {}
        for entity in entity_manager.get_all_entities():
            if not _is_robot_entity(entity):
                continue
            backend_entity = getattr(entity, "backend_entity", None)
            if backend_entity is None or not hasattr(
                backend_entity, "get_dofs_control_force"
            ):
                continue
            raw_force = backend_entity.get_dofs_control_force()
            entry: dict[str, Any] = (
                {"force": self._tensor_to_float_list(raw_force)}
                if raw_force is not None
                else {}
            )
            solver = getattr(backend_entity, "_solver", None)
            dyn_dofs = getattr(getattr(solver, "dyn_state", None), "dofs", None)
            d_start = getattr(backend_entity, "dof_start", None)
            d_end = getattr(backend_entity, "dof_end", None)
            if (
                dyn_dofs is not None
                and isinstance(d_start, int)
                and isinstance(d_end, int)
                and d_end > d_start
            ):
                try:
                    sl = slice(d_start, d_end)
                    modes = np.asarray(dyn_dofs.ctrl_mode.to_numpy())[sl, 0].astype(int).tolist()
                    pos = np.asarray(dyn_dofs.ctrl_pos.to_numpy())[sl, 0].astype(float).tolist()
                    vel = np.asarray(dyn_dofs.ctrl_vel.to_numpy())[sl, 0].astype(float).tolist()
                    ctrl_f = np.asarray(dyn_dofs.ctrl_force.to_numpy())[sl, 0].astype(float).tolist()
                    entry = {
                        "mode": modes,
                        "pos": pos,
                        "vel": vel,
                        "force": ctrl_f,
                    }
                except Exception as exc:
                    logger.debug("Genesis ctrl_mode snapshot fallback: %s", exc)
            if entry:
                snapshot[str(entity.id)] = entry
        return snapshot or None

    def restore_control_snapshot(
        self,
        scene: Any,
        entity_manager: Any,
        snapshot: dict[str, Any] | None,
    ) -> None:
        """Restore captured POSITION/VELOCITY/FORCE control state per DOF."""
        del scene
        if not snapshot:
            return
        try:
            import genesis as gs

            mode_pos = int(gs.CTRL_MODE.POSITION)
            mode_vel = int(gs.CTRL_MODE.VELOCITY)
        except Exception:
            mode_pos, mode_vel = 0, 1
        for entity_id, payload in snapshot.items():
            entity = entity_manager.get_entity(entity_id)
            if entity is None:
                continue
            backend_entity = getattr(entity, "backend_entity", None)
            if backend_entity is None or not hasattr(
                backend_entity, "control_dofs_force"
            ):
                continue
            if isinstance(payload, list):
                force_arr = np.asarray(payload, dtype=np.float32)
                backend_entity.control_dofs_force(force_arr)
                continue
            if not isinstance(payload, dict):
                continue
            modes = payload.get("mode")
            forces = payload.get("force")
            if not modes:
                if forces is not None:
                    backend_entity.control_dofs_force(np.asarray(forces, dtype=np.float32))
                continue
            pos_vals = payload.get("pos") or []
            vel_vals = payload.get("vel") or []
            force_vals = forces or []
            pos_idx = [i for i, m in enumerate(modes) if int(m) == mode_pos]
            vel_idx = [i for i, m in enumerate(modes) if int(m) == mode_vel]
            force_idx = [
                i for i, m in enumerate(modes) if int(m) not in (mode_pos, mode_vel)
            ]
            if pos_idx and hasattr(backend_entity, "control_dofs_position"):
                backend_entity.control_dofs_position(
                    np.asarray([pos_vals[i] for i in pos_idx], dtype=np.float32),
                    dofs_idx_local=pos_idx,
                )
            if vel_idx and hasattr(backend_entity, "control_dofs_velocity"):
                backend_entity.control_dofs_velocity(
                    np.asarray([vel_vals[i] for i in vel_idx], dtype=np.float32),
                    dofs_idx_local=vel_idx,
                )
            if force_idx:
                backend_entity.control_dofs_force(
                    np.asarray([force_vals[i] for i in force_idx], dtype=np.float32),
                    dofs_idx_local=force_idx,
                )
