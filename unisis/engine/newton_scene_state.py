"""Reset baseline capture/restore and NaN runtime state recovery mixin for NewtonScene."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np


class _NewtonSceneStateMixin:
    """Joint/control baseline snapshot/restore and NaN step recovery."""

    def save_reset_baseline(self) -> None:
        """Capture live joints and control targets used by ``reset_scene``.

        Call again after post-build robot initialization. Solver state is the
        authority: ``model.joint_q`` can still contain the imported zero pose.
        This records state, not mutable model parameters such as drive gains.
        """
        if self.model is None or self.state_0 is None or self.control is None:
            raise RuntimeError("Build the Newton scene before saving a reset baseline")
        jq = self.state_0.joint_q
        jqd = self.state_0.joint_qd
        if jq is not None:
            self._joint_q_snapshot = np.array(jq.numpy(), copy=True)
        if jqd is not None:
            self._joint_qd_snapshot = np.array(jqd.numpy(), copy=True)
        self._reset_control_snapshot = {
            name: np.array(array.numpy(), copy=True)
            for name in ("joint_target_q", "joint_target_qd", "joint_f")
            if (array := getattr(self.control, name, None)) is not None
        }
        self._reset_control_modes = {}
        for entity in self.entity_refs:
            owner = entity._control_mode_owner() if entity._control_mode_owner else None
            if owner is not None:
                self._reset_control_modes[entity.idx] = owner._capture_control_modes()

    def restore_initial_joints(self) -> None:
        """Full model joint restore after Unisis reset_scene."""
        import newton

        self._pending_body_forces.clear()
        if self.model is None or not self._built:
            return
        if self._joint_q_snapshot is not None:
            self.model.joint_q.assign(self._joint_q_snapshot)
            if self.state_0 is not None and self.state_0.joint_q is not None:
                self.state_0.joint_q.assign(self._joint_q_snapshot)
            if self.state_1 is not None and self.state_1.joint_q is not None:
                self.state_1.joint_q.assign(self._joint_q_snapshot)
        if self._joint_qd_snapshot is not None:
            self.model.joint_qd.assign(self._joint_qd_snapshot)
            if self.state_0 is not None and self.state_0.joint_qd is not None:
                self.state_0.joint_qd.assign(self._joint_qd_snapshot)
            if self.state_1 is not None and self.state_1.joint_qd is not None:
                self.state_1.joint_qd.assign(self._joint_qd_snapshot)
        for name, values in self._reset_control_snapshot.items():
            for owner in (self.control, self.model):
                array = getattr(owner, name, None)
                if array is not None:
                    array.assign(values)
        for entity in self.entity_refs:
            owner = entity._control_mode_owner() if entity._control_mode_owner else None
            modes = self._reset_control_modes.get(entity.idx)
            if owner is not None and modes is not None:
                owner._restore_control_modes(modes)
        newton.eval_fk(
            self.model, self.model.joint_q, self.model.joint_qd, self.state_0
        )
        if self.state_1 is not None:
            newton.eval_fk(
                self.model, self.model.joint_q, self.model.joint_qd, self.state_1
            )
        self.notify_state_changed()

    def _array_is_finite(self, arr: Any) -> bool:
        if arr is None:
            return True
        try:
            return bool(np.isfinite(arr.numpy()).all())
        except Exception:
            return True

    def _snapshot_runtime_state(self) -> Optional[Dict[str, np.ndarray]]:
        if self.model is None or self.state_0 is None:
            return None
        snap: Dict[str, np.ndarray] = {}
        try:
            # Both solvers write live joints into state_0; model joints may be stale.
            if self.state_0.joint_q is not None:
                snap["s0_joint_q"] = np.array(self.state_0.joint_q.numpy(), copy=True)
            if self.state_0.joint_qd is not None:
                snap["s0_joint_qd"] = np.array(self.state_0.joint_qd.numpy(), copy=True)
            if self.state_0.body_q is not None:
                snap["state0_body_q"] = np.array(self.state_0.body_q.numpy(), copy=True)
            if self.state_0.body_qd is not None:
                snap["state0_body_qd"] = np.array(
                    self.state_0.body_qd.numpy(), copy=True
                )
        except Exception:
            return None
        return snap

    def _runtime_is_finite(self) -> bool:
        if self.model is None or self.state_0 is None:
            return True
        if not self._array_is_finite(self.state_0.joint_q):
            return False
        if not self._array_is_finite(self.state_0.joint_qd):
            return False
        if not self._array_is_finite(self.state_0.body_q):
            return False
        if not self._array_is_finite(self.state_0.body_qd):
            return False
        return True

    def _restore_runtime_state(self, snap: Optional[Dict[str, np.ndarray]]) -> None:
        if self.model is None or self.state_0 is None:
            return
        restored = False
        if snap:
            try:
                for name in ("joint_q", "joint_qd"):
                    key = "s0_" + name
                    if key in snap:
                        for owner in (self.model, self.state_0, self.state_1):
                            arr = getattr(owner, name, None)
                            if arr is not None:
                                arr.assign(snap[key])
                # Preserve XPBD's maximal-coordinate state exactly; FK would
                # discard constraint residuals and overwrite the saved body velocities.
                for name in ("body_q", "body_qd"):
                    key = "state0_" + name
                    if key in snap:
                        for state in (self.state_0, self.state_1):
                            arr = getattr(state, name, None)
                            if arr is not None:
                                arr.assign(snap[key])
                restored = self._runtime_is_finite()
            except Exception:
                restored = False
        if not restored:
            self.restore_initial_joints()
        for state in (self.state_0, self.state_1):
            if state is not None:
                state.clear_forces()
        if restored:
            self.notify_state_changed()
