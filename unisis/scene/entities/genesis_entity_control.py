"""Joint/DOF control, link pose queries, and Genesis IK mixin for GenesisEntity."""

import logging
import numbers
from typing import Any, List, Optional

from unisis.scene.entities.genesis_entity_sync import _genesis_backend_errors

logger = logging.getLogger(__name__)


class _GenesisEntityControlMixin:
    """Joint index lookup, DOF position/force control, IK, and link pose access."""

    def get_backend_index(self) -> Optional[int]:
        if self._backend_entity is None:
            return None
        return getattr(self._backend_entity, "idx", None)

    def get_joint_count(self) -> int:
        if self._backend_entity is None:
            return 0
        return getattr(self._backend_entity, "n_dofs", 0)

    def _joint_index(self, name: str) -> int:
        """Resolve name -> entity-local DOF index; cache.

        Control APIs use entity-local ``dofs_idx_local``; ``dof_start`` is scene-global.
        """
        if self._joint_name_to_index is None:
            self._joint_name_to_index = {}
        if name in self._joint_name_to_index:
            return self._joint_name_to_index[name]
        try:
            joint = self._backend_entity.get_joint(name) if self._backend_entity else None
        except _genesis_backend_errors(KeyError) as exc:
            raise ValueError(f"Joint not found: {name}") from exc
        if joint is None:
            raise ValueError(f"Joint not found: {name}")
        local = getattr(joint, "dofs_idx_local", None)
        if local is not None and len(local) > 0:
            idx = int(local[0])
        elif hasattr(joint, "dof_start"):
            idx = int(joint.dof_start)
        else:
            raise ValueError(f"Cannot get DOF index for joint: {name}")
        self._joint_name_to_index[name] = idx
        return idx

    def get_joint_indices(self, joint_names: Optional[List[str]] = None) -> List[int]:
        if self._backend_entity is None or not hasattr(self._backend_entity, "joints"):
            return []
        n_dofs = getattr(self._backend_entity, "n_dofs", 0)
        if joint_names is None:
            return list(range(n_dofs))
        return [self._joint_index(n) for n in joint_names]

    def get_orientation_quat(self) -> Any:
        """Quat (w,x,y,z) from backend."""
        if self._backend_entity is None:
            raise NotImplementedError("No backend entity")
        return self._backend_entity.get_quat()

    def get_angular_velocity_world(self) -> Any:
        """Angular velocity in world frame."""
        if self._backend_entity is None:
            raise NotImplementedError("No backend entity")
        return self._backend_entity.get_ang()

    def get_dof_positions(self, joint_indices: Optional[List[int]] = None) -> Any:
        if self._backend_entity is None:
            raise NotImplementedError("No backend entity")
        if joint_indices is None:
            joint_indices = self.get_joint_indices(None)
        return self._backend_entity.get_dofs_position(joint_indices)

    def get_dof_velocities(self, joint_indices: Optional[List[int]] = None) -> Any:
        if self._backend_entity is None:
            raise NotImplementedError("No backend entity")
        if joint_indices is None:
            joint_indices = self.get_joint_indices(None)
        return self._backend_entity.get_dofs_velocity(joint_indices)

    def set_dofs_position(
        self,
        position: Any,
        joint_indices: Optional[List[int]] = None,
    ) -> None:
        """One-shot set DOF positions (e.g. reset); backend must support set_dofs_position."""
        if self._backend_entity is None or not hasattr(
            self._backend_entity, "set_dofs_position"
        ):
            raise NotImplementedError("set_dofs_position is unavailable")
        import numpy as np

        pos = np.asarray(position).flatten()
        if joint_indices is None:
            joint_indices = self.get_joint_indices(None)
        if not np.isfinite(pos).all() or len(pos) != len(joint_indices):
            raise ValueError("finite positions must match joint_indices")
        self._backend_entity.set_dofs_position(pos, joint_indices)

    def set_joint_gains(
        self,
        kp: Any,
        kv: Any,
        joint_indices_or_names: Optional[Any] = None,
    ) -> None:
        if self._backend_entity is None:
            raise RuntimeError("entity is not bound")
        dofs_idx = joint_indices_or_names
        if dofs_idx is None or (len(dofs_idx) and isinstance(dofs_idx[0], str)):
            dofs_idx = self.get_joint_indices(dofs_idx)
        import numpy as np

        kp = np.broadcast_to(np.asarray(kp, dtype=float), (len(dofs_idx),)).copy()
        kv = np.broadcast_to(np.asarray(kv, dtype=float), (len(dofs_idx),)).copy()
        if (
            not np.isfinite(kp).all()
            or not np.isfinite(kv).all()
            or np.any(kp < 0)
            or np.any(kv < 0)
        ):
            raise ValueError("joint gains must be finite and nonnegative")
        self._backend_entity.set_dofs_kp(kp, dofs_idx)
        self._backend_entity.set_dofs_kv(kv, dofs_idx)

    def set_joint_force_range(self, lower, upper, joint_indices=None) -> None:
        import numpy as np

        if self._backend_entity is None:
            raise RuntimeError("entity is not bound")
        if joint_indices is None:
            joint_indices = self.get_joint_indices(None)
        lower = np.broadcast_to(
            np.asarray(lower, dtype=float), (len(joint_indices),)
        ).copy()
        upper = np.broadcast_to(
            np.asarray(upper, dtype=float), (len(joint_indices),)
        ).copy()
        if (
            not np.isfinite(lower).all()
            or not np.isfinite(upper).all()
            or np.any(lower > upper)
        ):
            raise ValueError("force limits must be finite and ordered")
        self._backend_entity.set_dofs_force_range(lower, upper, joint_indices)

    def control_joint_positions(
        self, q: Any, joint_indices: Optional[List[int]] = None
    ) -> None:
        if self._backend_entity is None or not hasattr(
            self._backend_entity, "control_dofs_position"
        ):
            raise NotImplementedError("control_dofs_position not available")
        import numpy as np
        import torch

        q = np.asarray(q, dtype=np.float32).flatten()
        if joint_indices is None:
            joint_indices = self.get_joint_indices(None)
        try:
            import genesis as gs

            q = torch.as_tensor(q, dtype=gs.tc_float, device=gs.device)
        except Exception:
            q = torch.as_tensor(q, dtype=torch.float32)
        self._backend_entity.control_dofs_position(q, joint_indices)

    def control_joint_forces(
        self, f: Any, joint_indices: Optional[List[int]] = None
    ) -> None:
        if self._backend_entity is None or not hasattr(
            self._backend_entity, "control_dofs_force"
        ):
            raise NotImplementedError("control_dofs_force not available")
        import numpy as np
        import torch

        fv = np.asarray(f, dtype=np.float32).flatten()
        if joint_indices is None:
            joint_indices = self.get_joint_indices(None)
        try:
            import genesis as gs

            ft = torch.as_tensor(fv, dtype=gs.tc_float, device=gs.device)
        except Exception:
            ft = torch.as_tensor(fv, dtype=torch.float32)
        self._backend_entity.control_dofs_force(ft, joint_indices)

    def _convert_joint_positions(self, values: Any, *, to_qpos: bool) -> Any:
        """Convert Genesis coordinates and controller DOFs without touching live state."""
        import numpy as np
        from genesis.utils import geom as gu

        be = self._backend_entity
        values = np.asarray(values, dtype=np.float64).reshape(-1)
        expected = be.n_dofs if to_qpos else be.n_qs
        if values.size != expected:
            raise ValueError(
                f"Expected {expected} joint coordinates, got {values.size}"
            )
        out = np.empty(be.n_qs if to_qpos else be.n_dofs, dtype=np.float64)
        reference = np.asarray(be.init_qpos, dtype=np.float64)
        for joint in be.joints:
            nq, nd = joint.n_qs, joint.n_dofs
            if not nq and not nd:
                continue
            q = joint.q_start - be.q_start
            d = joint.dof_start - be.dof_start
            if nq == nd:
                # Genesis DOF positions are offsets from qpos0 for scalar joints.
                if to_qpos:
                    out[q : q + nq] = values[d : d + nd] + reference[q : q + nq]
                else:
                    out[d : d + nd] = values[q : q + nq] - reference[q : q + nq]
            elif (nq, nd) in ((7, 6), (4, 3)):
                offset = 3 if nq == 7 else 0
                if to_qpos:
                    out[q : q + offset] = values[d : d + offset]
                    out[q + offset : q + nq] = gu.xyz_to_quat(
                        values[d + offset : d + nd]
                    )
                else:
                    out[d : d + offset] = values[q : q + offset]
                    quat = values[q + offset : q + nq]
                    norm = np.linalg.norm(quat)
                    if not np.isfinite(norm) or norm == 0:
                        raise ValueError(
                            "Invalid quaternion in Genesis joint coordinates"
                        )
                    out[d + offset : d + nd] = gu.quat_to_xyz(quat / norm)
            else:
                raise NotImplementedError(
                    f"Unsupported Genesis joint layout: {nq} qpos, {nd} DOFs"
                )
        return out

    def _normalize_ik_init_qpos(self, init_qpos: Any) -> Any:
        """Ensure Genesis IK ``init_qpos`` is shape ``(1, n_qs)`` and keeps caller seed.

        Callers often pass dof-length vectors (or current dofs with a few joints
        overwritten). Previously a length mismatch dropped the seed entirely and
        fell back to raw ``get_qpos()``. Always merge into full ``n_qs`` instead.
        """
        import numpy as np

        be = self._backend_entity
        if be is None:
            return None
        n_qs = getattr(be, "n_qs", None)
        n_dofs = getattr(be, "n_dofs", None)
        if n_qs is None:
            if init_qpos is None:
                return None
            flat = np.asarray(init_qpos, dtype=np.float64).reshape(-1)
            return flat.reshape(1, -1)

        def _current_qpos() -> np.ndarray | None:
            if not hasattr(be, "get_qpos"):
                return None
            try:
                q = be.get_qpos()
                if hasattr(q, "cpu"):
                    q = q.cpu().numpy()
                q = np.asarray(q, dtype=np.float64).reshape(-1)
                return q if q.size == int(n_qs) else None
            except Exception:
                return None

        base = _current_qpos()
        if init_qpos is None:
            return None if base is None else base.reshape(1, -1)

        flat = np.asarray(init_qpos, dtype=np.float64).reshape(-1)
        if flat.size == int(n_qs) and np.all(np.isfinite(flat)):
            return flat.reshape(1, -1)

        # A DOF-length seed contains Euler angles where qpos contains quaternions.
        if (
            n_dofs is not None
            and flat.size == int(n_dofs)
            and np.all(np.isfinite(flat))
        ):
            return self._convert_joint_positions(flat, to_qpos=True).reshape(1, -1)

        # Already a full qpos but wrong batch shape, or unusable seed -> keep base.
        if base is not None:
            return base.reshape(1, -1)
        return None

    def inverse_kinematics(
        self,
        target_pos: List[float],
        ee_link_name: str,
        target_quat: Optional[List[float]] = None,
        **kwargs: Any,
    ) -> tuple:
        if self._backend_entity is None or not hasattr(
            self._backend_entity, "inverse_kinematics"
        ):
            raise NotImplementedError("inverse_kinematics not available")
        link = self._backend_entity.get_link(ee_link_name)
        if link is None:
            raise ValueError(f"Link '{ee_link_name}' not found")

        import numpy as np

        return_error = kwargs.pop("return_error", False)
        # Genesis IK rejects Newton-specific keyword arguments.
        kwargs.pop("ik_iterations", None)
        kwargs.pop("max_iterations", None)
        # Merge partial DOF seeds into the full qpos layout expected by Genesis IK.
        kwargs["init_qpos"] = self._normalize_ik_init_qpos(kwargs.get("init_qpos"))

        result = self._backend_entity.inverse_kinematics(
            link=link,
            pos=target_pos,
            quat=target_quat,
            return_error=return_error,
            **kwargs,
        )
        qpos_ik = result[0] if return_error else result
        qpos_ik = qpos_ik.cpu().numpy()
        if qpos_ik.ndim > 1:
            qpos_ik = qpos_ik[0]

        q_out = self._convert_joint_positions(qpos_ik, to_qpos=False)
        if not np.isfinite(q_out).all():
            raise RuntimeError("Genesis IK produced non-finite joint targets")
        if return_error:
            return (q_out, result[1])
        return (q_out,)

    def get_link(self, link_name: str) -> Optional[Any]:
        if self._backend_entity is None or not hasattr(
            self._backend_entity, "get_link"
        ):
            return None
        try:
            return self._backend_entity.get_link(link_name)
        except _genesis_backend_errors(KeyError) as exc:
            logger.debug("GenesisEntity.get_link(%r) failed: %s", link_name, exc)
            return None

    def get_link_pose(self, link_id: int | str) -> tuple[Any, Any]:
        """World pose of the authored link frame, preserving Genesis tensor batches.

        Genesis 1.4 aligns a free body's entire fixed subtree to its composite
        inertia, but only the root getter removes that alignment. Restore the
        authored frame of a fixed child before composing asset-local sites.
        """
        backend = self._backend_entity
        if backend is None:
            return super().get_link_pose(link_id)
        if isinstance(link_id, numbers.Integral) and not isinstance(link_id, bool):
            link_idx = int(link_id)
            if not 0 <= link_idx < len(backend.links):
                raise ValueError(f"Link index {link_id!r} not found")
            link = backend.links[link_idx]
        else:
            link = self.get_link(link_id)
        if link is None:
            raise ValueError(f"Link {link_id!r} not found")

        root_idx = getattr(link, "root_idx", None)
        link_start = getattr(backend, "link_start", None)
        if root_idx is None or link_start is None:
            return link.get_pos(), link.get_quat()
        root_local = int(root_idx) - int(link_start)
        root = backend.links[root_local]
        if link.idx == root.idx or not getattr(root, "aligned", False):
            return link.get_pos(), link.get_quat()

        # Alignment currently only covers fixed subtrees. Keep articulated links
        # on their native path if upstream extends the alignment feature later.
        ancestor = link
        while ancestor.idx != root.idx:
            if any(joint.n_dofs for joint in ancestor.joints):
                return link.get_pos(), link.get_quat()
            ancestor = backend.links[int(ancestor.parent_idx) - int(backend.link_start)]

        from genesis.utils import geom as gu

        local_pos, local_quat = gu.inv_transform_pos_quat_by_trans_quat(
            link.get_pos(relative=False),
            link.get_quat(relative=False),
            root.get_pos(relative=False),
            root.get_quat(relative=False),
        )
        return gu.transform_pos_quat_by_trans_quat(
            local_pos, local_quat, root.get_pos(), root.get_quat()
        )

    def get_link_orientation_quat(self, link_name: str) -> Any:
        """Link orientation (w,x,y,z) as numpy float32."""
        import numpy as np

        link = self.get_link(link_name)
        if link is None or not hasattr(link, "get_quat"):
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        _, q = self.get_link_pose(link_name)
        if hasattr(q, "detach"):
            q = q.detach().cpu().numpy()
        q = np.asarray(q, dtype=np.float32).flatten()
        return q if q.size >= 4 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    def get_link_angular_velocity(self, link_name: str) -> Any:
        """Link angular velocity in world frame (3,) as numpy float32."""
        import numpy as np

        link = self.get_link(link_name)
        if link is None or not hasattr(link, "get_ang"):
            return np.zeros(3, dtype=np.float32)
        ang = link.get_ang()
        ang = np.asarray(ang, dtype=np.float32).flatten()
        return ang[:3] if ang.size >= 3 else np.zeros(3, dtype=np.float32)

    def zero_all_dofs_velocity(self, **kwargs: Any) -> None:
        if self._backend_entity is None:
            return
        if hasattr(self._backend_entity, "zero_all_dofs_velocity"):
            self._backend_entity.zero_all_dofs_velocity(**kwargs)
