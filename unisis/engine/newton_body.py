"""Per-entity backend body handle and config/pose helpers for the Newton backend."""

from __future__ import annotations

import math
import os
import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from unisis.engine.geometry import (
    euler_degrees_to_quat_wxyz as _euler_degrees_to_quat_wxyz,
)
from unisis.engine.geometry import (
    parse_entity_friction as _parse_entity_friction,
)
from unisis.engine.geometry import (
    parse_entity_gravity_compensation as _parse_entity_gravity_compensation,
)
from unisis.engine.geometry import (
    parse_entity_restitution as _parse_entity_restitution,
)


class NewtonNoopEntityCameraSensor:
    """
    Placeholder handle when entity-attached cameras are not implemented on Newton.
    Unisis still stores a normal handle; get_sensor_output returns rgb/depth None.
    """

    unisis_noop_sensor: bool = True


def _entity_collision_enabled(entity_config: dict) -> bool:
    raw = entity_config.get("collision", True)
    if raw is None:
        return True
    return bool(raw)


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _parse_surface_color(
    entity_config: Dict[str, Any],
) -> Optional[Tuple[float, float, float]]:
    """Parse an RGB or RGBA ``surface_color`` config value into a finite RGB 3-tuple."""
    raw = entity_config.get("surface_color")
    if isinstance(raw, (list, tuple, np.ndarray)) and len(raw) in (3, 4):
        try:
            rgb = tuple(float(c) for c in raw[:3])
        except (TypeError, ValueError):
            return None
        if all(math.isfinite(c) for c in rgb):
            return rgb
    return None


def _normalize_newton_solver(value: Any) -> str:
    if value is None:
        return "auto"
    if not isinstance(value, str):
        raise ValueError("Newton solver must be auto, xpbd, mujoco, or steel")
    name = value.strip().lower()
    name = {"solver_mujoco": "mujoco", "solver_xpbd": "xpbd", "solver_steel": "steel"}.get(name, name)
    if name not in {"auto", "xpbd", "mujoco", "steel"}:
        raise ValueError(f"Unknown Newton solver {value!r}; expected auto, xpbd, mujoco, or steel")
    return name


def _newton_shape_cfg(
    newton_mod: Any, collision: bool, entity_config: Optional[dict] = None
) -> Any:
    cfg = newton_mod.ModelBuilder.ShapeConfig()
    if not collision:
        cfg.has_shape_collision = False
    if entity_config is not None:
        mu, mu_torsional, mu_rolling = _parse_entity_friction(entity_config)
        if mu is not None:
            cfg.mu = mu
            if cfg.mu_static is not None and cfg.mu_static < mu:
                cfg.mu_static = mu
        if mu_torsional is not None:
            cfg.mu_torsional = mu_torsional
        if mu_rolling is not None:
            cfg.mu_rolling = mu_rolling
        if mu_torsional is not None and mu_rolling is not None:
            cfg.friction_mode = newton_mod.ShapeFrictionMode.SLIDING_TORSIONAL_ROLLING
        elif mu_torsional is not None:
            cfg.friction_mode = newton_mod.ShapeFrictionMode.SLIDING_TORSIONAL
        elif mu_rolling is not None:
            cfg.friction_mode = newton_mod.ShapeFrictionMode.SLIDING_ROLLING
        restitution = _parse_entity_restitution(entity_config)
        if restitution is not None:
            cfg.restitution = restitution
    return cfg


def _pose_from_entity_config(entity_config: dict) -> Any:
    """Build warp transform from Unisis entity_config (position, rotation or euler)."""
    import warp as wp

    pos = entity_config.get("position") or [0.0, 0.0, 0.0]
    p = wp.vec3(float(pos[0]), float(pos[1]), float(pos[2]))
    if entity_config.get("euler") is not None:
        eu = entity_config["euler"]
        q = _euler_degrees_to_quat_wxyz((float(eu[0]), float(eu[1]), float(eu[2])))
    else:
        rot = entity_config.get("rotation") or [1.0, 0.0, 0.0, 0.0]
        q = (float(rot[0]), float(rot[1]), float(rot[2]), float(rot[3]))
    return wp.transform(p, wp.quat(q[1], q[2], q[3], q[0]))


def _read_body_pos_quat_wxyz(
    state: Any, body_index: int
) -> Tuple[List[float], List[float]]:
    """Read world position and quaternion [w,x,y,z] from Newton state.body_q."""
    import warp as wp

    bq = state.body_q
    if bq is None or body_index < 0:
        return [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]
    row = bq.numpy()[body_index]
    tf = wp.transform(*[float(x) for x in row])
    p = tf.p
    qq = tf.q
    pos = [float(p[0]), float(p[1]), float(p[2])]
    quat = [float(qq[3]), float(qq[0]), float(qq[1]), float(qq[2])]
    return pos, quat


class NewtonBackendBody:
    """
    Per-entity handle stored on Unisis NewtonEntity.backend_entity.
    After build: tied to NewtonScene and body index range in the merged model.
    """

    def __init__(
        self,
        idx: int,
        entity_id: str,
        entity_type: str,
        config: Dict[str, Any],
    ):
        self.idx = idx
        self.entity_id = entity_id
        self.type = entity_type
        self.entity_type = entity_type
        self.config = config
        self.gravity_compensation_factor = 0.0
        if entity_type in {"mjcf", "urdf"}:
            factor = _parse_entity_gravity_compensation(config)
            if factor is not None:
                self.gravity_compensation_factor = factor
        self.uid = str(uuid.uuid4())
        self._scene: Any = None
        # Weak reference set by the public entity wrapper; avoids a scene cycle.
        self._control_mode_owner: Any = None
        self.body_start = 0
        self.body_end = 0
        self.is_static_plane = False
        self._link_names: List[str] = []
        self._link_local_indices: List[int] = []
        # Original URDF frames retained when fixed bodies are merged for XPBD.
        self._link_body_indices: List[int] = []
        self._link_body_transforms: List[Any] = []
        # Joint span in merged ModelBuilder / Model (half-open [start, end)); only used for urdf/mjcf.
        self.joint_index_start = 0
        self.joint_index_end = 0
        self.expose_joints = False
        # Filled in NewtonScene._finalize_entity_joint_metadata after finalize().
        self._global_dof_indices: List[int] = []
        self._global_q_coord_indices: List[int] = []
        self._global_target_q_indices: List[int] = []
        self._joint_name_per_dof: List[str] = []
        # Kinematic single-body (e.g. gravity_compensation box): free joint coords in joint_q (7: pos + quat xyzw).
        self.kinematic_joint_q_start = -1
        self.is_kinematic_primitive = False
        # All model joint_q coordinate indices belonging to this entity (for IK / merging scenes).
        self._entity_joint_coord_indices: List[int] = []

    def bind_scene(self, scene: Any) -> None:
        self._scene = scene

    def _root_body_index(self) -> int:
        if self.is_static_plane or self.body_start >= self.body_end:
            return -1
        return self.body_start

    def get_pos(self) -> np.ndarray:
        if self._scene is None:
            return np.zeros(3, dtype=np.float64)
        if self.is_static_plane:
            pos = self.config.get("position") or [0.0, 0.0, 0.0]
            return np.array(pos[:3], dtype=np.float64)
        bi = self._root_body_index()
        if bi < 0:
            return np.zeros(3, dtype=np.float64)
        p, _ = _read_body_pos_quat_wxyz(self._scene.state_0, bi)
        return np.array(p, dtype=np.float64)

    def get_quat(self) -> np.ndarray:
        if self._scene is None:
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        if self.is_static_plane:
            if self.config.get("euler") is not None:
                eu = self.config["euler"]
                q = _euler_degrees_to_quat_wxyz(
                    (float(eu[0]), float(eu[1]), float(eu[2]))
                )
            else:
                rot = self.config.get("rotation") or [1.0, 0.0, 0.0, 0.0]
                q = (float(rot[0]), float(rot[1]), float(rot[2]), float(rot[3]))
            return np.array(q, dtype=np.float64)
        bi = self._root_body_index()
        if bi < 0:
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        _, quat = _read_body_pos_quat_wxyz(self._scene.state_0, bi)
        return np.array(quat, dtype=np.float64)

    def get_link_world_pose(self, link_local: int) -> Tuple[List[float], List[float]]:
        """link_local: -1 = robot base (first body in range), 0.. = following bodies."""
        if self._scene is None:
            return [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]
        if self.is_static_plane:
            return self.get_pos().tolist(), self.get_quat().tolist()
        if self.body_start >= self.body_end:
            return [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]
        if self._link_body_indices:
            import warp as wp

            i = link_local + 1
            bi = self._link_body_indices[i]
            pose = wp.transform(*self._scene.state_0.body_q.numpy()[bi])
            pose = pose * self._link_body_transforms[i]
            xyz = list(wp.transform_get_translation(pose))
            q = list(wp.transform_get_rotation(pose))
            return xyz, [q[3], q[0], q[1], q[2]]
        if link_local < 0:
            bi = self.body_start
        else:
            bi = self.body_start + link_local + 1
        bi = max(self.body_start, min(int(bi), self.body_end - 1))
        return _read_body_pos_quat_wxyz(self._scene.state_0, bi)

    def apply_kinematic_pose_from_unisis(
        self,
        position: Optional[List[float]] = None,
        rotation_wxyz: Optional[List[float]] = None,
    ) -> None:
        """Drive free-joint coordinates from Unisis pose (quaternion w,x,y,z)."""
        if position is None and rotation_wxyz is None:
            return
        if (
            self._scene is None
            or self._scene.model is None
            or self.kinematic_joint_q_start < 0
        ):
            return
        scene = self._scene
        q0 = self.kinematic_joint_q_start
        bi = self.body_start
        if scene.state_0 is not None and scene.state_0.body_q is not None:
            cur = scene.state_0.body_q.numpy()[bi]
        else:
            cur = scene.model.joint_q.numpy()[q0 : q0 + 7]
        pose = [float(v) for v in cur[:7]]
        if position is not None:
            pose[:3] = [float(position[0]), float(position[1]), float(position[2])]
        if rotation_wxyz is not None:
            w, x, y, z = rotation_wxyz
            pose[3:7] = [float(x), float(y), float(z), float(w)]
        # Update this target without recomputing unrelated joint poses.
        for owner in (scene.model, scene.state_0, scene.state_1):
            if owner is None:
                continue
            jq = owner.joint_q.numpy()
            jq[q0 : q0 + 7] = pose
            owner.joint_q.assign(jq)
        for state in (scene.state_0, scene.state_1):
            if state is None:
                continue
            body_q = state.body_q.numpy()
            body_q[bi] = pose
            state.body_q.assign(body_q)
            body_qd = state.body_qd.numpy()
            body_qd[bi] = 0.0
            state.body_qd.assign(body_qd)
        scene.notify_state_changed()
