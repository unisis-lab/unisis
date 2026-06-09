"""
Genesis MouseInteractionPlugin spring-drag physics (Unity -> Unisis -> Genesis).

Ported from genesis.vis.viewer_plugins.plugins.mouse_interaction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

MIN_PICKABLE_MASS = 1e-3
# Guardrails against constraint NaN from oversized spring impulses (Unity drag).
MAX_CONTROL_STEP_DISTANCE = 0.25
MAX_SPRING_POS_ERR = 0.35
MAX_IMPULSE_PER_AXIS = 2.5
MAX_FORCE_PER_LINK = 8_000.0


@dataclass
class SpringDragSession:
    """Active spring-drag session for one rigid link."""

    entity_idx: int
    link_idx_local: int
    held_point_local: np.ndarray
    surface_normal: np.ndarray
    plane_rotation_angle: float = 0.0
    prev_anchor_genesis: np.ndarray | None = None
    control_point_genesis: np.ndarray | None = None
    spring_const: float = 1000.0
    env_offset: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )

    def clear(self) -> None:
        self.control_point_genesis = None
        self.prev_anchor_genesis = None


def _tensor_to_array(t: Any) -> np.ndarray:
    import genesis as gs
    from genesis.utils.misc import tensor_to_array

    return np.asarray(tensor_to_array(t), dtype=gs.np_float)


def _resolve_link(entity: Any, link_idx_local: int) -> Any | None:
    links = getattr(entity, "links", None)
    if not links:
        return None
    if 0 <= link_idx_local < len(links):
        return links[link_idx_local]
    return links[0]


def _is_genesis_rigid_scene(scene: Any) -> bool:
    return (
        scene is not None
        and hasattr(scene, "sim")
        and hasattr(scene.sim, "rigid_solver")
    )


def begin_spring_drag_session(
    entity: Any,
    scene: Any,
    *,
    link_idx_local: int,
    hit_point_genesis: np.ndarray,
    surface_normal_genesis: np.ndarray,
    spring_const: float,
    envs_idx: int | None = None,
) -> SpringDragSession | None:
    """Create session after Unity pick (Genesis world / env-local hit)."""
    import genesis as gs
    import genesis.utils.geom as gu

    link = _resolve_link(entity, link_idx_local)
    if link is None:
        return None

    if bool(getattr(link, "is_fixed", False)):
        return None

    mass = float(link.get_mass())
    if mass < MIN_PICKABLE_MASS:
        gs.logger.warning(
            f"Link '{getattr(link, 'name', link)}' mass {mass:.2e} too small for spring drag."
        )
        return None

    hit = np.asarray(hit_point_genesis, dtype=gs.np_float).reshape(3)
    normal = np.asarray(surface_normal_genesis, dtype=gs.np_float).reshape(3)
    n_norm = float(np.linalg.norm(normal))
    if n_norm < gs.EPS:
        return None
    normal = normal / n_norm

    env_offset = np.zeros(3, dtype=gs.np_float)
    if hasattr(scene, "envs_offset") and envs_idx is not None:
        env_offset = scene.envs_offset[envs_idx].astype(gs.np_float, copy=False)

    link_pos = _tensor_to_array(link.get_pos(envs_idx=envs_idx).squeeze(0))
    link_quat = _tensor_to_array(link.get_quat(envs_idx=envs_idx).squeeze(0))
    hit_env_local = hit - env_offset
    held_local = gu.inv_transform_by_trans_quat(hit_env_local, link_pos, link_quat)

    return SpringDragSession(
        entity_idx=int(getattr(entity, "idx", -1)),
        link_idx_local=link_idx_local,
        held_point_local=held_local,
        surface_normal=normal,
        prev_anchor_genesis=hit.copy(),
        spring_const=float(spring_const),
        env_offset=env_offset,
    )


def _clamp_control_point_step(
    session: SpringDragSession, control: np.ndarray
) -> np.ndarray:
    prev = session.control_point_genesis
    if prev is None:
        return control
    delta = control - prev
    dist = float(np.linalg.norm(delta))
    if dist <= MAX_CONTROL_STEP_DISTANCE or dist < 1e-12:
        return control
    return prev + delta * (MAX_CONTROL_STEP_DISTANCE / dist)


def _clamp_pos_error(pos_err_v: np.ndarray) -> np.ndarray:
    err = np.asarray(pos_err_v, dtype=np.float64).reshape(3)
    dist = float(np.linalg.norm(err))
    if dist <= MAX_SPRING_POS_ERR or dist < 1e-12:
        return err
    return err * (MAX_SPRING_POS_ERR / dist)


def apply_spring_drag_force(
    link: Any,
    session: SpringDragSession,
    control_point_genesis: np.ndarray,
    dt: float,
    *,
    envs_idx: int | None = None,
) -> bool:
    """Apply one spring-damper step (Genesis rigid solver)."""
    import genesis as gs
    import genesis.utils.geom as gu

    if dt <= 0.0 or not np.isfinite(dt):
        return False

    control = np.asarray(control_point_genesis, dtype=gs.np_float).reshape(3)
    if not np.isfinite(control).all():
        return False
    control = _clamp_control_point_step(session, control)

    link_pos = _tensor_to_array(link.get_pos(envs_idx=envs_idx).squeeze(0))
    link_quat = _tensor_to_array(link.get_quat(envs_idx=envs_idx).squeeze(0))
    lin_vel = _tensor_to_array(link.get_vel(envs_idx=envs_idx).squeeze(0))
    ang_vel = _tensor_to_array(link.get_ang(envs_idx=envs_idx).squeeze(0))
    if not (
        np.isfinite(link_pos).all()
        and np.isfinite(link_quat).all()
        and np.isfinite(lin_vel).all()
        and np.isfinite(ang_vel).all()
    ):
        return False

    held_point_env_local = gu.transform_by_trans_quat(
        session.held_point_local, link_pos, link_quat
    )
    control_point_env_local = control - session.env_offset

    inertial_pos = _tensor_to_array(link.inertial_pos)
    inertial_quat = _tensor_to_array(link.inertial_quat)
    world_principal_quat = gu.transform_quat_by_quat(inertial_quat, link_quat)

    arm_in_principal = gu.inv_transform_by_trans_quat(
        session.held_point_local, inertial_pos, inertial_quat
    )
    arm_in_world = gu.transform_by_quat(arm_in_principal, world_principal_quat)

    R_world = gu.quat_to_R(world_principal_quat)
    inertia_world = R_world @ link.inertial_i @ R_world.T
    if not np.isfinite(inertia_world).all():
        return False
    try:
        inv_inertia_world = np.linalg.inv(inertia_world)
    except np.linalg.LinAlgError:
        return False
    if not np.isfinite(inv_inertia_world).all():
        return False

    pos_err_v = _clamp_pos_error(control_point_env_local - held_point_env_local)
    inv_mass = 1.0 / float(link.get_mass())

    total_impulse = np.zeros(3, dtype=gs.np_float)
    total_torque_impulse = np.zeros(3, dtype=gs.np_float)
    k = float(session.spring_const)

    for i in range(3):
        body_point_vel = lin_vel + np.cross(ang_vel, arm_in_world)
        vel_err_v = -body_point_vel

        direction = np.zeros(3, dtype=gs.np_float)
        direction[i % 3] = 1.0

        pos_err = float(np.dot(direction, pos_err_v))
        vel_err = float(np.dot(direction, vel_err_v))

        arm_x_dir = np.cross(arm_in_world, direction)
        rot_mass = float(np.dot(arm_x_dir, inv_inertia_world @ arm_x_dir))
        virtual_mass = 1.0 / (inv_mass + rot_mass + gs.EPS)

        damping_coeff = 2.0 * np.sqrt(k * virtual_mass)
        impulse = (k * pos_err + damping_coeff * vel_err) * dt
        impulse = float(np.clip(impulse, -MAX_IMPULSE_PER_AXIS, MAX_IMPULSE_PER_AXIS))

        lin_vel = lin_vel + direction * impulse * inv_mass
        ang_vel = ang_vel + inv_inertia_world @ (arm_x_dir * impulse)

        total_impulse[i % 3] += impulse
        total_torque_impulse += arm_x_dir * impulse

    if not (
        np.isfinite(total_impulse).all() and np.isfinite(total_torque_impulse).all()
    ):
        return False

    force = total_impulse / dt
    torque = total_torque_impulse / dt
    force_mag = float(np.linalg.norm(force))
    if force_mag > MAX_FORCE_PER_LINK:
        scale = MAX_FORCE_PER_LINK / force_mag
        force *= scale
        torque *= scale

    link.solver.apply_links_external_force(
        force,
        (link.idx,),
        envs_idx=envs_idx,
        ref="link_com",
        local=False,
    )
    link.solver.apply_links_external_torque(
        torque,
        (link.idx,),
        envs_idx=envs_idx,
        ref="link_com",
        local=False,
    )
    session.control_point_genesis = control.copy()
    return True
