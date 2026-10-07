"""
Newton (Warp / MuJoCo-Warp) backend: ModelBuilder + solver loop behind a Genesis-like scene API.
"""

from __future__ import annotations

import math
import os
import time
import uuid
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from unisis.engine.base_engine import BaseEngine
from unisis.engine.config import Device


class NewtonNoopEntityCameraSensor:
    """
    Placeholder handle when entity-attached cameras are not implemented on Newton.
    Unisis still stores a normal handle; get_sensor_output returns rgb/depth None.
    """

    unisis_noop_sensor: bool = True


def _euler_degrees_to_quat_wxyz(
    euler: Tuple[float, float, float],
) -> Tuple[float, float, float, float]:
    """Intrinsic XYZ Euler in degrees -> quaternion [w, x, y, z]."""
    rx, ry, rz = [math.radians(float(x)) for x in euler]
    cx, sx = math.cos(rx * 0.5), math.sin(rx * 0.5)
    cy, sy = math.cos(ry * 0.5), math.sin(ry * 0.5)
    cz, sz = math.cos(rz * 0.5), math.sin(rz * 0.5)
    w = cz * cy * cx + sz * sy * sx
    x = cz * cy * sx - sz * sy * cx
    y = sz * cy * sx + cz * sy * cx
    z = sz * cy * cx - cz * sy * sx
    return (w, x, y, z)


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


def _newton_shape_cfg(newton_mod: Any, collision: bool) -> Any:
    cfg = newton_mod.ModelBuilder.ShapeConfig()
    if not collision:
        cfg.has_shape_collision = False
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
        self.uid = str(uuid.uuid4())
        self._scene: Optional[NewtonScene] = None
        self.body_start = 0
        self.body_end = 0
        self.is_static_plane = False
        self._link_names: List[str] = []
        self._link_local_indices: List[int] = []
        # Joint span in merged ModelBuilder / Model (half-open [start, end)); only used for urdf/mjcf.
        self.joint_index_start = 0
        self.joint_index_end = 0
        self.expose_joints = False
        # Filled in NewtonScene._finalize_entity_joint_metadata after finalize().
        self._global_dof_indices: List[int] = []
        self._global_q_coord_indices: List[int] = []
        self._joint_name_per_dof: List[str] = []
        # Kinematic single-body (e.g. gravity_compensation box): free joint coords in joint_q (7: pos + quat xyzw).
        self.kinematic_joint_q_start = -1
        self.is_kinematic_primitive = False
        # All model joint_q coordinate indices belonging to this entity (for IK / merging scenes).
        self._entity_joint_coord_indices: List[int] = []

    def bind_scene(self, scene: NewtonScene) -> None:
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
        if link_local < 0:
            bi = self.body_start
        else:
            bi = self.body_start + link_local + 1
        bi = max(self.body_start, min(int(bi), self.body_end - 1))
        return _read_body_pos_quat_wxyz(self._scene.state_0, bi)

    def apply_kinematic_pose_from_unisis(
        self, position: List[float], rotation_wxyz: List[float]
    ) -> None:
        """Drive kinematic free-joint coordinates from Unisis pose (quaternion w,x,y,z)."""
        import newton

        if (
            self._scene is None
            or self._scene.model is None
            or self.kinematic_joint_q_start < 0
        ):
            return
        m = self._scene.model
        q0 = self.kinematic_joint_q_start
        px, py, pz = [float(x) for x in position[:3]]
        w, x, y, z = [float(x) for x in rotation_wxyz[:4]]
        jq = m.joint_q.numpy()
        jq[q0 : q0 + 3] = (px, py, pz)
        # Free joint stores orientation quaternion in joint_q as (x, y, z, w).
        jq[q0 + 3 : q0 + 7] = (x, y, z, w)
        m.joint_q.assign(jq)
        newton.eval_fk(m, m.joint_q, m.joint_qd, self._scene.state_0)
        if self._scene.state_1 is not None:
            newton.eval_fk(m, m.joint_q, m.joint_qd, self._scene.state_1)


class NewtonScene:
    """
    Facade: SceneManager calls create_scene -> adds entities -> build -> step.
    """

    def __init__(
        self,
        *,
        device: Optional[str],
        dt: float,
        gravity: Tuple[float, float, float],
        substeps: int,
        show_viewer: bool,
        xpbd_iterations: int = 8,
        nan_recovery: str = "restore",
        newton_solver: str = "auto",
        mujoco_njmax: int = 1000,
        mujoco_nconmax: int = 50000,
        mujoco_use_cpu: bool = False,
    ):
        import newton
        import warp as wp

        if device:
            wp.set_device(device)
        self._device_str = device
        self.dt = float(dt)
        self.gravity = (float(gravity[0]), float(gravity[1]), float(gravity[2]))
        self.substeps = max(1, int(substeps))
        self.show_viewer = bool(show_viewer)
        self.xpbd_iterations = max(1, int(xpbd_iterations))
        self.nan_recovery = str(nan_recovery or "restore").lower()
        self.newton_solver = str(newton_solver or "auto").lower()
        self.mujoco_njmax = max(1, int(mujoco_njmax))
        self.mujoco_nconmax = max(1, int(mujoco_nconmax))
        self.mujoco_use_cpu = bool(mujoco_use_cpu)

        # ModelBuilder defaults rigid_gap=0.1 m — fine for large characters, wrong for tabletop
        # manipulation (e.g. 4 cm cube + gripper): contacts feel like no touch / infinite slip.
        # Default to 1 mm here; restore upstream behavior with UNISIS_NEWTON_RIGID_GAP=0.1
        self.builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        _rg = os.environ.get("UNISIS_NEWTON_RIGID_GAP", "").strip()
        self.builder.rigid_gap = float(_rg) if _rg else 0.001
        # ModelBuilder.gravity is a scalar [m/s^2] along up_axis (default +Z); Unisis uses Z-up (0,0,-9.81).
        self.builder.gravity = float(self.gravity[2])
        self.entity_refs: List[NewtonBackendBody] = []
        self._entity_configs: List[dict] = []
        self._mjcf_attrs_registered = False

        self.model = None
        self.solver = None
        self.state_0 = None
        self.state_1 = None
        self.control = None
        self.contacts = None
        self._built = False
        self.cur_step_global = 0
        self.sim_time = 0.0
        self._use_mujoco_solver = False
        self._mujoco_step_contacts = False
        self._joint_q_snapshot: Optional[np.ndarray] = None
        self._joint_qd_snapshot: Optional[np.ndarray] = None
        self._viewer: Any = None
        self._scene_cameras: List[Any] = []
        # Unity ForceHandler: world-frame linear forces (N) keyed by global body index; applied after
        # clear_forces() each substep, cleared at end of step() and on restore_initial_joints.
        self._pending_body_forces: Dict[int, np.ndarray] = {}

    def queue_external_body_force(self, body_idx: int, f_world: np.ndarray) -> None:
        """Accumulate external linear force (SI N, world frame) on a rigid body for the current frame."""
        if body_idx < 0:
            return
        f = np.asarray(f_world, dtype=np.float64).reshape(3)
        if body_idx not in self._pending_body_forces:
            self._pending_body_forces[body_idx] = f.copy()
        else:
            self._pending_body_forces[body_idx] = (
                self._pending_body_forces[body_idx] + f
            )

    def _apply_pending_external_forces_to_state(self) -> None:
        if not self._pending_body_forces or self.state_0 is None:
            return
        try:
            bf = self.state_0.body_f.numpy().copy()
        except Exception:
            return
        for bi, f in self._pending_body_forces.items():
            if bi < 0 or bi >= bf.shape[0]:
                continue
            bf[bi, 0] += float(f[0])
            bf[bi, 1] += float(f[1])
            bf[bi, 2] += float(f[2])
        try:
            self.state_0.body_f.assign(bf)
        except Exception:
            pass

    def _clear_pending_external_forces_after_frame(self) -> None:
        self._pending_body_forces.clear()

    def sync_state_from_model(self) -> None:
        """Copy ``model.joint_q`` / ``joint_qd`` into integration state buffers.

        ``SolverMuJoCo`` advances ``state_0`` / ``state_1``; they are separate from
        ``model.joint_q``. Code that assigns only ``model.joint_q`` (e.g. YAML
        initial pose after :meth:`build`) must call this before :func:`newton.eval_fk`
        or policy observations that read ``state_0.joint_q``.
        """
        import warp as wp

        m = self.model
        if m is None:
            return
        for st in (self.state_0, self.state_1):
            if st is None:
                continue
            if st.joint_q is not None and m.joint_q is not None:
                wp.copy(st.joint_q, m.joint_q)
            if st.joint_qd is not None and m.joint_qd is not None:
                wp.copy(st.joint_qd, m.joint_qd)

    def sync_integrated_state_to_model(self) -> None:
        """Copy integrated ``state_0`` joint arrays back to ``model`` (optional).

        Upstream ``example_robot_policy.Example.simulate`` does **not** copy integrated
        state back to ``model``; physics and observations use ``state_0`` only. Unisis
        defaults to the same (set ``UNISIS_NEWTON_SYNC_STATE_TO_MODEL=1`` to mirror old
        behavior if something reads ``model.joint_q`` during the step).

        ``SolverMuJoCo`` writes new generalized coordinates into ``state_0``; ``model.*``
        joint buffers are not automatically updated.
        """
        import warp as wp

        m = self.model
        s = self.state_0
        if m is None or s is None:
            return
        if s.joint_q is not None and m.joint_q is not None:
            wp.copy(m.joint_q, s.joint_q)
        if s.joint_qd is not None and m.joint_qd is not None:
            wp.copy(m.joint_qd, s.joint_qd)

    def _viewer_pump_events_only(self) -> None:
        """pyglet/OS event processing without a full GL frame (cheap)."""
        v = self._viewer
        if v is None or not self.show_viewer:
            return
        try:
            if hasattr(v, "is_running") and not v.is_running():
                return
            rend = getattr(v, "renderer", None)
            if rend is not None:
                rend.update()
        except Exception:
            pass

    def _viewer_redraw_should_throttle(self) -> bool:
        """
        Full ViewerGL log_state+render on CPU is very heavy; without throttling the UI thread
        can go seconds without dispatch_events() during collide+solve and the window freezes.

        UNISIS_NEWTON_VIEWER_THROTTLE: unset = auto (throttle on CPU only), 0=off, 1=on.
        """
        raw = os.environ.get("UNISIS_NEWTON_VIEWER_THROTTLE", "").strip().lower()
        if raw in ("0", "false", "no", "off"):
            return False
        if raw in ("1", "true", "yes", "on"):
            return True
        ds = (self._device_str or "").lower()
        return ds == "cpu" or ds.startswith("cpu")

    @property
    def entities(self) -> List[NewtonBackendBody]:
        """Alias for Unity/command code that expects ``scene.entities`` (Genesis)."""
        return self.entity_refs

    def add_entity_record(self, cfg: dict, be: NewtonBackendBody) -> None:
        self._entity_configs.append(dict(cfg))
        self.entity_refs.append(be)

    def build(self, **kwargs: Any) -> None:
        if self._built:
            return
        import newton

        # MJCF and USD (Isaac-style articulations) use SolverMuJoCo. Primitive/mesh
        # scenes default to XPBD, but examples can opt into SolverMuJoCo to match raw Newton.
        has_mjcf = any(c.get("type") == "mjcf" for c in self._entity_configs)
        has_usd = any(c.get("type") == "usd" for c in self._entity_configs)
        has_non_mjcf = any(c.get("type") != "mjcf" for c in self._entity_configs)
        force_mujoco = self.newton_solver in ("mujoco", "solver_mujoco")
        if has_mjcf and has_non_mjcf:
            raise ValueError(
                "Newton backend: mixing MJCF with other entity types in one scene is not supported "
                "(MJCF -> MuJoCo solver; other entities -> XPBD). Use URDF for robots alongside "
                "plane/box, or an MJCF-only scene."
            )
        if has_mjcf and has_usd:
            raise ValueError(
                "Newton backend: mixing MJCF with USD in one scene is not supported."
            )

        has_plane_entity = any(c.get("type") == "plane" for c in self._entity_configs)
        if has_mjcf:
            self.builder.add_ground_plane()
        elif not has_plane_entity:
            self.builder.add_ground_plane()

        self._use_mujoco_solver = bool(has_mjcf or has_usd or force_mujoco)
        if self._use_mujoco_solver:
            self.model = self.builder.finalize()
            self.model.set_gravity(
                (float(self.gravity[0]), float(self.gravity[1]), float(self.gravity[2]))
            )
            self._recreate_mujoco_solver_and_contacts()
        else:
            self.model = self.builder.finalize()
            self.solver = newton.solvers.SolverXPBD(
                self.model, iterations=self.xpbd_iterations
            )
            self.contacts = self.model.contacts()

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        self.sync_state_from_model()
        # Match example_robot_policy.Example.__init__: viewer.set_model before eval_fk (lines 268–273).
        self._init_newton_viewer()
        newton.eval_fk(
            self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0
        )
        if self.show_viewer and self._viewer is not None:
            self._viewer_present(0.0)

        for be in self.entity_refs:
            be.bind_scene(self)
        self._bind_body_labels()
        self._finalize_entity_joint_metadata()

        self._snapshot_initial_joints()
        self._built = True

    def _recreate_mujoco_solver_and_contacts(self) -> None:
        """Construct :class:`~newton.solvers.SolverMuJoCo` and contact buffers for the current ``model``.

        Call from :meth:`build` and from :meth:`notify_model_joints_finalized` after ``model.joint_q``
        has been overwritten (e.g. RL yaml pose); the MuJoCo solver captures the articulation at
        construction time and must be rebuilt to match upstream examples that bake joints before
        :meth:`~newton.ModelBuilder.finalize`.
        """
        import newton

        has_mjcf = any(c.get("type") == "mjcf" for c in self._entity_configs)
        has_usd = any(c.get("type") == "usd" for c in self._entity_configs)
        self._mujoco_step_contacts = False
        if has_usd:
            self.solver = newton.solvers.SolverMuJoCo(
                self.model,
                use_mujoco_cpu=False,
                solver="newton",
                nconmax=30,
                njmax=100,
            )
        elif has_mjcf:
            self.solver = newton.solvers.SolverMuJoCo(self.model, njmax=300, nconmax=80)
        else:
            self.solver = newton.solvers.SolverMuJoCo(
                self.model,
                solver="newton",
                njmax=self.mujoco_njmax,
                nconmax=self.mujoco_nconmax,
                use_mujoco_cpu=self.mujoco_use_cpu,
            )
            from newton._src.sim.collide import CollisionPipeline

            collision_pipeline = CollisionPipeline(
                self.model,
                broad_phase="explicit",
                rigid_contact_max=self.mujoco_nconmax,
            )
            self.contacts = self.model.contacts(collision_pipeline=collision_pipeline)
            self._mujoco_step_contacts = True
            return
        self.contacts = newton.Contacts(self.solver.get_max_contact_count(), 0)

    def _init_newton_viewer(self) -> None:
        """OpenGL window via Newton's ViewerGL when create_scene(show_viewer=True)."""
        if not self.show_viewer or self.model is None or self.state_0 is None:
            return
        try:
            from newton.viewer import ViewerGL

            # Match newton.examples.init + Example: GL viewer, then Example sets vsync True.
            self._viewer = ViewerGL(headless=False)
            self._viewer.set_model(self.model)
            self._viewer.vsync = True
            # First full frame after eval_fk in build() — same as official (no draw before FK).
        except Exception as e:
            self._viewer = None
            warnings.warn(
                f"Newton backend: failed to open OpenGL viewer ({e}); continuing headless.",
                UserWarning,
                stacklevel=2,
            )

    def notify_model_joints_finalized(self) -> None:
        """Call after ``model.joint_q`` matches the training pose (e.g. yaml applied post-:meth:`build`).

        In ``newton.examples.robot.example_robot_policy.Example``, joint coordinates are set on the
        :class:`~newton.ModelBuilder` **before** :meth:`~newton.ModelBuilder.finalize`. Unisis loads
        USD, finalizes, then overwrites ``model.joint_q`` from yaml — :class:`~newton.solvers.SolverMuJoCo`
        must be **reconstructed** so its internal MuJoCo state matches the final articulation; otherwise
        the first :meth:`~newton.solvers.SolverMuJoCo.step` diverges from the official example despite
        identical ``joint_q``/control tensors. Invoke this **after** :meth:`sync_state_from_model`
        and **before** the first post-yaml :func:`newton.eval_fk`. Refreshes the OpenGL viewer if open.
        """
        if not self._built or self.model is None or not self._use_mujoco_solver:
            return
        try:
            self._recreate_mujoco_solver_and_contacts()
            if self._viewer is not None:
                self._viewer.set_model(self.model)
        except Exception:
            pass

    def _viewer_present(self, sim_time: float) -> None:
        v = self._viewer
        if v is None or self.state_0 is None:
            return
        try:
            if not v.is_running():
                return

            bq = self.state_0.body_q
            if bq is not None:
                bqn = bq.numpy()
                if not np.isfinite(bqn).all():
                    if not getattr(self, "_viewer_nan_warned", False):
                        warnings.warn(
                            "Newton viewer: body poses contain NaN/Inf; skipping draw. "
                            "Physics has likely diverged ( stiff contacts / RL actions in XPBD).",
                            UserWarning,
                            stacklevel=2,
                        )
                        self._viewer_nan_warned = True
                    self._viewer_pump_events_only()
                    return

            # When throttling: pump already ran inside the step loop; skip expensive redraw until period elapses.
            if self._viewer_redraw_should_throttle():
                try:
                    hz = float(os.environ.get("UNISIS_NEWTON_VIEWER_MAX_HZ", "20"))
                except ValueError:
                    hz = 20.0
                period = 1.0 / max(4.0, min(hz, 120.0))
                last = getattr(self, "_viewer_last_full_frame_t", 0.0)
                now = time.monotonic()
                if now - last < period:
                    self._viewer_pump_events_only()
                    return
                self._viewer_last_full_frame_t = now

            v.begin_frame(float(sim_time))
            v.log_state(self.state_0)
            # Match Example.render: contact debug draw (MuJoCo scenes have solver-filled contacts).
            if self.contacts is not None and self._use_mujoco_solver:
                try:
                    v.log_contacts(self.contacts, self.state_0)
                except Exception:
                    pass
            v.end_frame()
        except Exception:
            pass

    def _finalize_entity_joint_metadata(self) -> None:
        if self.model is None:
            return
        m = self.model
        labels = list(m.joint_label)
        jq_start = m.joint_q_start.numpy()
        jqd_start = m.joint_qd_start.numpy()
        n_j = int(m.joint_count)
        for be in self.entity_refs:
            be._global_dof_indices = []
            be._global_q_coord_indices = []
            be._joint_name_per_dof = []
            be._entity_joint_coord_indices = []
            if be.is_static_plane:
                continue
            j0, j1 = be.joint_index_start, be.joint_index_end
            if j0 < 0 or j1 <= j0:
                continue
            j1m = min(j1, n_j)
            coord_set: set[int] = set()
            for j in range(j0, j1m):
                q_a = int(jq_start[j])
                q_b = int(jq_start[j + 1]) if j + 1 < len(jq_start) else q_a
                for k in range(q_a, q_b):
                    coord_set.add(k)
            be._entity_joint_coord_indices = sorted(coord_set)
            if not be.expose_joints:
                continue
            for j in range(j0, j1m):
                d0 = int(jqd_start[j])
                d1 = int(jqd_start[j + 1]) if j + 1 < len(jqd_start) else d0
                q_a = int(jq_start[j])
                q_b = int(jq_start[j + 1]) if j + 1 < len(jq_start) else q_a
                if d1 <= d0:
                    continue
                name = labels[j] if j < len(labels) else f"joint_{j}"
                nq = q_b - q_a
                nd = d1 - d0
                if nq != nd:
                    # Skip mis-aligned entries rather than guessing (unusual joint types).
                    continue
                for k in range(nd):
                    be._global_q_coord_indices.append(q_a + k)
                    be._global_dof_indices.append(d0 + k)
                    be._joint_name_per_dof.append(name)

    def _bind_body_labels(self) -> None:
        if self.model is None:
            return
        labels = list(self.model.body_label)
        for be in self.entity_refs:
            if be.is_static_plane:
                be._link_names = ["ground"]
                be._link_local_indices = [0]
                continue
            if be.body_start >= be.body_end:
                be._link_names = []
                be._link_local_indices = []
                continue
            sl = labels[be.body_start : be.body_end]
            be._link_names = [str(x) for x in sl]
            be._link_local_indices = list(range(len(sl)))

    def _snapshot_initial_joints(self) -> None:
        jq = self.model.joint_q
        jqd = self.model.joint_qd
        if jq is not None:
            self._joint_q_snapshot = np.array(jq.numpy(), copy=True)
        if jqd is not None:
            self._joint_qd_snapshot = np.array(jqd.numpy(), copy=True)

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
        newton.eval_fk(
            self.model, self.model.joint_q, self.model.joint_qd, self.state_0
        )
        if self.state_1 is not None:
            newton.eval_fk(
                self.model, self.model.joint_q, self.model.joint_qd, self.state_1
            )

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
            # MuJoCo integrates state buffers; model.joint_q may be stale (matches official).
            # Snapshot state_0 joints so NaN restore is correct even when sync-to-model is off.
            if self._use_mujoco_solver:
                if self.state_0.joint_q is not None:
                    snap["s0_joint_q"] = np.array(
                        self.state_0.joint_q.numpy(), copy=True
                    )
                if self.state_0.joint_qd is not None:
                    snap["s0_joint_qd"] = np.array(
                        self.state_0.joint_qd.numpy(), copy=True
                    )
            else:
                if self.model.joint_q is not None:
                    snap["joint_q"] = np.array(self.model.joint_q.numpy(), copy=True)
                if self.model.joint_qd is not None:
                    snap["joint_qd"] = np.array(self.model.joint_qd.numpy(), copy=True)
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
        if self._use_mujoco_solver:
            if not self._array_is_finite(self.state_0.joint_q):
                return False
            if not self._array_is_finite(self.state_0.joint_qd):
                return False
        else:
            if not self._array_is_finite(self.model.joint_q):
                return False
            if not self._array_is_finite(self.model.joint_qd):
                return False
        if not self._array_is_finite(self.state_0.body_q):
            return False
        if not self._array_is_finite(self.state_0.body_qd):
            return False
        return True

    def _restore_runtime_state(self, snap: Optional[Dict[str, np.ndarray]]) -> None:
        import newton

        if self.model is None or self.state_0 is None:
            return
        restored = False
        if snap:
            try:
                if "s0_joint_q" in snap and self.state_0.joint_q is not None:
                    self.state_0.joint_q.assign(snap["s0_joint_q"])
                    if self.model.joint_q is not None:
                        self.model.joint_q.assign(snap["s0_joint_q"])
                    if self.state_1 is not None and self.state_1.joint_q is not None:
                        self.state_1.joint_q.assign(snap["s0_joint_q"])
                    restored = True
                if "s0_joint_qd" in snap and self.state_0.joint_qd is not None:
                    self.state_0.joint_qd.assign(snap["s0_joint_qd"])
                    if self.model.joint_qd is not None:
                        self.model.joint_qd.assign(snap["s0_joint_qd"])
                    if self.state_1 is not None and self.state_1.joint_qd is not None:
                        self.state_1.joint_qd.assign(snap["s0_joint_qd"])
                if "joint_q" in snap and self.model.joint_q is not None:
                    self.model.joint_q.assign(snap["joint_q"])
                    restored = True
                if "joint_qd" in snap and self.model.joint_qd is not None:
                    self.model.joint_qd.assign(snap["joint_qd"])
                if "state0_body_q" in snap and self.state_0.body_q is not None:
                    self.state_0.body_q.assign(snap["state0_body_q"])
                if "state0_body_qd" in snap and self.state_0.body_qd is not None:
                    self.state_0.body_qd.assign(snap["state0_body_qd"])
            except Exception:
                restored = False
        if not restored:
            # Fallback to build-time stable joint snapshot.
            self.restore_initial_joints()
        else:
            if snap is not None and "s0_joint_q" in snap:
                newton.eval_fk(
                    self.model,
                    self.state_0.joint_q,
                    self.state_0.joint_qd,
                    self.state_0,
                )
                if self.state_1 is not None:
                    newton.eval_fk(
                        self.model,
                        self.state_0.joint_q,
                        self.state_0.joint_qd,
                        self.state_1,
                    )
            else:
                newton.eval_fk(
                    self.model, self.model.joint_q, self.model.joint_qd, self.state_0
                )
                if self.state_1 is not None:
                    newton.eval_fk(
                        self.model,
                        self.model.joint_q,
                        self.model.joint_qd,
                        self.state_1,
                    )
        try:
            self.state_0.clear_forces()
        except Exception:
            pass

    def step(self, **kwargs: Any) -> None:
        """Advance simulation by ``dt`` (``substeps`` inner steps of length ``dt/substeps``).

        MuJoCo path matches ``newton.examples.robot.example_robot_policy.Example.simulate``:
        inner loop is only ``clear_forces`` → ``viewer.apply_forces`` → ``solver.step`` → swap;
        ``solver.update_contacts`` runs **once** after that loop (see upstream lines 313–329), not
        once per inner iteration.

        Pass ``present=False`` when chaining multiple :meth:`step` calls per policy frame (same as
        multiple ``simulate()`` calls per ``Example.step``) so the GL viewer does one
        ``begin_frame`` / ``log_state`` / ``end_frame`` per policy step like ``Example.render``.
        """
        import newton

        if not self._built:
            self.build()
        present = bool(kwargs.get("present", True))
        pre_step_snapshot = self._snapshot_runtime_state()
        sim_dt = self.dt / self.substeps
        for _ in range(self.substeps):
            if self._use_mujoco_solver:
                # --- Same order as Example.simulate (no extra pumps inside this block) ---
                self.state_0.clear_forces()
                self._apply_pending_external_forces_to_state()
                v = self._viewer
                if v is not None:
                    try:
                        v.apply_forces(self.state_0)
                    except Exception:
                        pass
                step_contacts = self.contacts if self._mujoco_step_contacts else None
                self.solver.step(
                    self.state_0,
                    self.state_1,
                    self.control,
                    step_contacts,
                    sim_dt,
                )
                self.state_0, self.state_1 = self.state_1, self.state_0
            else:
                self._viewer_pump_events_only()
                self.state_0.clear_forces()
                self._apply_pending_external_forces_to_state()
                if self.contacts is not None:
                    self.model.collide(self.state_0, self.contacts)
                self._viewer_pump_events_only()
                self.solver.step(
                    self.state_0, self.state_1, self.control, self.contacts, sim_dt
                )
                self._viewer_pump_events_only()
                self.state_0, self.state_1 = self.state_1, self.state_0
                if (
                    self.state_0 is not None
                    and self.state_0.joint_q is not None
                    and self.state_0.joint_qd is not None
                ):
                    try:
                        newton.eval_ik(
                            self.model,
                            self.state_0,
                            self.state_0.joint_q,
                            self.state_0.joint_qd,
                        )
                    except Exception:
                        pass
            if not self._runtime_is_finite():
                if self.nan_recovery == "raise":
                    raise RuntimeError(
                        "Newton backend detected NaN/Inf after solver step. "
                        "The scene is numerically unstable; aborting instead of "
                        "restoring a previous state."
                    )
                if not getattr(self, "_runtime_nan_warned", False):
                    warnings.warn(
                        "Newton backend: detected NaN/Inf after solver step; restoring last finite state.",
                        UserWarning,
                        stacklevel=2,
                    )
                    self._runtime_nan_warned = True
                self._restore_runtime_state(pre_step_snapshot)
                self._clear_pending_external_forces_after_frame()
                return

        self._clear_pending_external_forces_after_frame()

        if self._use_mujoco_solver and self.contacts is not None:
            self.solver.update_contacts(self.contacts, self.state_0)

        if self._use_mujoco_solver and _env_flag(
            "UNISIS_NEWTON_SYNC_STATE_TO_MODEL", default=False
        ):
            self.sync_integrated_state_to_model()

        self.cur_step_global += 1
        self.sim_time += self.dt
        if present:
            self._viewer_present(self.sim_time)
        elif self.show_viewer:
            # Keep OS window responsive when skipping full GL frame (decimation substeps).
            self._viewer_pump_events_only()

    def close(self) -> None:
        for camera in self._scene_cameras:
            camera.close()
        self._scene_cameras.clear()
        if self._viewer is not None:
            try:
                self._viewer.close()
            except Exception:
                pass
            self._viewer = None
        self.model = None
        self.solver = None
        self.state_0 = None
        self.state_1 = None
        self.control = None
        self.contacts = None
        self._built = False


class NewtonEngine(BaseEngine):
    """Newton backend for Unisis."""

    def __init__(self) -> None:
        self._initialized = False
        self._newton = None
        self._wp = None

    @property
    def name(self) -> str:
        return "newton"

    def _ensure_newton(self):
        if self._newton is None:
            import newton
            import warp as wp

            self._newton = newton
            self._wp = wp
        return self._newton, self._wp

    def initialize(self, device: Device = Device.CPU, **kwargs: Any) -> None:
        _, wp = self._ensure_newton()
        if os.environ.get("UNISIS_NEWTON_WARP_VERBOSE", "").strip().lower() not in (
            "1",
            "true",
            "yes",
            "on",
        ):
            wp.config.quiet = True
            wp.config.verbose = False
        dev = "cpu" if device == Device.CPU else None
        if dev:
            wp.set_device(dev)
        self._initialized = True

    def is_available(self) -> bool:
        try:
            self._ensure_newton()
            return True
        except Exception:
            return False

    def on_reset_scene(self, scene: Any) -> None:
        """Restore Newton joint state after Unisis reset_scene (optional hook)."""
        if isinstance(scene, NewtonScene):
            scene.restore_initial_joints()

    def create_scene(self, **kwargs: Any) -> NewtonScene:
        import warp as wp

        self._ensure_newton()
        dt = float(kwargs.get("sim_options_dt", 0.01))
        gravity = kwargs.get("sim_options_gravity", (0.0, 0.0, -9.81))
        if gravity is None:
            gravity = (0.0, 0.0, -9.81)
        substeps = int(kwargs.get("sim_options_substeps", 1))
        show_viewer = bool(kwargs.get("show_viewer", False))
        dev = kwargs.get("warp_device")
        if dev is None:
            dev = str(wp.get_device())

        xpbd_it = int(kwargs.get("rigid_options_iterations", 8))
        nan_recovery = str(kwargs.get("nan_recovery", "restore"))
        newton_solver = str(kwargs.get("newton_solver", "auto"))
        mujoco_njmax = int(kwargs.get("mujoco_njmax", 1000))
        mujoco_nconmax = int(kwargs.get("mujoco_nconmax", 50000))
        mujoco_use_cpu = bool(kwargs.get("mujoco_use_cpu", False))

        return NewtonScene(
            device=dev,
            dt=dt,
            gravity=tuple(gravity),
            substeps=substeps,
            show_viewer=show_viewer,
            xpbd_iterations=xpbd_it,
            nan_recovery=nan_recovery,
            newton_solver=newton_solver,
            mujoco_njmax=mujoco_njmax,
            mujoco_nconmax=mujoco_nconmax,
            mujoco_use_cpu=mujoco_use_cpu,
        )

    def create_entity(
        self, scene: NewtonScene, entity_config: dict, set_pose: bool = True
    ) -> NewtonBackendBody:
        newton, _ = self._ensure_newton()
        if not isinstance(scene, NewtonScene):
            raise TypeError("NewtonEngine requires NewtonScene from create_scene")

        et = entity_config.get("type", "box")
        idx = len(scene.entity_refs)
        eid = str(entity_config.get("id", f"entity_{idx}"))
        be = NewtonBackendBody(
            idx=idx, entity_id=eid, entity_type=et, config=dict(entity_config)
        )

        b = scene.builder
        start_b = b.body_count
        j0 = b.joint_count
        collide = _entity_collision_enabled(entity_config)
        shape_cfg = _newton_shape_cfg(newton, collide)
        grav_comp = entity_config.get("gravity_compensation")
        is_kinematic = grav_comp is not None and bool(grav_comp)

        if et == "plane":
            xf = _pose_from_entity_config(entity_config)
            b.add_shape_plane(xform=xf, body=-1, width=0.0, length=0.0)
            be.is_static_plane = True
            be.body_start = start_b
            be.body_end = start_b
        elif et == "box":
            size = entity_config.get("size", [1.0, 1.0, 1.0])
            hx, hy, hz = (
                float(size[0]) * 0.5,
                float(size[1]) * 0.5,
                float(size[2]) * 0.5,
            )
            rho = float(
                entity_config.get("density") or entity_config.get("rho") or 300.0
            )
            mass = rho * (2 * hx) * (2 * hy) * (2 * hz)
            link = b.add_body(
                xform=_pose_from_entity_config(entity_config),
                mass=mass,
                label=f"box_{eid}",
                is_kinematic=is_kinematic,
            )
            b.add_shape_box(link, hx=hx, hy=hy, hz=hz, cfg=shape_cfg)
            if is_kinematic:
                be.is_kinematic_primitive = True
                jf = b.joint_count - 1
                be.kinematic_joint_q_start = int(b.joint_q_start[jf])
        elif et == "sphere":
            r = float(entity_config.get("radius", 0.5))
            rho = float(
                entity_config.get("density") or entity_config.get("rho") or 300.0
            )
            mass = rho * (4.0 / 3.0) * math.pi * (r**3)
            link = b.add_body(
                xform=_pose_from_entity_config(entity_config),
                mass=mass,
                label=f"sphere_{eid}",
                is_kinematic=is_kinematic,
            )
            b.add_shape_sphere(link, radius=r, cfg=shape_cfg)
            if is_kinematic:
                be.is_kinematic_primitive = True
                jf = b.joint_count - 1
                be.kinematic_joint_q_start = int(b.joint_q_start[jf])
        elif et == "cylinder":
            r = float(entity_config.get("radius", 0.5))
            hh = float(entity_config.get("height", 1.0)) * 0.5
            rho = float(
                entity_config.get("density") or entity_config.get("rho") or 300.0
            )
            mass = rho * math.pi * r * r * (2 * hh)
            link = b.add_body(
                xform=_pose_from_entity_config(entity_config),
                mass=mass,
                label=f"cyl_{eid}",
                is_kinematic=is_kinematic,
            )
            b.add_shape_cylinder(link, radius=r, half_height=hh, cfg=shape_cfg)
            if is_kinematic:
                be.is_kinematic_primitive = True
                jf = b.joint_count - 1
                be.kinematic_joint_q_start = int(b.joint_q_start[jf])
        elif et == "urdf":
            path = entity_config.get("file")
            if not path:
                raise ValueError("urdf entity requires 'file'")
            kwargs_u = {
                "xform": _pose_from_entity_config(entity_config),
                "enable_self_collisions": bool(
                    entity_config.get("enable_self_collisions", True)
                ),
            }
            if entity_config.get("floating") is not None:
                kwargs_u["floating"] = bool(entity_config["floating"])
            else:
                # Match PyBullet URDF default (use_fixed_base=False => floating base).
                kwargs_u["floating"] = not bool(
                    entity_config.get("use_fixed_base", False)
                )
            if entity_config.get("ignore_inertial_definitions") is not False:
                kwargs_u["ignore_inertial_definitions"] = True
            b.add_urdf(os.fspath(path), **kwargs_u)
            # Optional: convex_hull / coacd / … on mesh collision shapes (improves mesh–primitive contact).
            approx = entity_config.get("approximate_meshes")
            if approx:
                try:
                    b.approximate_meshes(str(approx), raise_on_failure=False)
                except Exception as e:
                    warnings.warn(
                        f"Newton URDF approximate_meshes({approx!r}) failed: {e}",
                        UserWarning,
                        stacklevel=2,
                    )
        elif et == "usd":
            path = entity_config.get("file")
            if not path:
                raise ValueError("usd entity requires 'file'")
            newton, _wp = self._ensure_newton()
            if not scene._mjcf_attrs_registered:
                newton.solvers.SolverMuJoCo.register_custom_attributes(b)
                scene._mjcf_attrs_registered = True
            b.default_joint_cfg = newton.ModelBuilder.JointDofConfig(
                armature=float(entity_config.get("usd_armature", 0.1)),
                limit_ke=float(entity_config.get("usd_limit_ke", 1.0e2)),
                limit_kd=float(entity_config.get("usd_limit_kd", 1.0e0)),
            )
            b.default_shape_cfg.ke = float(entity_config.get("usd_shape_ke", 5.0e4))
            b.default_shape_cfg.kd = float(entity_config.get("usd_shape_kd", 5.0e2))
            b.default_shape_cfg.kf = float(entity_config.get("usd_shape_kf", 1.0e3))
            b.default_shape_cfg.mu = float(entity_config.get("usd_mu", 0.75))
            u_kwargs = {
                "xform": _pose_from_entity_config(entity_config),
                "collapse_fixed_joints": bool(
                    entity_config.get("collapse_fixed_joints", False)
                ),
                "enable_self_collisions": bool(
                    entity_config.get("enable_self_collisions", False)
                ),
                "joint_ordering": str(entity_config.get("joint_ordering", "dfs")),
                "hide_collision_shapes": bool(
                    entity_config.get("hide_collision_shapes", True)
                ),
            }
            if "skip_mesh_approximation" in entity_config:
                u_kwargs["skip_mesh_approximation"] = bool(
                    entity_config["skip_mesh_approximation"]
                )
            b.add_usd(os.fspath(path), **u_kwargs)
            approx = entity_config.get("approximate_meshes", "convex_hull")
            if approx:
                b.approximate_meshes(str(approx))
        elif et == "mjcf":
            path = entity_config.get("file")
            if not path:
                raise ValueError("mjcf entity requires 'file'")
            if not scene._mjcf_attrs_registered:
                newton.solvers.SolverMuJoCo.register_custom_attributes(b)
                scene._mjcf_attrs_registered = True
            ignore = entity_config.get("ignore_names", ["floor", "ground"])
            b.add_mjcf(
                os.fspath(path),
                ignore_names=ignore,
                xform=_pose_from_entity_config(entity_config),
                collapse_fixed_joints=bool(
                    entity_config.get("collapse_fixed_joints", False)
                ),
            )
        elif et == "mesh":
            path = entity_config.get("file")
            if not path:
                raise ValueError("mesh entity requires 'file'")
            from newton._src.utils.mesh import load_meshes_from_file

            scale = entity_config.get("scale", [1.0, 1.0, 1.0])
            if isinstance(scale, (int, float)):
                sc = (float(scale), float(scale), float(scale))
            else:
                sc = (float(scale[0]), float(scale[1]), float(scale[2]))
            maxhull = int(entity_config.get("maxhullvert", 128))
            meshes = load_meshes_from_file(
                os.fspath(path),
                scale=np.array(sc, dtype=np.float64),
                maxhullvert=int(entity_config.get("maxhullvert", 64)),
            )
            link = b.add_body(
                xform=_pose_from_entity_config(entity_config),
                mass=1.0,
                label=f"mesh_{eid}",
                is_kinematic=is_kinematic,
            )
            surface_color = entity_config.get("surface_color")
            if isinstance(surface_color, (list, tuple)) and len(surface_color) == 3:
                try:
                    surface_color = tuple(float(c) for c in surface_color)
                except (TypeError, ValueError):
                    surface_color = None
            else:
                surface_color = None
            for m in meshes:
                if surface_color is not None:
                    m.color = surface_color
                    m.texture = None
                elif m.texture is not None and m.color is None:
                    # Trimesh packs multi-material GLBs into a texture atlas.
                    # Its absent base factor means white, not Newton's palette
                    # fallback (which would tint every material in the atlas).
                    m.color = (1.0, 1.0, 1.0)
                if (
                    isinstance(m.texture, np.ndarray)
                    and m.texture.dtype == np.uint8
                    and m.texture.ndim == 3
                    and m.texture.shape[2] == 3
                ):
                    # Newton 1.6's camera requests four texture channels even
                    # for RGB images imported from GLB (including JPEGs).
                    m.texture = np.pad(
                        m.texture, ((0, 0), (0, 0), (0, 1)), constant_values=255
                    )
                b.add_shape_mesh(link, mesh=m, cfg=shape_cfg)
            if is_kinematic:
                be.is_kinematic_primitive = True
                jf = b.joint_count - 1
                be.kinematic_joint_q_start = int(b.joint_q_start[jf])
        else:
            raise ValueError(f"Newton backend unsupported entity type: {et}")

        end_b = b.body_count
        j1 = b.joint_count
        be.body_start = start_b
        be.body_end = end_b
        be.joint_index_start = j0
        be.joint_index_end = j1
        be.expose_joints = et in ("urdf", "mjcf", "usd")
        scene.add_entity_record(entity_config, be)
        return be

    def set_entity_pose(self, entity: Any, entity_config: dict) -> None:
        if not isinstance(entity, NewtonBackendBody):
            return
        pos = entity_config.get("position")
        rot = entity_config.get("rotation")
        if pos is None or rot is None or entity.kinematic_joint_q_start < 0:
            return
        entity.apply_kinematic_pose_from_unisis(
            [float(x) for x in pos[:3]],
            [float(x) for x in rot[:4]],
        )

    def to_scene_kwargs(
        self,
        camera: Any = None,
        sim_options: Any = None,
        rigid_options: Any = None,
        show_viewer: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        out = dict(kwargs)
        out["show_viewer"] = show_viewer
        if sim_options is not None:
            out["sim_options_dt"] = getattr(sim_options, "dt", 0.01)
            g = getattr(sim_options, "gravity", None)
            if g is not None:
                out["sim_options_gravity"] = tuple(g)
            ss = getattr(sim_options, "substeps", None)
            if ss is not None:
                out["sim_options_substeps"] = ss
        # Newton XPBD: only iterations maps directly; ls_iterations / noslip_iterations /
        # constraint_timeconst / tolerance / constraint_solver are Genesis-style and ignored here.
        if rigid_options is not None:
            it = getattr(rigid_options, "iterations", None)
            if it is not None:
                out["rigid_options_iterations"] = int(it)
        return out

    def get_state_collector(self) -> Optional[Any]:
        from unisis.engine.data.collectors.state_newton import NewtonStateCollector

        return NewtonStateCollector()

    def get_mesh_collector(self, project_root: Optional[str] = None) -> Optional[Any]:
        from unisis.engine.data.collectors.mesh_newton import NewtonMeshCollector

        return NewtonMeshCollector(project_root=project_root)

    def add_entity_sensor(self, scene: Any, entity: Any, config: Dict[str, Any]) -> Any:
        sensor_type = config.get("type", "camera")
        if sensor_type == "tactile":
            raise RuntimeError(
                "Newton backend: tactile sensors are not implemented; use backend='genesis' or remove tactile from YAML."
            )
        if sensor_type == "camera":
            warnings.warn(
                "Newton backend: entity-attached cameras are not implemented; "
                "add_entity_sensor returns a no-op handle and get_sensor_output yields rgb=None, depth=None.",
                UserWarning,
                stacklevel=2,
            )
            return NewtonNoopEntityCameraSensor()
        raise RuntimeError(
            f"Newton backend: unsupported entity sensor type: {sensor_type!r}"
        )

    def get_sensor_output(
        self, scene: Any, backend_sensor: Any, config: Dict[str, Any]
    ) -> Dict[str, Any]:
        return {"rgb": None, "depth": None}

    def add_scene_camera(self, scene: Any, config: Dict[str, Any]) -> Any:
        from unisis.engine.newton_camera import NewtonSceneCamera

        camera = NewtonSceneCamera(scene, config)
        scene._scene_cameras.append(camera)
        return camera

    def get_scene_camera_output(
        self, scene: Any, backend_camera: Any, config: Dict[str, Any]
    ) -> Dict[str, Any]:
        return backend_camera.render("depth" in (config.get("output") or ("rgb",)))

    def clear_scene_residual_state(self, scene: Any) -> None:
        # Newton: no-op. Official robot_policy never calls an extra clear_forces before
        # simulate(); Unisis.step() would otherwise double-clear with NewtonScene.step.
        # Genesis uses this hook to drop stale external forces from commands.
        return
