"""
Newton (Warp / MuJoCo-Warp) backend: ModelBuilder + solver loop behind a Genesis-like scene API.
"""

from __future__ import annotations

import inspect
import logging
import math
import os
import time
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from unisis.engine.base_engine import BaseEngine, NumericalInstabilityError
from unisis.engine.config import Device
from unisis.engine.newton_body import (  # noqa: F401
    NewtonBackendBody,
    NewtonNoopEntityCameraSensor,
    _entity_collision_enabled,
    _env_flag,
    _newton_shape_cfg,
    _normalize_newton_solver,
    _parse_surface_color,
    _pose_from_entity_config,
    _read_body_pos_quat_wxyz,
)
from unisis.engine.newton_entity_builder import create_newton_entity
from unisis.engine.newton_scene_state import _NewtonSceneStateMixin

logger = logging.getLogger(__name__)


class NewtonScene(_NewtonSceneStateMixin):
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
        steel_options: Optional[Dict[str, Any]] = None,
        add_ground_plane: bool = True,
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
        self.add_ground_plane = bool(add_ground_plane)
        self.xpbd_iterations = max(1, int(xpbd_iterations))
        self.nan_recovery = str(nan_recovery or "restore").lower()
        self.newton_solver = _normalize_newton_solver(newton_solver)
        if steel_options is not None and not isinstance(steel_options, dict):
            raise TypeError("steel_options must be a dictionary")
        if steel_options is not None and self.newton_solver != "steel":
            raise ValueError("steel_options requires newton_solver='steel'")
        # Robot contacts can exceed Steel's upstream 32-row articulation default.
        # This reserves capacity; overflow still raises and callers can override it.
        self.steel_options = {
            "enable_joint_limits": True,
            "articulation_constraint_max": 256,
            **(steel_options or {}),
        }
        self._steel_solver_type = None
        if self.newton_solver == "steel":
            self._steel_solver_type = getattr(newton.solvers, "SolverSteel", None)
            if self._steel_solver_type is None:
                raise RuntimeError("Installed Newton does not provide SolverSteel")
            parameters = inspect.signature(self._steel_solver_type).parameters
            allowed = {name for name, parameter in parameters.items() if parameter.kind is inspect.Parameter.KEYWORD_ONLY}
            unknown = set(self.steel_options) - allowed
            if unknown:
                raise ValueError(f"Unknown Steel options: {sorted(map(str, unknown))}")
        self.mujoco_njmax = max(1, int(mujoco_njmax))
        self.mujoco_nconmax = max(1, int(mujoco_nconmax))
        self.mujoco_use_cpu = bool(mujoco_use_cpu)

        # ModelBuilder defaults rigid_gap=0.1 m — fine for large characters, wrong for tabletop
        # manipulation (e.g. 4 cm cube + gripper): contacts feel like no touch / infinite slip.
        # Default to 1 mm here; restore upstream behavior with UNISIS_NEWTON_RIGID_GAP=0.1
        self.builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        if self._steel_solver_type is not None:
            # Register before URDF/MJCF/USD imports so their solver attributes
            # survive finalization (including PhysX damping and friction data).
            self._steel_solver_type.register_custom_attributes(self.builder)
        _rg = os.environ.get("UNISIS_NEWTON_RIGID_GAP", "").strip()
        self.builder.rigid_gap = float(_rg) if _rg else 0.001
        # Newton 1.7+ expects ModelBuilder.gravity as a 3D vector (gx, gy, gz); Unisis uses Z-up (0,0,-9.81).
        self.builder.gravity = (
            float(self.gravity[0]),
            float(self.gravity[1]),
            float(self.gravity[2]),
        )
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
        self._use_steel_solver = False
        self._collision_pipeline = None
        self._mujoco_step_contacts = False
        self._joint_q_snapshot: Optional[np.ndarray] = None
        self._joint_qd_snapshot: Optional[np.ndarray] = None
        self._reset_control_snapshot: Dict[str, np.ndarray] = {}
        self._reset_control_modes: Dict[int, Dict[str, Any]] = {}
        self._viewer: Any = None
        self._last_viewer_event_poll = -math.inf
        self._scene_cameras: List[Any] = []
        # Unity ForceHandler: world-frame linear forces (N) keyed by global body index; applied after
        # clear_forces() each substep, cleared at end of step() and on restore_initial_joints.
        self._pending_body_forces: Dict[int, np.ndarray] = {}
        self._body_gravity_compensation: Optional[np.ndarray] = None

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
        compensation = self._body_gravity_compensation
        if self.state_0 is None or (not self._pending_body_forces and compensation is None):
            return
        bf = self.state_0.body_f.numpy().copy()
        if compensation is not None:
            # Newton external body forces act at the COM in world coordinates.
            # Apply after clear_forces on every physics substep; the objects in
            # the same world retain gravity and the robot remains dynamic.
            masses = self.model.body_mass.numpy()
            gravity = self.model.gravity.numpy()[self.model.body_world.numpy()]
            bf[:, :3] -= (compensation * masses)[:, None] * gravity
        for bi, f in self._pending_body_forces.items():
            if bi < 0 or bi >= bf.shape[0]:
                continue
            bf[bi, 0] += float(f[0])
            bf[bi, 1] += float(f[1])
            bf[bi, 2] += float(f[2])
        self.state_0.body_f.assign(bf)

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
        self.notify_state_changed()

    def notify_state_changed(self, state: Any = None, *, reset_solver: bool = True) -> None:
        """Invalidate Steel's solver-owned history after an external state write.

        Reset clears warm starts, friction anchors and carried kinematics without
        modifying simulation state. Other Newton solvers keep their existing path.
        """
        if not getattr(self, "_use_steel_solver", False) or self.solver is None:
            return
        state = self.state_0 if state is None else state
        if state is not None:
            if reset_solver:
                self.solver.reset(state)
                pipeline = getattr(self, "_collision_pipeline", None)
                if pipeline is not None:
                    pipeline.reset_contact_matching()
            else:
                self.solver.notify_state_changed(state)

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
        """Poll OS events at most 60 Hz between full viewer frames."""
        v = self._viewer
        if v is None or not self.show_viewer:
            return
        now = time.monotonic()
        if now - self._last_viewer_event_poll < 1.0 / 60.0:
            return
        self._last_viewer_event_poll = now
        try:
            if hasattr(v, "is_running") and not v.is_running():
                return
            rend = getattr(v, "renderer", None)
            if rend is not None:
                rend.update()
        except Exception as exc:
            logger.debug("Newton viewer pump update skipped: %s", exc)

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
    def active_solver_name(self) -> str:
        """Name of the resolved active Newton solver backend."""
        if getattr(self, "_use_mujoco_solver", False):
            return "mujoco"
        if getattr(self, "_use_steel_solver", False):
            return "steel"
        return "xpbd"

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

        # Preserve auto selection; explicit solvers never silently fall back.
        has_mjcf = any(c.get("type") == "mjcf" for c in self._entity_configs)
        has_usd = any(c.get("type") == "usd" for c in self._entity_configs)
        has_non_mjcf = any(c.get("type") != "mjcf" for c in self._entity_configs)
        if self.newton_solver == "xpbd" and (has_mjcf or has_usd):
            raise ValueError("Explicit XPBD is not supported for MJCF/USD scenes; choose auto, mujoco, or steel")
        if has_mjcf and has_non_mjcf:
            raise ValueError(
                "Newton backend: mixing MJCF with other entity types in one scene is not supported "
                "by this scene adapter. Use URDF for robots alongside "
                "plane/box, or an MJCF-only scene."
            )
        if has_mjcf and has_usd:
            raise ValueError(
                "Newton backend: mixing MJCF with USD in one scene is not supported."
            )

        has_plane_entity = any(c.get("type") == "plane" for c in self._entity_configs)
        if self.add_ground_plane and (has_mjcf or not has_plane_entity):
            self.builder.add_ground_plane()

        self._use_mujoco_solver = self.newton_solver == "mujoco" or (
            self.newton_solver == "auto" and (has_mjcf or has_usd)
        )
        if self.newton_solver == "auto" and self._use_mujoco_solver:
            logger.info(
                "Newton backend: newton_solver='auto' selected SolverMuJoCo for MJCF/USD scene; "
                "set newton_solver='steel' for independent non-MuJoCo dynamics."
            )
        self._use_steel_solver = self.newton_solver == "steel"
        if self._use_mujoco_solver:
            self.model = self.builder.finalize()
            self.model.set_gravity(
                (float(self.gravity[0]), float(self.gravity[1]), float(self.gravity[2]))
            )
            self._recreate_mujoco_solver_and_contacts()
        elif self._use_steel_solver:
            self.model = self.builder.finalize()
            self.model.set_gravity(
                (float(self.gravity[0]), float(self.gravity[1]), float(self.gravity[2]))
            )
            # Publish contact capacity before Steel allocates its scratch buffers.
            self._collision_pipeline = newton.CollisionPipeline(
                self.model,
                contact_matching="latest" if self.steel_options.get("contact_warmstart", False) else "disabled",
            )
            self.contacts = self._collision_pipeline.contacts()
            self.solver = self._steel_solver_type(self.model, **self.steel_options)
        else:
            self.model = self.builder.finalize()
            self.solver = newton.solvers.SolverXPBD(
                self.model, iterations=self.xpbd_iterations
            )
            self._collision_pipeline = newton.CollisionPipeline(self.model)
            self.contacts = self._collision_pipeline.contacts()

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        compensation = np.zeros(self.model.body_count, dtype=np.float32)
        for entity in self.entity_refs:
            compensation[entity.body_start : entity.body_end] = entity.gravity_compensation_factor
        self._body_gravity_compensation = compensation if np.any(compensation) else None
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

        self.save_reset_baseline()
        self._built = True

    def _recreate_mujoco_solver_and_contacts(self) -> None:
        """Construct :class:`~newton.solvers.SolverMuJoCo` and contact buffers for the current ``model``.

        The solver captures the articulation at construction. Rebuild after
        changes to ``model.joint_q``, including post-build YAML initialization.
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
            self._collision_pipeline = newton.CollisionPipeline(
                self.model,
                broad_phase="explicit",
                rigid_contact_max=self.mujoco_nconmax,
            )
            self.contacts = self._collision_pipeline.contacts()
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
            # Present the initial frame after forward kinematics.
        except Exception as e:
            self._viewer = None
            warnings.warn(
                f"Newton backend: failed to open OpenGL viewer ({e}); continuing headless.",
                UserWarning,
                stacklevel=2,
            )

    def notify_model_joints_finalized(self) -> None:
        """Call after ``model.joint_q`` matches the training pose (e.g. yaml applied post-:meth:`build`).

        Rebuild SolverMuJoCo's cached articulation after YAML joint initialization.
        Call after :meth:`sync_state_from_model` and before the first post-YAML
        :func:`newton.eval_fk`. Also refresh the open viewer.
        """
        if self._built and self.model is not None and self._use_steel_solver:
            self.notify_state_changed()
            return
        if not self._built or self.model is None or not self._use_mujoco_solver:
            return
        try:
            self._recreate_mujoco_solver_and_contacts()
            if self._viewer is not None:
                self._viewer.set_model(self.model)
        except Exception as exc:
            logger.debug("Newton MuJoCo solver rebuild skipped: %s", exc)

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
            if self.contacts is not None and (self._use_mujoco_solver or self._use_steel_solver):
                try:
                    v.log_contacts(self.contacts, self.state_0)
                except Exception as exc:
                    logger.debug("Newton viewer log_contacts skipped: %s", exc)
            v.end_frame()
        except Exception as exc:
            logger.debug("Newton viewer frame render skipped: %s", exc)

    def _finalize_entity_joint_metadata(self) -> None:
        if self.model is None:
            return
        m = self.model
        labels = list(m.joint_label)
        jq_start = m.joint_q_start.numpy()
        jqd_start = m.joint_qd_start.numpy()
        target_start = m.joint_target_q_start.numpy()
        n_j = int(m.joint_count)
        for be in self.entity_refs:
            be._global_dof_indices = []
            be._global_q_coord_indices = []
            be._global_target_q_indices = []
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
                    # Skip entries with incompatible joint layouts.
                    continue
                for k in range(nd):
                    be._global_q_coord_indices.append(q_a + k)
                    be._global_target_q_indices.append(int(target_start[j]) + k)
                    be._global_dof_indices.append(d0 + k)
                    be._joint_name_per_dof.append(name)

    def _bind_body_labels(self) -> None:
        if self.model is None:
            return
        labels = list(self.model.body_label)
        for be in self.entity_refs:
            if be._link_body_indices:
                continue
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

    def step(self, **kwargs: Any) -> None:
        """Advance simulation by ``dt`` (``substeps`` inner steps of length ``dt/substeps``).

        SolverMuJoCo updates contacts once after the inner loop.
        ``present=False`` skips frame presentation but continues event polling.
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
                    except Exception as exc:
                        logger.debug("Newton viewer apply_forces skipped: %s", exc)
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
                if self.contacts is not None and self._collision_pipeline is not None:
                    self._collision_pipeline.collide(self.state_0, self.contacts)
                self._viewer_pump_events_only()
                self.solver.step(
                    self.state_0, self.state_1, self.control, self.contacts, sim_dt
                )
                self._viewer_pump_events_only()
                self.state_0, self.state_1 = self.state_1, self.state_0
                if (
                    not self._use_steel_solver
                    and self.state_0 is not None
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
                    except Exception as exc:
                        logger.debug("Newton eval_ik skipped: %s", exc)
            if not self._runtime_is_finite():
                if self.nan_recovery == "raise":
                    raise NumericalInstabilityError(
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

        if self._use_steel_solver:
            # Surface dropped constraints instead of accepting degraded physics.
            # Unisis steps eagerly; this observation-boundary check is outside graphs.
            self.solver.check_constraint_capacity()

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
            except Exception as exc:
                logger.debug("Newton viewer close ignored: %s", exc)
            self._viewer = None
        self.model = None
        self.solver = None
        self.state_0 = None
        self.state_1 = None
        self.control = None
        self.contacts = None
        self._collision_pipeline = None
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
            wp.config.log_level = wp.LOG_WARNING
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
        newton_solver = _normalize_newton_solver(kwargs.get("newton_solver", "auto"))
        if newton_solver == "steel" and kwargs.get("sim_options_requires_grad", False):
            raise NotImplementedError("SolverSteel does not support differentiable simulation")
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
            steel_options=kwargs.get("steel_options"),
            add_ground_plane=kwargs.get("add_ground_plane", True),
        )

    def create_entity(
        self, scene: NewtonScene, entity_config: dict, set_pose: bool = True
    ) -> NewtonBackendBody:
        if not isinstance(scene, NewtonScene):
            raise TypeError("NewtonEngine requires NewtonScene from create_scene")
        return create_newton_entity(self, scene, entity_config, set_pose=set_pose)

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
            requires_grad = getattr(sim_options, "requires_grad", None)
            if requires_grad is not None:
                out["sim_options_requires_grad"] = requires_grad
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
        # NewtonScene.step clears forces before each solver step.
        return
