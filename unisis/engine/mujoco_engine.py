"""
MuJoCo backend: one MjModel/MjData per scene, entities bound after build.
"""

import logging
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional

import numpy as np

from unisis.engine.base_engine import BaseEngine
from unisis.engine.config import Device
from unisis.engine.data.collectors.mujoco_mesh import MuJoCoMeshCollector
from unisis.engine.data.collectors.mujoco_state import MuJoCoStateCollector
from unisis.engine.geometry import (
    has_non_origin_pose as _has_non_origin_pose,
)
from unisis.engine.mujoco_xml import (  # noqa: F401
    _ensure_mujoco,
    _mjcf_name_prefix,
    _MuJoCoXmlBuilderMixin,
    _vec_attr,
    ensure_mjpython_macos,
    entity_config_is_deformable,
    flexcomp_xml_from_entity_config,
)

logger = logging.getLogger(__name__)


class _MuJoCoSceneWrapper(_MuJoCoXmlBuilderMixin):
    """Holds entity configs, builds one MjModel/MjData, step() runs mj_step."""

    def __init__(
        self,
        show_viewer: bool = False,
        key_callback=None,
        sim_options: Any = None,
        camera: Any = None,
    ):
        self.entity_configs: List[Dict[str, Any]] = []
        self.entity_refs: List[Any] = []  # MuJoCoEntity placeholders
        self.model = None
        self.data = None
        self._built = False
        self._show_viewer = show_viewer
        self._viewer = None
        self._step_count = 0
        self._mink_configuration = None
        self._key_callback = key_callback
        self._sim_options = sim_options
        self._camera = camera
        self._initial_qpos = None
        self._initial_qvel = None
        self._initial_ctrl = None
        self._scene_cameras: List[Any] = []
        # Teleop key flags filled by launch_passive key_callback (SPACE/X/V/Z…).
        self.key_down: Dict[str, bool] = {}

    def add_entity_config(self, config: dict, backend_entity: Any) -> None:
        self.entity_configs.append(config)
        self.entity_refs.append(backend_entity)

    def is_key_down(self, name: str) -> bool:
        return bool(self.key_down.get(str(name).lower(), False))

    def _make_key_callback(self):
        user_cb = self._key_callback

        def _cb(key: int) -> None:
            # GLFW key codes used by mujoco.viewer key_callback.
            mapping = {
                32: "space",  # GLFW_KEY_SPACE
                90: "z",
                88: "x",
                86: "v",
                71: "g",
                85: "u",
                70: "f",
                66: "b",
                73: "i",
                74: "j",
                75: "k",
                76: "l",
                79: "o",
            }
            name = mapping.get(int(key))
            if name is not None:
                # Toggle-style: treat callback fires as press edges; hold via sticky.
                self.key_down[name] = not self.key_down.get(name, False)
                if name == "space":
                    # Hold semantics: callback often fires on press only; keep True until
                    # a second press releases (viewer has no key-up in all builds).
                    pass
            if user_cb is not None:
                try:
                    user_cb(key)
                except Exception as exc:
                    logger.warning("MuJoCo viewer key callback failed: %s", exc)

        return _cb

    def _apply_viewer_camera(self) -> None:
        """Aim the passive viewer free camera from Unisis ``CameraConfig`` when set."""
        if self._viewer is None or self._camera is None:
            return
        cam_pos = getattr(self._camera, "camera_pos", None)
        lookat = getattr(self._camera, "camera_lookat", None)
        if cam_pos is None or lookat is None:
            return
        try:
            import numpy as np

            pos = np.asarray(cam_pos, dtype=float).reshape(3)
            target = np.asarray(lookat, dtype=float).reshape(3)
            to_target = target - pos
            dist = float(np.linalg.norm(to_target))
            if dist < 1e-6:
                return
            self._viewer.cam.lookat[:] = target
            self._viewer.cam.distance = dist
            self._viewer.cam.azimuth = float(
                np.degrees(np.arctan2(to_target[1], to_target[0]))
            )
            self._viewer.cam.elevation = float(
                np.degrees(np.arcsin(np.clip(to_target[2] / dist, -1.0, 1.0)))
            )
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("MuJoCo camera alignment skipped: %s", exc)

    def _launch_viewer(self) -> None:
        if not self._show_viewer or self.model is None or self.data is None:
            return
        ensure_mjpython_macos()
        try:
            import mujoco.viewer as mjviewer

            self._viewer = mjviewer.launch_passive(
                self.model,
                self.data,
                key_callback=self._make_key_callback(),
            )
            self._apply_viewer_camera()
        except Exception as e:
            raise RuntimeError(
                f"MuJoCo viewer failed to open: {e}. "
                "On macOS use: uv run mjpython <script.py>"
            ) from e

    def _init_mink_data(self) -> None:
        """Allocate scene state; entity IK solvers own separate scratch data."""
        import mujoco

        try:
            import mink
        except ImportError:
            self.data = mujoco.MjData(self.model)
            self._mink_configuration = None
            return
        self._mink_configuration = mink.Configuration(self.model)
        self.data = self._mink_configuration.data

    def _save_initial_snapshot(self) -> None:
        if self.data is None:
            return
        self._initial_qpos = np.asarray(self.data.qpos, dtype=float).copy()
        self._initial_qvel = np.asarray(self.data.qvel, dtype=float).copy()
        self._initial_ctrl = np.asarray(self.data.ctrl, dtype=float).copy()

    def _bind_scene_entities(
        self,
        *,
        use_single_origin_mjcf: bool,
        robot_idx: Optional[int],
        robot_joint_count: int,
        robot_body_count: int,
        mjcf_ownership: Dict[int, Dict[str, Any]],
        attached_prefixes: List[str],
        body_names: Dict[int, Optional[str]],
    ) -> None:
        """Bind compiled model/data slices back onto ``entity_refs``."""
        import mujoco

        def _has_free_joint(bid: int, jids: List[int]) -> bool:
            if bid > 0:
                jnt = int(self.model.body_jntadr[bid])
                if jnt >= 0 and int(self.model.jnt_type[jnt]) == int(mujoco.mjtJoint.mjJNT_FREE):
                    return True
            return any(
                int(self.model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)
                for j in jids
            )

        for i, be in enumerate(self.entity_refs):
            cfg = self.entity_configs[i]
            kind = str(cfg.get("type") or "").lower()
            be._set_idx(i)
            if use_single_origin_mjcf and i == robot_idx:
                jids = list(range(robot_joint_count))
                be._bind_mujoco(
                    self.model,
                    self.data,
                    actuator_indices=list(range(self.model.nu)),
                    joint_ids=jids,
                    body_ids=list(range(1, robot_body_count)),
                    body_id=0,
                    is_floating_base=_has_free_joint(0, jids),
                    scene_ref=self,
                )
            elif i in mjcf_ownership:
                own = mjcf_ownership[i]
                prefix = own["prefix"]
                owned_bodies = [
                    bid
                    for name in own["bodies"]
                    if (bid := mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}{name}")) >= 0
                ]
                if not owned_bodies:
                    owned_bodies = [
                        b
                        for b in range(1, self.model.nbody)
                        if (bname := mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, b))
                        and bname.startswith(prefix)
                    ]
                owned_joints = [
                    jid
                    for name in own["joints"]
                    if (jid := mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{prefix}{name}")) >= 0
                ]
                owned_actuators = [
                    aid
                    for name in own["actuators"]
                    if (aid := mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{prefix}{name}")) >= 0
                ]
                root_bid = owned_bodies[0] if owned_bodies else 0
                be._bind_mujoco(
                    self.model,
                    self.data,
                    actuator_indices=owned_actuators,
                    joint_ids=owned_joints,
                    body_ids=owned_bodies,
                    body_id=root_bid,
                    is_floating_base=_has_free_joint(root_bid, owned_joints),
                    scene_ref=self,
                )
            elif kind == "flex":
                be._bind_mujoco(self.model, self.data, body_id=-1, joint_ids=[], body_ids=[], scene_ref=self)
            else:
                name = body_names.get(i) or cfg.get("mujoco_body") or cfg.get("id")
                bid = -1
                if name:
                    for cand_name in (str(name), f"unisis_extra__{name}"):
                        cand = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, cand_name)
                        if cand >= 0:
                            bid = cand
                            break
                if bid < 0 and name and attached_prefixes:
                    for prefix in attached_prefixes:
                        cand = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}{name}")
                        if cand >= 0:
                            bid = cand
                            break
                if kind == "body_ref" and bid < 0:
                    raise ValueError(f"MuJoCo body_ref not found: {name!r}")
                be._bind_mujoco(
                    self.model,
                    self.data,
                    body_id=bid,
                    joint_ids=[],
                    is_floating_base=_has_free_joint(bid, []),
                    scene_ref=self,
                )

    def build(self, **kwargs: Any) -> None:
        if self._built:
            return
        import mujoco

        urdf_indices, mjcf_indices = self._partition_entity_configs()
        if len(urdf_indices) == 1 and not mjcf_indices:
            if any(c.get("type") == "body_ref" for c in self.entity_configs):
                raise NotImplementedError("body_ref requires an MJCF scene")
            self._build_urdf_scene(urdf_indices[0], self.entity_configs[urdf_indices[0]]["file"])
            return

        has_flex = any(entity_config_is_deformable(c) for c in self.entity_configs)
        use_single_origin_mjcf = (
            not urdf_indices
            and len(mjcf_indices) == 1
            and not _has_non_origin_pose(self.entity_configs[mjcf_indices[0]])
            and not (
                bool(self.entity_configs[mjcf_indices[0]].get("fixed", False))
                or bool(self.entity_configs[mjcf_indices[0]].get("kinematic", False))
            )
        )

        body_names: Dict[int, Optional[str]] = {}
        root = ET.Element("mujoco")
        wb = ET.SubElement(root, "worldbody")
        for i, cfg in enumerate(self.entity_configs):
            kind = str(cfg.get("type") or "").lower()
            if kind in ("mjcf", "body_ref"):
                continue
            if kind == "flex":
                wb.append(ET.fromstring(flexcomp_xml_from_entity_config(cfg)))
            else:
                body_names[i] = self._append_primitive_xml(wb, cfg, i)

        mjcf_ownership: Dict[int, Dict[str, Any]] = {}
        attached_prefixes: List[str] = []
        child_integrators: List[int] = []
        robot_idx: Optional[int] = None
        robot_joint_count = 0
        robot_body_count = 0

        if use_single_origin_mjcf:
            robot_idx = mjcf_indices[0]
            spec = mujoco.MjSpec.from_file(self.entity_configs[robot_idx]["file"])
            self._apply_mjcf_gravcomp(spec, self.entity_configs[robot_idx])
            if has_flex:
                spec.option.integrator = mujoco.mjtIntegrator.mjINT_DISCRETE
            native_model = spec.compile()
            robot_joint_count = native_model.njnt
            robot_body_count = native_model.nbody
            if len(wb):
                extra = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
                extra.option.integrator = spec.option.integrator
                spec.attach(extra, prefix="unisis_extra__", frame=spec.worldbody.add_frame())
        elif urdf_indices or mjcf_indices:
            spec = mujoco.MjSpec()
            mjcf_ownership, attached_prefixes, child_integrators = (
                self._attach_articulated_entities(
                    spec,
                    urdf_indices,
                    mjcf_indices,
                    target_integrator=(
                        int(mujoco.mjtIntegrator.mjINT_DISCRETE) if has_flex else None
                    ),
                )
            )
            if len(wb):
                extra = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
                extra.option.integrator = spec.option.integrator
                spec.attach(extra, prefix="unisis_extra__", frame=spec.worldbody.add_frame())
        else:
            spec = (
                mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
                if len(wb)
                else mujoco.MjSpec()
            )

        if self._sim_options is not None:
            spec.option.timestep = float(self._sim_options.dt)
            spec.option.gravity = self._sim_options.gravity
        if has_flex:
            spec.option.integrator = mujoco.mjtIntegrator.mjINT_DISCRETE
        elif int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST) in child_integrators:
            spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

        self.model = spec.compile()
        self._init_mink_data()
        self._bind_scene_entities(
            use_single_origin_mjcf=use_single_origin_mjcf,
            robot_idx=robot_idx,
            robot_joint_count=robot_joint_count,
            robot_body_count=robot_body_count,
            mjcf_ownership=mjcf_ownership,
            attached_prefixes=attached_prefixes,
            body_names=body_names,
        )
        self._save_initial_snapshot()
        self._built = True
        self._launch_viewer()

    def step(self, **kwargs: Any) -> None:
        if not self._built or self.model is None or self.data is None:
            return
        import mujoco

        for be in self.entity_refs:
            if hasattr(be, "_apply_pd_torques"):
                be._apply_pd_torques()
        mujoco.mj_step(self.model, self.data)
        self._step_count = getattr(self, "_step_count", 0) + 1
        if self._viewer is not None and self._viewer.is_running():
            self._viewer.sync()

    def close(self) -> None:
        for cam in list(self._scene_cameras):
            if hasattr(cam, "close"):
                try:
                    cam.close()
                except Exception as exc:
                    logger.debug("MuJoCo scene camera close ignored: %s", exc)
        self._scene_cameras.clear()
        if self._viewer is not None:
            try:
                self._viewer.close()
            except Exception as exc:
                logger.debug("MuJoCo viewer close ignored: %s", exc)
            self._viewer = None
        self.model = None
        self.data = None
        self._mink_configuration = None
        self._built = False


class MuJoCoEngine(BaseEngine):
    """MuJoCo backend: single MjModel/MjData per scene."""

    def __init__(self):
        self._initialized = False
        self._mujoco = None

    def _get_mujoco(self):
        if self._mujoco is None:
            if not _ensure_mujoco():
                raise ImportError("MuJoCo is not available and auto-install failed")
            import mujoco

            self._mujoco = mujoco
        return self._mujoco

    @property
    def name(self) -> str:
        return "mujoco"

    def initialize(self, device: Device = Device.CPU, **kwargs) -> None:
        self._get_mujoco()
        self._initialized = True

    def is_available(self) -> bool:
        return _ensure_mujoco()

    def create_scene(self, **kwargs) -> Any:
        show_viewer = kwargs.get("show_viewer", False)
        key_callback = kwargs.get("key_callback")
        sim_options = kwargs.get("sim_options")
        return _MuJoCoSceneWrapper(
            show_viewer=show_viewer,
            key_callback=key_callback,
            sim_options=sim_options,
            camera=kwargs.get("camera"),
        )

    def create_entity(
        self, scene: Any, entity_config: dict, set_pose: bool = True
    ) -> Any:
        from unisis.scene.entities.mujoco_entity import MuJoCoEntity

        entity_id = entity_config.get("id", f"entity_{len(scene.entity_configs)}")
        be = MuJoCoEntity(
            entity_id=entity_id,
            entity_type=entity_config.get("type", "box"),
            position=entity_config.get("position", [0, 0, 0]),
            rotation=entity_config.get("rotation", [1, 0, 0, 0]),
            velocity=entity_config.get("velocity", [0, 0, 0]),
            config={
                k: v
                for k, v in entity_config.items()
                if k not in ["id", "type", "position", "rotation", "velocity"]
            },
            backend_entity=None,
        )
        scene.add_entity_config(entity_config, be)
        return be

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
        out["sim_options"] = sim_options
        if camera is not None:
            out["camera"] = camera
        return out

    def get_state_collector(self) -> Optional[Any]:
        return MuJoCoStateCollector()

    def get_mesh_collector(self, project_root: Optional[str] = None) -> Optional[Any]:
        return MuJoCoMeshCollector(project_root=project_root)

    def add_entity_sensor(self, scene: Any, entity: Any, config: Dict[str, Any]) -> Any:
        from unisis.sensors.adapters import mujoco as mujoco_sensors

        sensor_type = str(config.get("type", "camera")).strip().lower() or "camera"
        if sensor_type == "tactile":
            return mujoco_sensors.create_entity_tactile(scene, entity, config)
        return mujoco_sensors.create_entity_camera(scene, entity, config)

    def get_sensor_output(
        self, scene: Any, backend_sensor: Any, config: Dict[str, Any]
    ) -> Dict[str, Any]:
        from unisis.sensors.adapters import mujoco as mujoco_sensors

        del scene
        if str(config.get("type", "")).strip().lower() == "tactile":
            return mujoco_sensors.read_entity_tactile(backend_sensor, config)
        return mujoco_sensors.read_entity_camera(backend_sensor, config)

    def add_scene_camera(self, scene: Any, config: Dict[str, Any]) -> Any:
        from unisis.sensors.adapters import mujoco as mujoco_cameras

        return mujoco_cameras.create_scene_camera(scene, config)

    def on_reset_scene(self, scene: Any) -> None:
        """Restore initial MuJoCo qpos/qvel/ctrl and clear entity servo targets."""
        model = getattr(scene, "model", None)
        data = getattr(scene, "data", None)
        if model is None or data is None:
            return
        import mujoco

        init_qpos = getattr(scene, "_initial_qpos", None)
        if init_qpos is not None and len(init_qpos) == int(model.nq):
            data.qpos[:] = init_qpos
        else:
            data.qpos[:] = model.qpos0
        data.qvel[:] = 0.0
        init_ctrl = getattr(scene, "_initial_ctrl", None)
        if init_ctrl is not None and len(init_ctrl) == int(model.nu):
            data.ctrl[:] = init_ctrl
        elif int(model.nu) > 0:
            data.ctrl[:] = 0.0
        data.qfrc_applied[:] = 0.0
        data.xfrc_applied[:] = 0.0
        for be in getattr(scene, "entity_refs", []) or []:
            if hasattr(be, "_target_qpos"):
                be._target_qpos.clear()
            if hasattr(be, "_force_targets"):
                be._force_targets.clear()
        mujoco.mj_forward(model, data)

    def clear_scene_residual_state(self, scene: Any) -> None:
        """Clear applied external forces between simulation steps."""
        data = getattr(scene, "data", None)
        if data is None:
            return
        if hasattr(data, "qfrc_applied"):
            data.qfrc_applied[:] = 0.0
        if hasattr(data, "xfrc_applied"):
            data.xfrc_applied[:] = 0.0

    def get_scene_camera_output(
        self, scene: Any, backend_camera: Any, config: Dict[str, Any]
    ) -> Dict[str, Any]:
        from unisis.sensors.adapters import mujoco as mujoco_cameras

        del scene
        return mujoco_cameras.read_scene_camera(backend_camera, config)
