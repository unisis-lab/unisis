"""
PyBullet backend implementation.

Alignment with Genesis/Unisis:
- Coordinate frame: Z-up, right-handed. Unisis quaternion [w,x,y,z] <-> PyBullet (x,y,z,w).
- Control: Default motors disabled for torque/position control; setTimeStep(dt) for sim frequency.
"""

import math
import os
import sys
from typing import Any, Dict, List, Optional

from unisis.engine.base_engine import BaseEngine
from unisis.engine.config import Device


def _ensure_pybullet() -> bool:
    """Check if PyBullet is available (no auto-install; user should pip install pybullet)."""
    try:
        import pybullet  # noqa: F401

        return True
    except ImportError:
        return False


def _quat_unisis_to_pb(q: List[float]) -> tuple:
    """Unisis quaternion [w,x,y,z] -> PyBullet (x,y,z,w)."""
    if len(q) < 4:
        return (0.0, 0.0, 0.0, 1.0)
    return (float(q[1]), float(q[2]), float(q[3]), float(q[0]))


def _quat_pb_to_unisis(q: tuple) -> List[float]:
    """PyBullet (x,y,z,w) -> Unisis [w,x,y,z]."""
    if len(q) < 4:
        return [1.0, 0.0, 0.0, 0.0]
    return [float(q[3]), float(q[0]), float(q[1]), float(q[2])]


class _PyBulletSceneWrapper:
    """
    Holds entity configs; in build() creates physics client, sets dt/gravity,
    loads all bodies (plane, primitives, URDF). step() runs stepSimulation().
    """

    def __init__(
        self,
        show_viewer: bool = False,
        dt: float = 0.01,
        gravity: Optional[List[float]] = None,
        camera_pos: Optional[tuple] = None,
        camera_lookat: Optional[tuple] = None,
    ):
        self.entity_configs: List[Dict[str, Any]] = []
        self.entity_refs: List[Any] = []
        self._built = False
        self._show_viewer = show_viewer
        self._dt = dt
        self._gravity = gravity if gravity is not None else [0.0, 0.0, -9.81]
        self._camera_pos = camera_pos
        self._camera_lookat = camera_lookat
        self._client: Optional[int] = None
        self._step_count = 0

    def add_entity_config(self, config: dict, backend_entity: Any) -> None:
        self.entity_configs.append(config)
        self.entity_refs.append(backend_entity)

    def build(self, **kwargs: Any) -> None:
        if self._built:
            return
        import pybullet as p

        # Use DIRECT for headless, GUI for viewer (align with Genesis behavior)
        if self._show_viewer:
            self._client = p.connect(p.GUI)
            p.configureDebugVisualizer(
                p.COV_ENABLE_GUI, 0
            )  # Hide debug panel, keep only 3D view
            # Apply camera_pos / camera_lookat from Unisis config (same as Genesis)
            cam_pos = self._camera_pos
            cam_lookat = self._camera_lookat
            if cam_pos is not None and cam_lookat is not None:
                # Vector from lookat to camera (Unisis/Genesis: Z-up, same as PyBullet)
                dx = cam_pos[0] - cam_lookat[0]
                dy = cam_pos[1] - cam_lookat[1]
                dz = cam_pos[2] - cam_lookat[2]
                dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                if dist > 1e-6:
                    # PyBullet: yaw = angle in XY (Z-up); atan2(-x,y) per forum convention
                    yaw_deg = math.degrees(math.atan2(-dx, dy))
                    # PyBullet pitch: positive = camera looks up (from below). We have camera above
                    # (dz>0) so we need negative pitch so camera is above target looking down.
                    pitch_deg = -math.degrees(math.asin(max(-1.0, min(1.0, dz / dist))))
                    p.resetDebugVisualizerCamera(
                        cameraDistance=dist,
                        cameraYaw=yaw_deg,
                        cameraPitch=pitch_deg,
                        cameraTargetPosition=list(cam_lookat),
                        physicsClientId=self._client,
                    )
        else:
            self._client = p.connect(p.DIRECT)

        # Critical: set timestep to match Unisis/Genesis (default 1/240 otherwise)
        p.setTimeStep(self._dt, physicsClientId=self._client)
        p.setGravity(
            self._gravity[0],
            self._gravity[1],
            self._gravity[2],
            physicsClientId=self._client,
        )

        for i, (config, be) in enumerate(zip(self.entity_configs, self.entity_refs)):
            entity_type = config.get("type", "box")
            position = config.get("position", [0.0, 0.0, 0.0])
            rotation = config.get("rotation", [1.0, 0.0, 0.0, 0.0])
            if "euler" in config:
                # Convert euler (degrees) to quat for PyBullet
                euler = config["euler"]
                import pybullet as p_

                quat_pb = p_.getQuaternionFromEuler(
                    [
                        euler[0] * 3.141592653589793 / 180.0,
                        euler[1] * 3.141592653589793 / 180.0,
                        euler[2] * 3.141592653589793 / 180.0,
                    ],
                    physicsClientId=self._client,
                )
            else:
                quat_pb = _quat_unisis_to_pb(rotation)
            base_pos = list(position)[:3]
            base_orn = list(quat_pb)

            if entity_type == "plane":
                # Ground plane: GEOM_PLANE, mass 0
                plane_collision = p.createCollisionShape(
                    p.GEOM_PLANE,
                    planeNormal=[0, 0, 1],
                    physicsClientId=self._client,
                )
                plane_id = p.createMultiBody(
                    0,
                    plane_collision,
                    -1,
                    base_pos,
                    base_orn,
                    physicsClientId=self._client,
                )
                p.changeDynamics(
                    plane_id,
                    -1,
                    lateralFriction=1.0,
                    physicsClientId=self._client,
                )
                if hasattr(be, "_set_body_id"):
                    be._set_body_id(plane_id, self._client, is_robot=False)
            elif entity_type == "box":
                size = config.get("size", [0.5, 0.5, 0.5])
                half = [float(s) * 0.5 for s in size[:3]]
                rgba = list(config.get("surface_color", [0.7, 0.7, 0.7]))[:3]
                rgba = [float(max(0.0, min(1.0, x))) for x in rgba] + [1.0]
                col = p.createCollisionShape(
                    p.GEOM_BOX,
                    halfExtents=half,
                    physicsClientId=self._client,
                )
                vis = p.createVisualShape(
                    p.GEOM_BOX,
                    halfExtents=half,
                    rgbaColor=rgba,
                    physicsClientId=self._client,
                )
                mass = config.get("mass", 1.0)
                body_id = p.createMultiBody(
                    mass,
                    col,
                    vis,
                    base_pos,
                    base_orn,
                    physicsClientId=self._client,
                )
                if hasattr(be, "_set_body_id"):
                    be._set_body_id(body_id, self._client, is_robot=False)
            elif entity_type == "sphere":
                radius = float(config.get("radius", 0.5))
                rgba = list(config.get("surface_color", [0.7, 0.7, 0.7]))[:3]
                rgba = [float(max(0.0, min(1.0, x))) for x in rgba] + [1.0]
                col = p.createCollisionShape(
                    p.GEOM_SPHERE,
                    radius=radius,
                    physicsClientId=self._client,
                )
                vis = p.createVisualShape(
                    p.GEOM_SPHERE,
                    radius=radius,
                    rgbaColor=rgba,
                    physicsClientId=self._client,
                )
                mass = config.get("mass", 1.0)
                body_id = p.createMultiBody(
                    mass,
                    col,
                    vis,
                    base_pos,
                    base_orn,
                    physicsClientId=self._client,
                )
                if hasattr(be, "_set_body_id"):
                    be._set_body_id(body_id, self._client, is_robot=False)
            elif entity_type == "cylinder":
                radius = float(config.get("radius", 0.5))
                height = float(config.get("height", 1.0))
                rgba = list(config.get("surface_color", [0.7, 0.7, 0.7]))[:3]
                rgba = [float(max(0.0, min(1.0, x))) for x in rgba] + [1.0]
                col = p.createCollisionShape(
                    p.GEOM_CYLINDER,
                    radius=radius,
                    height=height,
                    physicsClientId=self._client,
                )
                vis = p.createVisualShape(
                    p.GEOM_CYLINDER,
                    radius=radius,
                    height=height,
                    rgbaColor=rgba,
                    physicsClientId=self._client,
                )
                mass = config.get("mass", 1.0)
                body_id = p.createMultiBody(
                    mass,
                    col,
                    vis,
                    base_pos,
                    base_orn,
                    physicsClientId=self._client,
                )
                if hasattr(be, "_set_body_id"):
                    be._set_body_id(body_id, self._client, is_robot=False)
            elif entity_type == "mjcf":
                mjcf_file = config.get("file")
                if not mjcf_file or not os.path.isfile(mjcf_file):
                    raise ValueError(
                        "MJCF entity requires valid 'file' path to the MJCF asset"
                    )
                # Always convert MJCF to URDF and load URDF: same link/joint names as Genesis, no PyBullet MJCF parser warnings (geom requires type, etc.)
                from unisis.engine.mjcf_to_urdf import convert_mjcf_to_urdf

                urdf_path = convert_mjcf_to_urdf(mjcf_file)
                mjcf_dir = os.path.dirname(os.path.abspath(mjcf_file))
                p.setAdditionalSearchPath(mjcf_dir)
                assets_dir = os.path.join(mjcf_dir, "assets")
                if os.path.isdir(assets_dir):
                    p.setAdditionalSearchPath(assets_dir)
                body_id = p.loadURDF(
                    urdf_path,
                    basePosition=base_pos,
                    baseOrientation=base_orn,
                    useFixedBase=config.get("use_fixed_base", True),
                    flags=p.URDF_USE_SELF_COLLISION
                    if hasattr(p, "URDF_USE_SELF_COLLISION")
                    else 0,
                    physicsClientId=self._client,
                )
                num_joints = p.getNumJoints(body_id, physicsClientId=self._client)
                for j in range(num_joints):
                    info = p.getJointInfo(body_id, j, physicsClientId=self._client)
                    if info[2] != p.JOINT_FIXED:
                        p.setJointMotorControl2(
                            body_id,
                            j,
                            p.VELOCITY_CONTROL,
                            force=0,
                            physicsClientId=self._client,
                        )
                if hasattr(be, "_set_body_id"):
                    be._set_body_id(body_id, self._client, is_robot=True)
            elif entity_type == "urdf":
                file_path = config.get("file")
                if not file_path or not os.path.isfile(file_path):
                    raise ValueError("URDF entity requires valid 'file' path")
                use_fixed_base = config.get("use_fixed_base", False)
                # Align with Genesis Z-up: if URDF was authored in Y-up, rotate base so Y->Z
                urdf_up = (config.get("urdf_up_axis") or "").strip().lower()
                if urdf_up == "y":
                    # 90 deg around X: URDF Y (up) -> world Z (up). Quat in PyBullet (x,y,z,w)
                    half = math.sqrt(0.5)
                    yx, yy, yz, yw = half, 0.0, 0.0, half
                    bx, by, bz, bw = base_orn[0], base_orn[1], base_orn[2], base_orn[3]
                    base_orn = [
                        bw * yx + bx * yw + by * yz - bz * yy,
                        bw * yy - bx * yz + by * yw + bz * yx,
                        bw * yz + bx * yy - by * yx + bz * yw,
                        bw * yw - bx * yx - by * yy - bz * yz,
                    ]
                flags = (
                    p.URDF_USE_SELF_COLLISION
                    if hasattr(p, "URDF_USE_SELF_COLLISION")
                    else 0
                )
                body_id = p.loadURDF(
                    file_path,
                    basePosition=base_pos,
                    baseOrientation=base_orn,
                    useFixedBase=use_fixed_base,
                    flags=flags,
                    physicsClientId=self._client,
                )
                if hasattr(be, "_set_body_id"):
                    be._set_body_id(body_id, self._client, is_robot=True)
                # Disable default joint motors for torque/position control alignment
                num_joints = p.getNumJoints(body_id, physicsClientId=self._client)
                for j in range(num_joints):
                    info = p.getJointInfo(body_id, j, physicsClientId=self._client)
                    if info[2] != p.JOINT_FIXED:  # not fixed
                        p.setJointMotorControl2(
                            body_id,
                            j,
                            p.VELOCITY_CONTROL,
                            force=0,
                            physicsClientId=self._client,
                        )
            else:
                # Fallback: simple box
                col = p.createCollisionShape(
                    p.GEOM_BOX,
                    halfExtents=[0.5, 0.5, 0.5],
                    physicsClientId=self._client,
                )
                vis = p.createVisualShape(
                    p.GEOM_BOX,
                    halfExtents=[0.5, 0.5, 0.5],
                    physicsClientId=self._client,
                )
                body_id = p.createMultiBody(
                    1.0,
                    col,
                    vis,
                    base_pos,
                    base_orn,
                    physicsClientId=self._client,
                )
                if hasattr(be, "_set_body_id"):
                    be._set_body_id(body_id, self._client, is_robot=False)

            if hasattr(be, "_set_idx"):
                be._set_idx(i)

        self._built = True

    def step(self, **kwargs: Any) -> None:
        if not self._built or self._client is None:
            return
        import pybullet as p

        p.stepSimulation(physicsClientId=self._client)
        self._step_count += 1

    def close(self) -> None:
        if self._client is not None:
            try:
                import pybullet as p

                p.disconnect(physicsClientId=self._client)
            except Exception:
                pass
            self._client = None
        self._built = False


class PyBulletEngine(BaseEngine):
    """PyBullet backend: Z-up, quaternion (x,y,z,w) internal; Unisis API uses [w,x,y,z]."""

    def __init__(self):
        self._initialized = False
        self._pybullet = None

    def _get_pybullet(self):
        if self._pybullet is None:
            if not _ensure_pybullet():
                raise ImportError(
                    "PyBullet is not available. Install with: pip install pybullet"
                )
            import pybullet as p

            self._pybullet = p
        return self._pybullet

    @property
    def name(self) -> str:
        return "pybullet"

    def initialize(self, device: Device = Device.CPU, **kwargs) -> None:
        self._get_pybullet()
        self._initialized = True

    def is_available(self) -> bool:
        return _ensure_pybullet()

    def create_scene(self, **kwargs) -> Any:
        show_viewer = kwargs.get("show_viewer", False)
        sim_options = kwargs.get("sim_options")
        camera_pos = kwargs.get("camera_pos")
        camera_lookat = kwargs.get("camera_lookat")
        dt = 0.01
        gravity = [0.0, 0.0, -9.81]
        if sim_options is not None:
            dt = getattr(sim_options, "dt", 0.01)
            g = getattr(sim_options, "gravity", None)
            if g is not None:
                gravity = list(g)[:3]
        return _PyBulletSceneWrapper(
            show_viewer=show_viewer,
            dt=dt,
            gravity=gravity,
            camera_pos=camera_pos,
            camera_lookat=camera_lookat,
        )

    def create_entity(
        self,
        scene: Any,
        entity_config: dict,
        set_pose: bool = True,
    ) -> Any:
        from unisis.scene.entities.pybullet_entity import PyBulletEntity

        entity_id = entity_config.get("id", f"entity_{len(scene.entity_configs)}")
        be = PyBulletEntity(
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
        if entity_config.get("type") == "mjcf":
            mjcf_file = entity_config.get("file")
            if (
                mjcf_file
                and os.path.isfile(mjcf_file)
                and hasattr(be, "set_expected_links_from_mjcf")
            ):
                be.set_expected_links_from_mjcf(mjcf_file)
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
        if sim_options is not None:
            out["sim_options"] = sim_options
        if camera is not None:
            out["camera_pos"] = getattr(camera, "camera_pos", (0.0, -3.5, 2.5))
            out["camera_lookat"] = getattr(camera, "camera_lookat", (0.0, 0.0, 0.5))
        return out

    def get_state_collector(self) -> Optional[Any]:
        from unisis.engine.data.collectors.pybullet_state import PyBulletStateCollector

        return PyBulletStateCollector()

    def get_mesh_collector(self, project_root: Optional[str] = None) -> Optional[Any]:
        from unisis.engine.data.collectors.pybullet_mesh import PyBulletMeshCollector

        return PyBulletMeshCollector(project_root=project_root)

    def add_entity_sensor(self, scene: Any, entity: Any, config: Dict[str, Any]) -> Any:
        from unisis.engine.sensor_compat import UnisisNoopSensor

        if config.get("type") == "tactile":
            # Soft no-op: Unisis warns at the façade; do not raise mid-load.
            return UnisisNoopSensor(
                kind="tactile", reason="pybullet tactile unsupported"
            )
        return {
            "kind": "entity",
            "entity": entity,
            "link": config.get("link", ""),
            "pos": tuple(config.get("pos", (0.05, 0.0, 0.02)))[:3],
            "lookat": tuple(config.get("lookat", (0.2, 0.0, 0.0)))[:3],
            "res": tuple(config.get("res", (320, 240)))[:2],
            "fov": float(config.get("fov", 60.0)),
            "near": float(config.get("near", 0.05)),
            "far": float(config.get("far", 100.0)),
            "output": tuple(config.get("output", ("rgb",))),
        }

    def get_sensor_output(
        self, scene: Any, backend_sensor: Any, config: Dict[str, Any]
    ) -> Dict[str, Any]:
        return self._render_camera(scene, backend_sensor)

    def add_scene_camera(self, scene: Any, config: Dict[str, Any]) -> Any:
        return {
            "kind": "scene",
            "pos": tuple(config.get("pos", (0.0, -2.0, 1.0)))[:3],
            "lookat": tuple(config.get("lookat", (0.0, 0.0, 0.5)))[:3],
            "res": tuple(config.get("res", (320, 240)))[:2],
            "fov": float(config.get("fov", 60.0)),
            "near": float(config.get("near", 0.05)),
            "far": float(config.get("far", 100.0)),
            "output": tuple(config.get("output", ("rgb",))),
        }

    def get_scene_camera_output(
        self, scene: Any, backend_camera: Any, config: Dict[str, Any]
    ) -> Dict[str, Any]:
        return self._render_camera(scene, backend_camera)

    def _render_camera(self, scene: Any, spec: Dict[str, Any]) -> Dict[str, Any]:
        import numpy as np
        import pybullet as p

        client = getattr(scene, "_client", None)
        if client is None:
            raise RuntimeError("PyBullet scene not built")
        width, height = int(spec["res"][0]), int(spec["res"][1])
        near = float(spec["near"])
        far = float(spec["far"])
        fov = float(spec["fov"])

        if spec.get("kind") == "entity":
            entity = spec["entity"]
            link = entity.get_link(spec["link"])
            if link is None:
                raise ValueError(f"Link '{spec['link']}' not found")
            link_pos = tuple(link.get("position", [0.0, 0.0, 0.0])[:3])
            link_quat = _quat_unisis_to_pb(link.get("rotation", [1.0, 0.0, 0.0, 0.0]))
            cam_pos, _ = p.multiplyTransforms(
                link_pos,
                link_quat,
                spec["pos"],
                (0.0, 0.0, 0.0, 1.0),
                physicsClientId=client,
            )
            lookat_pos, _ = p.multiplyTransforms(
                link_pos,
                link_quat,
                spec["lookat"],
                (0.0, 0.0, 0.0, 1.0),
                physicsClientId=client,
            )
            cam_pos = list(cam_pos)
            lookat_pos = list(lookat_pos)
        else:
            cam_pos = list(spec["pos"])
            lookat_pos = list(spec["lookat"])

        view = p.computeViewMatrix(
            cameraEyePosition=cam_pos,
            cameraTargetPosition=lookat_pos,
            cameraUpVector=[0.0, 0.0, 1.0],
        )
        proj = p.computeProjectionMatrixFOV(
            fov=fov,
            aspect=float(width) / max(float(height), 1.0),
            nearVal=near,
            farVal=far,
        )
        # Hardware OpenGL is unstable on macOS when PyBullet GUI and offscreen sensor capture
        # are used in the same process. Use TinyRenderer there to avoid random segfaults.
        renderer = p.ER_TINY_RENDERER
        if sys.platform != "darwin" and not getattr(scene, "_show_viewer", False):
            renderer = p.ER_BULLET_HARDWARE_OPENGL

        _, _, rgba, depth, _ = p.getCameraImage(
            width=width,
            height=height,
            viewMatrix=view,
            projectionMatrix=proj,
            renderer=renderer,
            physicsClientId=client,
        )
        rgb = np.asarray(rgba, dtype=np.uint8).reshape(height, width, 4)[..., :3]
        out = {"rgb": rgb, "depth": None}
        if "depth" in spec.get("output", ("rgb",)):
            depth = np.asarray(depth, dtype=np.float32).reshape(height, width)
            metric = (far * near) / (far - (far - near) * depth)
            out["depth"] = metric
        return out
