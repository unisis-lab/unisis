"""
Base Entity abstract class
Defines common interface for all Entities
"""

import copy
import logging
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

logger = logging.getLogger(__name__)


def _backend_query_errors() -> tuple[type[BaseException], ...]:
    errors: list[type[BaseException]] = [
        AttributeError,
        RuntimeError,
        TypeError,
        ValueError,
    ]
    genesis_mod = sys.modules.get("genesis")
    genesis_exc = getattr(genesis_mod, "GenesisException", None)
    if isinstance(genesis_exc, type) and issubclass(genesis_exc, BaseException):
        errors.append(genesis_exc)
    mujoco_mod = sys.modules.get("mujoco")
    mj_exc = getattr(mujoco_mod, "FatalError", None)
    if isinstance(mj_exc, type) and issubclass(mj_exc, BaseException):
        errors.append(mj_exc)
    return tuple(errors)


class BaseEntity(ABC):
    """Base Entity abstract class, defines common interface for all Entities"""

    def __init__(
        self,
        entity_id: str,
        entity_type: str,
        position: Optional[List[float]] = None,
        rotation: Optional[List[float]] = None,
        velocity: Optional[List[float]] = None,
        config: Optional[Dict[str, Any]] = None,
        backend_entity: Optional[Any] = None,
    ):
        """
        Initialize entity

        Args:
            entity_id: Entity unique identifier
            entity_type: Entity type ('plane', 'box', 'sphere', 'cylinder', 'mesh', 'mjcf', etc.)
            position: Initial position [x, y, z], defaults to [0, 0, 0]
            rotation: Initial rotation (quaternion) [w, x, y, z], defaults to [1, 0, 0, 0] (no rotation)
            velocity: Initial velocity [vx, vy, vz], defaults to [0, 0, 0]
            config: Entity configuration dictionary, contains type-specific parameters (e.g., size, radius, height, etc.)
            backend_entity: Underlying backend entity object, optional
        """
        self._id = entity_id
        self._type = entity_type
        self._position = position if position is not None else [0.0, 0.0, 0.0]
        self._rotation = rotation if rotation is not None else [1.0, 0.0, 0.0, 0.0]
        self._velocity = velocity if velocity is not None else [0.0, 0.0, 0.0]
        self._config = config if config is not None else {}
        self._backend_entity = backend_entity
        self._tags: Optional[List[str]] = (
            None  # Unisis tags, used for synchronization/filtering etc.; when not set, read config["tags"]
        )

        # Link and joint dynamic state storage
        # _links: {index_local: {position, rotation, velocity, force, torque}}
        # _joints: {name: {position, velocity}}
        self._links: Dict[int, Dict[str, List[float]]] = {}
        self._joints: Dict[str, Dict[str, float]] = {}

        # Snapshot of initial state for reset_scene (filled after build_scene)
        self._initial_position: Optional[List[float]] = None
        self._initial_rotation: Optional[List[float]] = None
        self._initial_velocity: Optional[List[float]] = None
        self._initial_joints: Optional[Dict[str, Dict[str, float]]] = None
        self._initial_links: Optional[Dict[int, Dict[str, List[float]]]] = None
        # When False, rotation was configured via YAML euler and morph/build applied it;
        # wrapper quat may still be the default until update_from_backend / snapshot restore.
        self._rotation_authoritative = self.euler is None

        # Validate dimensions of position, rotation and velocity
        if len(self._position) != 3:
            raise ValueError(
                f"Position must be a 3D vector [x, y, z], got {len(self._position)} elements"
            )
        if len(self._rotation) != 4:
            raise ValueError(
                f"Rotation must be a quaternion [w, x, y, z], got {len(self._rotation)} elements"
            )
        if len(self._velocity) != 3:
            raise ValueError(
                f"Velocity must be a 3D vector [vx, vy, vz], got {len(self._velocity)} elements"
            )

    @property
    def id(self) -> str:
        """Get entity ID"""
        return self._id

    @property
    def type(self) -> str:
        """Get entity type"""
        return self._type

    @property
    def position(self) -> List[float]:
        """Get entity position [x, y, z]"""
        return self._position.copy()

    @property
    def rotation(self) -> List[float]:
        """Get entity rotation (quaternion) [w, x, y, z]"""
        return self._rotation.copy()

    @property
    def velocity(self) -> List[float]:
        """Get entity velocity [vx, vy, vz]"""
        return self._velocity.copy()

    @property
    def config(self) -> Dict[str, Any]:
        """Get entity configuration"""
        return self._config.copy()

    @property
    def euler(self) -> Optional[List[float]]:
        """
        Get entity rotation in Euler angles [rx, ry, rz] (degrees) if configured.

        This is a convenience accessor for the optional 'euler' field stored in
        the entity configuration. It does not affect the primary quaternion
        rotation stored in `rotation`.
        """
        raw = self._config.get("euler")
        if raw is None:
            return None
        # Support list/tuple/array-like
        if hasattr(raw, "tolist"):
            raw = raw.tolist()
        if isinstance(raw, (list, tuple)):
            return [float(x) for x in raw]
        # Fallback: single value
        return [float(raw)]

    def set_euler(self, euler: List[float]) -> None:
        """
        Set entity rotation in Euler angles [rx, ry, rz] (degrees).

        This writes to the 'euler' field in the configuration dictionary.
        Backends that support Euler rotation (e.g. Genesis morphs) can consume
        this field via the forwarded config.
        """
        if len(euler) != 3:
            raise ValueError(
                f"Euler rotation must be a 3D vector [rx, ry, rz], got {len(euler)} elements"
            )
        self._config["euler"] = [float(x) for x in euler]

    @property
    def tags(self) -> List[str]:
        """Unisis tag list; when not explicitly set, read from config['tags']."""
        if self._tags is not None:
            return list(self._tags)
        raw = self._config.get("tags")
        if not raw:
            return []
        return list(raw) if isinstance(raw, (list, tuple)) else [raw]

    def set_tags(self, tags: List[str]) -> None:
        """Set Unisis tags (will sync with state to Unity etc.)."""
        self._tags = list(tags)

    @property
    def backend_entity(self) -> Optional[Any]:
        """Get underlying backend entity object"""
        return self._backend_entity

    def set_position(self, position: List[float]) -> None:
        """
        Set entity position (and sync to backend when bound).
        Application layer only needs to call this; no need to call sync_to_backend().
        """
        if len(position) != 3:
            raise ValueError(
                f"Position must be a 3D vector [x, y, z], got {len(position)} elements"
            )
        self._position = list(position)
        self._sync_position_to_backend(self._position)

    def set_rotation(self, rotation: List[float]) -> None:
        """
        Set entity rotation (quaternion) (and sync to backend when bound).
        """
        if len(rotation) != 4:
            raise ValueError(
                f"Rotation must be a quaternion [w, x, y, z], got {len(rotation)} elements"
            )
        self._rotation = list(rotation)
        self._rotation_authoritative = True
        self._sync_rotation_to_backend(self._rotation)

    def set_velocity(self, velocity: List[float]) -> None:
        """
        Set entity velocity (and sync to backend when bound).
        """
        if len(velocity) != 3:
            raise ValueError(
                f"Velocity must be a 3D vector [vx, vy, vz], got {len(velocity)} elements"
            )
        self._velocity = list(velocity)
        self._sync_velocity_to_backend(self._velocity)

    def sync_to_backend(self):
        """Sync entity state to backend (position, rotation, velocity, links, joints)"""
        self._sync_position_to_backend(self._position)
        if self._rotation_authoritative:
            self._sync_rotation_to_backend(self._rotation)
        self._sync_velocity_to_backend(self._velocity)
        self._sync_links_to_backend()
        self._sync_joints_to_backend()

    def save_initial_state(self) -> None:
        """
        Snapshot current pose, velocity, joints and links as the initial state for reset_scene.
        Called by Unisis at the end of build_scene so that reset_scene can restore without
        re-sending mesh or restarting the network; the next step() will sync state to Unity as usual.
        """
        self._initial_position = list(self._position)
        self._initial_rotation = list(self._rotation)
        self._initial_velocity = list(self._velocity)
        self._initial_joints = copy.deepcopy(self._joints)
        self._initial_links = copy.deepcopy(self._links)
        self._rotation_authoritative = True

    def restore_initial_state(self) -> None:
        """
        Restore pose, velocity, joints and links from the initial snapshot.
        Does nothing if save_initial_state has not been called (e.g. entity added after build).
        Caller should call sync_to_backend() after this so the backend (e.g. Genesis) is updated.
        """
        if self._initial_position is None:
            return
        self._position = list(self._initial_position)
        self._rotation = list(self._initial_rotation)
        self._velocity = list(self._initial_velocity)
        self._joints = (
            copy.deepcopy(self._initial_joints) if self._initial_joints else {}
        )
        self._links = copy.deepcopy(self._initial_links) if self._initial_links else {}
        self._rotation_authoritative = True

    @abstractmethod
    def _sync_position_to_backend(self, position: List[float]) -> None:
        """
        Sync position to backend entity (implemented by subclasses)

        Args:
            position: Position [x, y, z]
        """
        pass

    @abstractmethod
    def _sync_rotation_to_backend(self, rotation: List[float]) -> None:
        """
        Sync rotation to backend entity (implemented by subclasses)

        Args:
            rotation: Rotation (quaternion) [w, x, y, z]
        """
        pass

    @abstractmethod
    def _sync_velocity_to_backend(self, velocity: List[float]) -> None:
        """
        Sync velocity to backend entity (implemented by subclasses)

        Args:
            velocity: Velocity [vx, vy, vz]
        """
        pass

    @abstractmethod
    def update_from_backend(self) -> None:
        """
        Update position, rotation, velocity, links and joints information from underlying backend entity
        Subclasses implement specific sync logic
        """
        pass

    # Link and joint access methods

    def get_links(self) -> List[Dict[str, Any]]:
        """
        Get all link information (including static config from backend and dynamic state)

        Returns:
            List[Dict]: Link information list, each dict contains:
                - index_local: Local index
                - index_global: Global index (if available)
                - name: Link name (if available)
                - position: Position [x, y, z] (dynamic state)
                - rotation: Rotation [w, x, y, z] (dynamic state)
                - velocity: Velocity [vx, vy, vz] (dynamic state, if available)
                - force: Force [fx, fy, fz] (dynamic state, if available)
                - torque: Torque [tx, ty, tz] (dynamic state, if available)
        """
        return self._get_links_impl()

    def resolve_preferred_link_name(
        self,
        candidates: Sequence[str],
        fallback: str,
        *,
        asset_link_names: Optional[Sequence[str]] = None,
    ) -> str:
        """
        Pick the first name in ``candidates`` that exists on the built entity (``get_links()``),
        else the first that appears in ``asset_link_names`` (e.g. URDF link list), else ``fallback``.
        Some backends omit or merge asset links; prefer names reported after ``create_scene``.
        """
        names_built: set = set()
        try:
            for L in self.get_links():
                n = L.get("name")
                if n:
                    names_built.add(str(n))
        except _backend_query_errors() as exc:
            logger.debug("BaseEntity get_links name probe skipped: %s", exc)
        if names_built:
            for c in candidates:
                if c in names_built:
                    return c
        if asset_link_names:
            for c in candidates:
                if c in asset_link_names:
                    return c
        return fallback

    def get_joints(self) -> List[Dict[str, Any]]:
        """
        Get all joint information (including static config from backend and dynamic state)

        Returns:
            List[Dict]: Joint information list, each dict contains:
                - name: Joint name
                - parent_link: Parent link index (if available)
                - child_link: Child link index (if available)
                - dof_index: DOF index (if available)
                - limits: Joint limits [lower, upper] (if available)
                - anchor_position: Anchor position [x, y, z] (if available)
                - anchor_axis: Anchor axis [x, y, z] (if available)
                - position: Current joint position/angle (dynamic state)
                - velocity: Joint velocity (dynamic state, if available)
        """
        return self._get_joints_impl()

    def get_link(self, link_id: Union[int, str]) -> Optional[Dict[str, Any]]:
        """
        Get link information by index or name

        Args:
            link_id: Link index (int) or name (str)

        Returns:
            Dict: Link information, or None if not found
        """
        links = self.get_links()
        if isinstance(link_id, int):
            for link in links:
                if link.get("index_local") == link_id:
                    return link
        else:
            for link in links:
                if link.get("name") == link_id:
                    return link
        return None

    def get_joint(self, joint_name: str) -> Optional[Dict[str, Any]]:
        """
        Get joint information by name

        Args:
            joint_name: Joint name

        Returns:
            Dict: Joint information, or None if not found
        """
        joints = self.get_joints()
        for joint in joints:
            if joint.get("name") == joint_name:
                return joint
        return None

    def get_pos(self) -> Any:
        """Current world position as a numpy array when possible."""
        if self._backend_entity is not None:
            try:
                self.update_from_backend()
            except _backend_query_errors() as exc:
                logger.debug("BaseEntity get_pos sync skipped: %s", exc)
        try:
            import numpy as np

            return np.asarray(self._position, dtype=np.float64)
        except Exception:
            return list(self._position)

    def get_quat(self) -> Any:
        """Current world orientation quaternion (w, x, y, z)."""
        if self._backend_entity is not None:
            try:
                self.update_from_backend()
            except _backend_query_errors() as exc:
                logger.debug("BaseEntity get_quat sync skipped: %s", exc)
        try:
            import numpy as np

            return np.asarray(self._rotation, dtype=np.float64)
        except Exception:
            return list(self._rotation)

    def get_pose(self) -> Tuple[Any, Any]:
        """Current world pose as ``(position, quaternion)``."""
        return self.get_pos(), self.get_quat()

    def get_link_pose(self, link_id: Union[int, str]) -> Tuple[Any, Any]:
        """Best-effort world pose lookup for a link."""
        link = self.get_link(link_id)
        if link is None:
            raise ValueError(f"Link {link_id!r} not found")

        if isinstance(link, dict):
            pos = link.get("position")
            quat = link.get("rotation")
            if pos is None or quat is None:
                raise ValueError(f"Link {link_id!r} does not expose pose data")
            return pos, quat

        if hasattr(link, "get_pos") and hasattr(link, "get_quat"):
            return link.get_pos(), link.get_quat()

        if hasattr(link, "position") and hasattr(link, "rotation"):
            return getattr(link, "position"), getattr(link, "rotation")

        raise ValueError(f"Link {link_id!r} does not expose pose data")

    def get_joint_state_value(self, joint_name: str) -> Dict[str, Any]:
        """Best-effort normalized joint state dictionary."""
        joint = self.get_joint(joint_name)
        if joint is None:
            raise ValueError(f"Joint {joint_name!r} not found")

        if isinstance(joint, dict):
            limits = joint.get("limits")
            lower = upper = None
            if isinstance(limits, (list, tuple)) and len(limits) >= 2:
                lower, upper = limits[0], limits[1]
            return {
                "angle": joint.get("position"),
                "velocity": joint.get("velocity"),
                "limit_lower": lower,
                "limit_upper": upper,
            }

        state = {
            "angle": None,
            "velocity": None,
            "limit_lower": None,
            "limit_upper": None,
        }
        for attr in ("pos", "position", "qpos"):
            if hasattr(joint, attr):
                state["angle"] = getattr(joint, attr)
                break
        for attr in ("vel", "velocity", "qvel"):
            if hasattr(joint, attr):
                state["velocity"] = getattr(joint, attr)
                break
        limits = getattr(joint, "dofs_limit", None)
        if limits is not None:
            try:
                if hasattr(limits, "cpu"):
                    limits = limits.cpu().numpy()
                if hasattr(limits, "numpy"):
                    limits = limits.numpy()
                if len(limits) > 0:
                    pair = limits[0] if hasattr(limits[0], "__len__") else limits
                    if len(pair) >= 2:
                        state["limit_lower"] = pair[0]
                        state["limit_upper"] = pair[1]
            except _backend_query_errors() as exc:
                logger.debug("BaseEntity joint limit lookup skipped: %s", exc)
        return state

    def get_joint_limit_value(self, joint_name: str) -> Tuple[Any, Any]:
        state = self.get_joint_state_value(joint_name)
        return state.get("limit_lower"), state.get("limit_upper")

    def has_collision(self) -> bool:
        """Best-effort collision query for the current entity."""
        backend_entity = self._backend_entity
        if backend_entity is None or not hasattr(backend_entity, "detect_collision"):
            return False
        try:
            return bool(backend_entity.detect_collision())
        except Exception:
            return False

    def get_contacts_with(self, other: "BaseEntity") -> Any:
        """Best-effort contact query with another entity."""
        backend_entity = self._backend_entity
        other_backend = getattr(other, "_backend_entity", None)
        if backend_entity is None or other_backend is None:
            return None
        if not hasattr(backend_entity, "get_contacts"):
            return None
        try:
            return backend_entity.get_contacts(
                with_entity=other_backend,
                exclude_self_contact=False,
            )
        except Exception:
            return None

    def get_trimesh(self, prefer_visual: bool = True) -> Any:
        """Best-effort trimesh extraction in the entity-local frame.

        Genesis stores mesh vertices in a geom frame and the geom transform in its
        parent link frame.  For nested MJCF/URDF assets (for example LIBERO
        ``akita_black_bowl`` has a visual body offset from the freejoint body),
        applying only ``geom.init_pos/init_quat`` drops the link/body transform and
        shifts the reconstructed mesh toward the entity root.  Grasp synthesis uses
        this mesh in the entity-local frame, so we first compose
        ``T_entity^-1 * T_link * T_geom`` when link information is available.
        """
        try:
            import trimesh
        except ImportError as exc:
            raise ImportError("trimesh is required to extract entity geometry") from exc
        import numpy as np

        backend_entity = self._backend_entity

        def _as_pose_array(value: Any, length: int, default: list[float]) -> Any:
            import numpy as np

            if value is None:
                return np.asarray(default, dtype=np.float64)
            if hasattr(value, "detach"):
                value = value.detach()
            if hasattr(value, "cpu"):
                value = value.cpu()
            if hasattr(value, "numpy"):
                value = value.numpy()
            arr = np.asarray(value, dtype=np.float64)
            if arr.ndim > 1:
                arr = arr.reshape(-1, arr.shape[-1])[0]
            arr = arr.reshape(-1)
            out = np.asarray(default, dtype=np.float64)
            out[: min(length, arr.size)] = arr[: min(length, arr.size)]
            return out

        def _geom_iter(container: Any) -> list[Any]:
            visual = list(getattr(container, "vgeoms", []) or [])
            collision = list(getattr(container, "geoms", []) or [])
            return visual if prefer_visual and visual else collision

        def _geom_trimesh(geom: Any) -> Any:
            mesh = getattr(geom, "trimesh", None)
            if mesh is None:
                return None
            if isinstance(mesh, trimesh.Scene):
                mesh = mesh.dump(concatenate=True)
            return mesh.copy()

        def _geom_init_tf(geom: Any) -> Any:
            init_pos = _as_pose_array(getattr(geom, "init_pos", None), 3, [0.0, 0.0, 0.0])
            init_quat = _as_pose_array(getattr(geom, "init_quat", None), 4, [1.0, 0.0, 0.0, 0.0])
            return self._make_transform(init_pos, init_quat)

        if backend_entity is not None and hasattr(backend_entity, "links"):
            meshes = []
            entity_tf = self._make_transform(self.get_pos(), self.get_quat())
            entity_tf_inv = np.linalg.inv(entity_tf)

            for link in list(getattr(backend_entity, "links", []) or []):
                geom_candidates = _geom_iter(link)
                if not geom_candidates:
                    continue

                try:
                    link_pos = link.get_pos(relative=False)
                    link_quat = link.get_quat(relative=False)
                    link_tf = self._make_transform(
                        _as_pose_array(link_pos, 3, [0.0, 0.0, 0.0]),
                        _as_pose_array(link_quat, 4, [1.0, 0.0, 0.0, 0.0]),
                    )
                    link_tf_entity = entity_tf_inv @ link_tf
                except Exception:
                    link_tf_entity = np.eye(4, dtype=np.float64)

                for geom in geom_candidates:
                    mesh = _geom_trimesh(geom)
                    if mesh is None:
                        continue
                    mesh.apply_transform(link_tf_entity @ _geom_init_tf(geom))
                    meshes.append(mesh)
            if meshes:
                return trimesh.util.concatenate(meshes)

        geom_candidates = _geom_iter(backend_entity) if backend_entity is not None else []
        if geom_candidates:
            meshes = []
            for geom in geom_candidates:
                mesh = _geom_trimesh(geom)
                if mesh is None:
                    continue
                mesh.apply_transform(_geom_init_tf(geom))
                meshes.append(mesh)
            if meshes:
                return trimesh.util.concatenate(meshes)

        entity_type = str(self._type).lower()
        if entity_type == "box":
            size = self._config.get("size") or [1.0, 1.0, 1.0]
            mesh = trimesh.creation.box(extents=size)
        elif entity_type == "cylinder":
            radius = float(self._config.get("radius", 0.5))
            height = float(self._config.get("height", 1.0))
            mesh = trimesh.creation.cylinder(radius=radius, height=height)
        elif entity_type == "sphere":
            radius = float(self._config.get("radius", 0.5))
            mesh = trimesh.creation.icosphere(radius=radius)
        elif entity_type == "mesh":
            file_path = self._config.get("file")
            if not isinstance(file_path, str):
                raise ValueError(f"Entity {self._id!r} has no mesh file configured")
            path = Path(file_path).expanduser()
            mesh = trimesh.load(path, force="mesh")
            if isinstance(mesh, trimesh.Scene):
                mesh = mesh.dump(concatenate=True)
            scale = self._config.get("scale")
            if scale is not None:
                mesh = mesh.copy()
                mesh.apply_scale(scale)
        else:
            raise ValueError(
                f"Entity {self._id!r} of type {self._type!r} cannot provide a trimesh"
            )

        return mesh.copy()

    @staticmethod
    def _make_transform(position: Any, rotation: Any) -> Any:
        import numpy as np

        pos = np.asarray(position, dtype=np.float64).reshape(-1)
        quat = np.asarray(rotation, dtype=np.float64).reshape(-1)
        quat = quat / np.linalg.norm(quat)
        w, x, y, z = quat
        rot = np.array(
            [
                [
                    1.0 - 2.0 * (y * y + z * z),
                    2.0 * (x * y - z * w),
                    2.0 * (x * z + y * w),
                ],
                [
                    2.0 * (x * y + z * w),
                    1.0 - 2.0 * (x * x + z * z),
                    2.0 * (y * z - x * w),
                ],
                [
                    2.0 * (x * z - y * w),
                    2.0 * (y * z + x * w),
                    1.0 - 2.0 * (x * x + y * y),
                ],
            ],
            dtype=np.float64,
        )
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = rot
        transform[:3, 3] = pos[:3]
        return transform

    def get_link_joints(self, link_id: Union[int, str]) -> List[Dict[str, Any]]:
        """
        Get all joints connected to a specific link

        Args:
            link_id: Link index (int) or name (str)

        Returns:
            List[Dict]: Joint information list
        """
        link = self.get_link(link_id)
        if link is None:
            return []

        link_idx = link.get("index_local")
        if link_idx is None:
            return []

        # Find all joints connected to this link
        connected_joints = []
        joints = self.get_joints()
        for joint in joints:
            if (
                joint.get("parent_link") == link_idx
                or joint.get("child_link") == link_idx
            ):
                connected_joints.append(joint)

        return connected_joints

    def set_link_position(
        self, link_id: Union[int, str], position: List[float]
    ) -> None:
        """
        Set link position

        Args:
            link_id: Link index (int) or name (str)
            position: Position [x, y, z]
        """
        if len(position) != 3:
            raise ValueError(
                f"Position must be a 3D vector [x, y, z], got {len(position)} elements"
            )
        link = self.get_link(link_id)
        if link is None:
            raise ValueError(f"Link {link_id} not found")
        link_idx = link.get("index_local")
        if link_idx is None:
            raise ValueError(f"Link {link_id} has no index_local")
        if link_idx not in self._links:
            self._links[link_idx] = {}
        self._links[link_idx]["position"] = list(position)

    def set_link_rotation(
        self, link_id: Union[int, str], rotation: List[float]
    ) -> None:
        """
        Set link rotation

        Args:
            link_id: Link index (int) or name (str)
            rotation: Rotation (quaternion) [w, x, y, z]
        """
        if len(rotation) != 4:
            raise ValueError(
                f"Rotation must be a quaternion [w, x, y, z], got {len(rotation)} elements"
            )
        link = self.get_link(link_id)
        if link is None:
            raise ValueError(f"Link {link_id} not found")
        link_idx = link.get("index_local")
        if link_idx is None:
            raise ValueError(f"Link {link_id} has no index_local")
        if link_idx not in self._links:
            self._links[link_idx] = {}
        self._links[link_idx]["rotation"] = list(rotation)

    def set_joint_position(self, joint_name: str, position: float) -> None:
        """
        Set joint position/angle

        Args:
            joint_name: Joint name
            position: Joint position/angle
        """
        if joint_name not in self._joints:
            self._joints[joint_name] = {}
        self._joints[joint_name]["position"] = float(position)

    def set_joint_positions(
        self,
        q: Any,
        joint_indices: Optional[List[int]] = None,
        joint_names: Optional[List[str]] = None,
    ) -> None:
        """Directly set joint positions (write to simulation state, such as MuJoCo's qpos/qvel). Implemented by subclasses; unsupported backends raise NotImplementedError."""
        raise NotImplementedError(
            "set_joint_positions is not supported by this backend"
        )

    # Abstract methods for subclasses to implement

    @abstractmethod
    def _get_links_impl(self) -> List[Dict[str, Any]]:
        """
        Get all link information (implemented by subclasses)
        Should combine static config from backend with dynamic state from self._links

        Returns:
            List[Dict]: Link information list
        """
        pass

    @abstractmethod
    def _get_joints_impl(self) -> List[Dict[str, Any]]:
        """
        Get all joint information (implemented by subclasses)
        Should combine static config from backend with dynamic state from self._joints

        Returns:
            List[Dict]: Joint information list
        """
        pass

    @abstractmethod
    def _sync_links_to_backend(self) -> None:
        """
        Sync link dynamic state to backend entity (implemented by subclasses)
        """
        pass

    @abstractmethod
    def _sync_joints_to_backend(self) -> None:
        """
        Sync joint dynamic state to backend entity (implemented by subclasses)
        """
        pass

    # --- Robot / engine-agnostic control API (optional; override in backend entity) ---

    def get_backend_index(self) -> Optional[int]:
        """Backend entity index (e.g. scene.entities idx). Default: from backend_entity.idx if present."""
        if self._backend_entity is None:
            return None
        return getattr(self._backend_entity, "idx", None)

    def get_joint_count(self) -> int:
        """Number of DOFs/joints. Override in robot entity; default 0."""
        return 0

    def get_joint_names(self) -> List[str]:
        """Joint names in entity order (from get_joints()). Default: names from _get_joints_impl."""
        return [j["name"] for j in self.get_joints() if j.get("name")]

    def get_joint_indices(self, joint_names: Optional[List[str]] = None) -> List[int]:
        """DOF indices for given joint names, or all arm DOFs if None. Override in robot entity."""
        return []

    def get_orientation_quat(self) -> Any:
        """Body orientation as quaternion (w,x,y,z). Override in rigid entity."""
        raise NotImplementedError("get_orientation_quat not implemented")

    def get_angular_velocity_world(self) -> Any:
        """Angular velocity in world frame. Override in rigid entity."""
        raise NotImplementedError("get_angular_velocity_world not implemented")

    def get_dof_positions(self, joint_indices: Optional[List[int]] = None) -> Any:
        """Joint positions for given DOF indices (same order). Override in robot entity."""
        raise NotImplementedError("get_dof_positions not implemented")

    def get_dof_velocities(self, joint_indices: Optional[List[int]] = None) -> Any:
        """Joint velocities for given DOF indices. Override in robot entity."""
        raise NotImplementedError("get_dof_velocities not implemented")

    def set_dofs_position(
        self,
        position: Union[List[float], Any],
        joint_indices: Optional[List[int]] = None,
    ) -> None:
        """Set DOF positions once (e.g. reset). Override in robot entity; unsupported backends raise NotImplementedError."""
        raise NotImplementedError("set_dofs_position is not supported by this backend")

    def set_joint_gains(
        self,
        kp: Union[float, List[float]],
        kv: Union[float, List[float]],
        joint_indices_or_names: Optional[Union[List[int], List[str]]] = None,
    ) -> None:
        """Set PD gains for joints. Override in robot entity; unsupported backends raise NotImplementedError."""
        raise NotImplementedError("set_joint_gains is not supported by this backend")

    def set_joint_force_range(
        self,
        lower: Union[float, List[float]],
        upper: Union[float, List[float]],
        joint_indices: Optional[List[int]] = None,
    ) -> None:
        """Set force/torque range for joints. Override in robot entity; unsupported backends raise NotImplementedError."""
        raise NotImplementedError(
            "set_joint_force_range is not supported by this backend"
        )

    def control_joint_positions(
        self, q: Union[List[float], Any], joint_indices: Optional[List[int]] = None
    ) -> None:
        """Command joint positions (and optionally which DOFs). Override in robot entity."""
        raise NotImplementedError(
            "control_joint_positions not implemented for this entity"
        )

    def control_joint_forces(
        self, f: Union[List[float], Any], joint_indices: Optional[List[int]] = None
    ) -> None:
        """
        Command joint forces/torques (and optionally which DOFs).

        Backends interpret this as force/torque control on the specified DOFs.
        Override in robot entity.
        """
        raise NotImplementedError(
            "control_joint_forces not implemented for this entity"
        )

    def inverse_kinematics(
        self,
        target_pos: List[float],
        ee_link_name: str,
        target_quat: Optional[List[float]] = None,
        **kwargs: Any,
    ) -> tuple:
        """
        Solve IK without changing live positions, velocities, or control targets,
        including when a seed is supplied or the query fails. Override in robot entity.

        Return contract (all backends):
        - If ``return_error`` is false (default): ``(q,)`` where ``q`` is a 1D ``numpy.ndarray``
          of joint positions for the controllable DOFs (same ordering as motor DOFs used by the solver).
        - If ``return_error`` is true: ``(q, err)`` where ``err`` is backend-specific (e.g. pose error vector).
        """
        raise NotImplementedError("inverse_kinematics not implemented for this entity")

    def get_link_orientation_quat(self, link_name: str) -> Any:
        """Link orientation as quaternion (w,x,y,z), numpy float32. Override in rigid entity."""
        raise NotImplementedError("get_link_orientation_quat not implemented")

    def get_link_angular_velocity(self, link_name: str) -> Any:
        """Link angular velocity in world frame (3,), numpy float32. Override in rigid entity."""
        raise NotImplementedError("get_link_angular_velocity not implemented")

    def zero_all_dofs_velocity(self, **kwargs: Any) -> None:
        """Zero all DOF velocities (e.g. stop movement). Override in robot entity; default no-op."""
        pass

    def set_backend_entity(self, backend_entity: Any) -> None:
        """
        Set underlying backend entity object

        Args:
            backend_entity: Underlying backend entity object
        """
        self._backend_entity = backend_entity

    def update_config(self, config: Dict[str, Any]) -> None:
        """
        Update entity configuration

        Args:
            config: Configuration dictionary, will be merged with existing configuration
        """
        self._config.update(config)

    def get_config_value(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value

        Args:
            key: Configuration key
            default: Default value

        Returns:
            Configuration value or default value
        """
        return self._config.get(key, default)

    def __repr__(self) -> str:
        """Return string representation of entity"""
        return f"{self.__class__.__name__}(id='{self._id}', type='{self._type}', position={self._position}, rotation={self._rotation}, velocity={self._velocity})"

    def __str__(self) -> str:
        """Return string representation of entity"""
        return self.__repr__()
