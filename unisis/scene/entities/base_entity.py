"""
Base Entity abstract class
Defines common interface for all Entities
"""

import copy
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence, Union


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
        # Skip rotation sync when euler was used (rotation is still the default identity
        # quaternion, and the backend already applied euler during morph creation)
        if self.euler is None or self._rotation != [1.0, 0.0, 0.0, 0.0]:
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
        except Exception:
            pass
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
        """Directly set joint positions (write to simulation state, such as MuJoCo's qpos/qvel). Implemented by subclasses; default no-op."""
        pass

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
        """Set DOF positions once (e.g. reset). Override in robot entity; default no-op."""
        pass

    def set_joint_gains(
        self,
        kp: Union[float, List[float]],
        kv: Union[float, List[float]],
        joint_indices_or_names: Optional[Union[List[int], List[str]]] = None,
    ) -> None:
        """Set PD gains for joints. Override in robot entity; default no-op."""
        pass

    def set_joint_force_range(
        self,
        lower: Union[float, List[float]],
        upper: Union[float, List[float]],
        joint_indices: Optional[List[int]] = None,
    ) -> None:
        """Set force/torque range for joints. Override in robot entity; default no-op."""
        pass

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
        Solve IK. Override in robot entity.

        Return contract (all backends):
        - If ``return_error`` is false (default): ``(q,)`` where ``q`` is a 1D ``numpy.ndarray``
          of joint positions for the controllable DOFs (same ordering as motor DOFs used by the solver).
        - If ``return_error`` is true: ``(q, err)`` where ``err`` is backend-specific (e.g. pose error vector).
        """
        raise NotImplementedError("inverse_kinematics not implemented for this entity")

    def get_link(self, link_name: str) -> Optional[Any]:
        """Backend link object by name (e.g. for IK). Override in robot entity; default None."""
        return None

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
