"""
Genesis Backend implementation.
"""

from typing import Any, Dict, Optional

from unisis.engine.base_engine import BaseEngine
from unisis.engine.config import Device


class GenesisEngine(BaseEngine):
    """Genesis Backend"""

    def __init__(self):
        """Initialize Genesis Backend"""
        self._initialized = False
        self._genesis_module = None

    @property
    def name(self) -> str:
        """Backend name"""
        return "genesis"

    def _get_genesis_module(self):
        """Lazy import genesis module"""
        if self._genesis_module is None:
            try:
                import genesis as gs

                self._genesis_module = gs
            except ImportError as e:
                raise ImportError(f"Genesis module not available: {e}")
        return self._genesis_module

    def initialize(self, device: Device = Device.CPU, **kwargs) -> None:
        """Initialize Genesis backend. Device from Unisis enum is mapped to gs.cpu / gs.gpu."""
        gs = self._get_genesis_module()

        # Skip if already initialized
        if gs._initialized:
            self._initialized = True
            return

        # Unisis Device -> Genesis backend
        backend = gs.cpu if device == Device.CPU else gs.gpu
        gs.init(backend=backend, **kwargs)
        self._initialized = True

    def is_available(self) -> bool:
        """Check if Genesis is available"""
        try:
            self._get_genesis_module()
            return True
        except (ImportError, PermissionError, Exception):
            # Catch all exceptions, including import errors and permission errors
            return False

    def is_initialized(self) -> bool:
        """Check if already initialized"""
        if not self._initialized:
            return False

        try:
            gs = self._get_genesis_module()
            return gs._initialized
        except:
            return False

    def create_scene(self, **kwargs) -> Any:
        """
        Create Genesis scene

        Args:
            **kwargs: Scene creation parameters, passed to gs.Scene()

        Returns:
            Genesis Scene object
        """
        gs = self._get_genesis_module()

        # Create scene
        scene = gs.Scene(**kwargs)
        return scene

    def create_entity(
        self, scene: Any, entity_config: dict, set_pose: bool = True
    ) -> Any:
        """
        Create entity and add to scene

        Args:
            scene: Genesis scene object
            entity_config: Entity configuration dictionary
                - type: Entity type ('plane', 'box', 'sphere', 'cylinder', 'mjcf', 'urdf')
                - size: Size (only valid for box)
                - radius: Radius (only valid for sphere/cylinder)
                - height: Height (only valid for cylinder)
                - position: Initial position [x, y, z]
                - rotation: Initial rotation (quaternion) [w, x, y, z]
                - file: File path (only valid for mjcf/urdf)
                - Any other custom parameters will be passed to gs.morphs constructors
            set_pose: Whether to set position and rotation immediately (requires scene to be built)

        Returns:
            Created entity object
        """
        gs = self._get_genesis_module()

        entity_type = entity_config.get("type", "box")

        # Standard parameters that are handled specially (not passed to Genesis morphs)
        standard_params = {
            "type",
            "id",
            "position",
            "rotation",
            "euler",
            "velocity",
            "size",
            "radius",
            "height",
            "file",
            "gravity_compensation",
            "surface_color",
            "density",
            "rho",
            "use_fixed_base",  # PyBullet/Unisis convention; Genesis URDF morph does not accept it
        }
        gravity_compensation = entity_config.get("gravity_compensation")
        surface_color = entity_config.get("surface_color")

        # Extract position and rotation (if present) - these are converted to pos/quat
        # Genesis does not allow both euler and quat; use only one (euler takes precedence)
        pos = None
        quat = None
        euler = None
        if "position" in entity_config:
            pos = tuple(entity_config["position"])
        if "euler" in entity_config:
            euler = tuple(entity_config["euler"])
        elif "rotation" in entity_config:
            quat = tuple(entity_config["rotation"])

        # Extract all custom parameters (everything except standard params)
        custom_params = {
            k: v for k, v in entity_config.items() if k not in standard_params
        }

        # Create corresponding morph based on entity type, passing pos, quat/euler and custom params
        def _apply_pose(morph_kwargs):
            if pos is not None:
                morph_kwargs["pos"] = pos
            if euler is not None:
                morph_kwargs["euler"] = euler
            elif quat is not None:
                morph_kwargs["quat"] = quat

        if entity_type == "plane":
            morph_kwargs = custom_params.copy()
            _apply_pose(morph_kwargs)
            morph = gs.morphs.Plane(**morph_kwargs)
        elif entity_type == "box":
            size = entity_config.get("size", [1.0, 1.0, 1.0])
            morph_kwargs = custom_params.copy()
            morph_kwargs["size"] = size
            _apply_pose(morph_kwargs)
            morph = gs.morphs.Box(**morph_kwargs)
        elif entity_type == "sphere":
            radius = entity_config.get("radius", 0.5)
            morph_kwargs = custom_params.copy()
            morph_kwargs["radius"] = radius
            _apply_pose(morph_kwargs)
            morph = gs.morphs.Sphere(**morph_kwargs)
        elif entity_type == "cylinder":
            radius = entity_config.get("radius", 0.5)
            height = entity_config.get("height", 1.0)
            morph_kwargs = custom_params.copy()
            morph_kwargs["radius"] = radius
            morph_kwargs["height"] = height
            _apply_pose(morph_kwargs)
            morph = gs.morphs.Cylinder(**morph_kwargs)
        elif entity_type == "mjcf":
            file_path = entity_config.get("file")
            if not file_path:
                raise ValueError("MJCF entity requires 'file' in config")
            morph_kwargs = custom_params.copy()
            morph_kwargs["file"] = file_path
            _apply_pose(morph_kwargs)
            morph = gs.morphs.MJCF(**morph_kwargs)
        elif entity_type == "urdf":
            file_path = entity_config.get("file")
            if not file_path:
                raise ValueError("URDF entity requires 'file' in config")
            morph_kwargs = custom_params.copy()
            morph_kwargs["file"] = file_path
            _apply_pose(morph_kwargs)
            morph = gs.morphs.URDF(**morph_kwargs)
        else:
            raise ValueError(f"Unsupported entity type: {entity_type}")

        # Add entity to scene (box may use material/surface, e.g. target cube with gravity_compensation)
        if entity_type == "box" and (
            gravity_compensation is not None or surface_color is not None
        ):
            # Support custom density (rho), default 300, can be set via density or rho parameters
            default_rho = 300
            custom_rho = entity_config.get("density") or entity_config.get("rho")
            material_kw = {"rho": custom_rho if custom_rho is not None else default_rho}
            if gravity_compensation is not None:
                material_kw["gravity_compensation"] = float(gravity_compensation)
            material = gs.materials.Rigid(**material_kw)
            surface = (
                gs.surfaces.Default(color=tuple(surface_color))
                if surface_color is not None
                else gs.surfaces.Default()
            )
            entity = scene.add_entity(material=material, morph=morph, surface=surface)
        else:
            entity = scene.add_entity(morph)

        return entity

    def set_entity_pose(self, entity: Any, entity_config: dict) -> None:
        """
        Set entity position, rotation and velocity

        Args:
            entity: Entity object
            entity_config: Entity configuration dictionary
        """
        try:
            if "position" in entity_config:
                entity.set_pos(entity_config["position"])

            if "rotation" in entity_config:
                entity.set_quat(entity_config["rotation"])

            # Try to set velocity (if backend supports it)
            if "velocity" in entity_config:
                if hasattr(entity, "set_vel"):
                    entity.set_vel(entity_config["velocity"])
                elif hasattr(entity, "set_velocity"):
                    # Some entity types may have set_velocity method
                    entity.set_velocity(vel=entity_config["velocity"])
        except Exception as e:
            # Print warning but don't raise exception if setting fails
            print(f"Warning: Failed to set entity pose/velocity: {e}")

    def to_scene_kwargs(
        self,
        camera: Any = None,
        sim_options: Any = None,
        rigid_options: Any = None,
        show_viewer: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Convert Unisis config to Genesis create_scene kwargs (ViewerOptions, SimOptions, RigidOptions)."""
        import genesis as gs

        out = dict(kwargs)
        if camera is not None:
            res = getattr(camera, "res", None)
            vo = dict(
                camera_pos=camera.camera_pos,
                camera_lookat=camera.camera_lookat,
                camera_fov=camera.camera_fov,
                max_FPS=camera.max_FPS,
            )
            if res is not None:
                vo["res"] = res
            out["viewer_options"] = gs.options.ViewerOptions(**vo)
        if sim_options is not None:
            sim_kw = dict(dt=sim_options.dt, gravity=sim_options.gravity)
            if getattr(sim_options, "substeps", None) is not None:
                sim_kw["substeps"] = sim_options.substeps
            out["sim_options"] = gs.options.SimOptions(**sim_kw)
        if rigid_options is not None:
            rigid_kw = dict(
                iterations=rigid_options.iterations,
                ls_iterations=rigid_options.ls_iterations,
                noslip_iterations=rigid_options.noslip_iterations,
                constraint_timeconst=rigid_options.constraint_timeconst,
                tolerance=rigid_options.tolerance,
            )
            if getattr(rigid_options, "dt", None) is not None:
                rigid_kw["dt"] = rigid_options.dt
            if getattr(rigid_options, "constraint_solver", None) is not None:
                solver_name = rigid_options.constraint_solver
                rigid_kw["constraint_solver"] = getattr(
                    gs.constraint_solver, solver_name, solver_name
                )
            if getattr(rigid_options, "enable_collision", None) is not None:
                rigid_kw["enable_collision"] = rigid_options.enable_collision
            if getattr(rigid_options, "enable_joint_limit", None) is not None:
                rigid_kw["enable_joint_limit"] = rigid_options.enable_joint_limit
            if getattr(rigid_options, "max_collision_pairs", None) is not None:
                rigid_kw["max_collision_pairs"] = rigid_options.max_collision_pairs
            out["rigid_options"] = gs.options.RigidOptions(**rigid_kw)
        out["show_viewer"] = show_viewer
        # Disable Genesis underlying FPS flooding logs (Running at X.XX FPS)
        out["profiling_options"] = gs.options.ProfilingOptions(show_FPS=False)
        return out

    def get_state_collector(self) -> Optional[Any]:
        """Return Genesis state collector for Unity sync."""
        from unisis.engine.data.collectors.state_genesis import GenesisStateCollector
        from unisis.engine.entities.type import TypeRecognizer

        return GenesisStateCollector(TypeRecognizer())

    def get_mesh_collector(self, project_root: Optional[str] = None) -> Optional[Any]:
        """Return Genesis mesh collector for Unity sync."""
        from unisis.engine.data.collectors.mesh_genesis import GenesisMeshCollector
        from unisis.engine.entities.type import TypeRecognizer

        return GenesisMeshCollector(TypeRecognizer(), project_root=project_root)

    def add_entity_sensor(self, scene: Any, entity: Any, config: Dict[str, Any]) -> Any:
        """Add camera sensor attached to entity link. entity is Unisis BaseEntity with backend_entity set."""
        gs = self._get_genesis_module()
        be = getattr(entity, "backend_entity", None) or getattr(
            entity, "_backend_entity", None
        )
        if be is None:
            raise ValueError(
                "Entity has no backend_entity; add_entity_sensor must be called after create_scene"
            )
        entity_idx = getattr(be, "idx", None)
        if entity_idx is None:
            raise ValueError("Backend entity has no idx")
        link_name = config.get("link", "")
        if not link_name:
            raise ValueError("config['link'] (link name) is required")
        link_info = entity.get_link(link_name) if hasattr(entity, "get_link") else None
        if link_info is None:
            raise ValueError(
                f"Link '{link_name}' not found on entity (use entity.get_links() for names)"
            )
        link_idx_local = (
            link_info.get("index_local")
            if isinstance(link_info, dict)
            else getattr(link_info, "idx_local", None)
        )
        if link_idx_local is None:
            raise ValueError(f"Link '{link_name}' has no index_local")
        pos = tuple(config.get("pos", (0.05, 0.0, 0.02)))[:3]
        lookat = tuple(config.get("lookat", (0.2, 0.0, 0.0)))[:3]
        res = config.get("res", (320, 240))
        if isinstance(res, (list, tuple)) and len(res) >= 2:
            res = (int(res[0]), int(res[1]))
        else:
            res = (320, 240)
        fov = float(config.get("fov", 60.0))
        near = float(config.get("near", 0.05))
        far = float(config.get("far", 100.0))
        opts = gs.sensors.RasterizerCameraOptions(
            res=res,
            pos=pos,
            lookat=lookat,
            fov=fov,
            near=near,
            far=far,
            entity_idx=entity_idx,
            link_idx_local=int(link_idx_local),
        )
        sensor = scene.add_sensor(opts)
        return sensor

    def get_sensor_output(
        self, scene: Any, backend_sensor: Any, config: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Return current frame: rgb (H,W,3) and optionally depth (H,W)."""
        data = backend_sensor.read()
        rgb = data.rgb if hasattr(data, "rgb") else None
        if rgb is not None:
            if hasattr(rgb, "cpu"):
                rgb = rgb.cpu()
            if hasattr(rgb, "numpy"):
                rgb = rgb.numpy()
        out = {"rgb": rgb, "depth": None}
        depth = getattr(data, "depth", None)
        if depth is not None:
            if hasattr(depth, "cpu"):
                depth = depth.cpu()
            if hasattr(depth, "numpy"):
                depth = depth.numpy()
            out["depth"] = depth
        return out

    def add_scene_camera(self, scene: Any, config: Dict[str, Any]) -> Any:
        """Add scene-level camera (headless). Must be called before scene is built."""
        pos = tuple(config.get("pos", (0.0, -2.0, 1.0)))[:3]
        lookat = tuple(config.get("lookat", (0.0, 0.0, 0.5)))[:3]
        res = config.get("res", (320, 240))
        if isinstance(res, (list, tuple)) and len(res) >= 2:
            res = (int(res[0]), int(res[1]))
        else:
            res = (320, 240)
        fov = float(config.get("fov", 60.0))
        near = float(config.get("near", 0.05))
        far = float(config.get("far", 100.0))
        gui = config.get("GUI", False)
        cam = scene.add_camera(
            pos=pos,
            lookat=lookat,
            res=res,
            fov=fov,
            near=near,
            far=far,
            GUI=gui,
        )
        return cam

    def get_scene_camera_output(
        self, scene: Any, backend_camera: Any, config: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Get frame from scene camera via render()."""
        want_depth = "depth" in (config.get("output") or ("rgb",))
        result = backend_camera.render(rgb=True, depth=want_depth)
        if isinstance(result, (tuple, list)):
            rgb = result[0] if len(result) > 0 else None
            depth = result[1] if want_depth and len(result) > 1 else None
        else:
            rgb = result
            depth = None
        if rgb is not None:
            if hasattr(rgb, "cpu"):
                rgb = rgb.cpu()
            if hasattr(rgb, "numpy"):
                rgb = rgb.numpy()
        if depth is not None:
            if hasattr(depth, "cpu"):
                depth = depth.cpu()
            if hasattr(depth, "numpy"):
                depth = depth.numpy()
        return {"rgb": rgb, "depth": depth}

    def clear_scene_residual_state(self, scene: Any) -> None:
        """
        Clear residual physics state so that after reset_scene() the next step
        does not apply leftover state from before reset. Cleared state includes:

        - External forces/torques (apply_links_external_force): if the engine
          keeps them across steps, they would otherwise still be applied after
          pose/velocity restore and can push the robot or objects.
        - Any other RigidSolver buffers that persist per step (engine-specific).

        Uses RigidSolver clear API if available, otherwise zeros external force
        on all links known from scene entities.
        """
        if scene is None or not hasattr(scene, "sim"):
            return
        sim = getattr(scene, "sim", None)
        if sim is None:
            return
        rigid_solver = getattr(sim, "rigid_solver", None)
        if rigid_solver is None:
            # Try scene.sim.solvers and find RigidSolver
            try:
                gs = self._get_genesis_module()
                RigidSolver = getattr(
                    getattr(gs, "engine", None), "RigidSolver", None
                ) or getattr(gs, "RigidSolver", None)
                solvers = getattr(sim, "solvers", None) or []
                for s in solvers:
                    if RigidSolver is not None and isinstance(s, RigidSolver):
                        rigid_solver = s
                        break
            except Exception:
                pass
        if rigid_solver is None:
            return
        # Prefer engine clear API if available
        if hasattr(rigid_solver, "clear_external_forces"):
            try:
                rigid_solver.clear_external_forces()
                return
            except Exception:
                pass
        if hasattr(rigid_solver, "zero_external_forces"):
            try:
                rigid_solver.zero_external_forces()
                return
            except Exception:
                pass
        # Fallback: collect all link indices from scene entities and apply zero force
        try:
            import numpy as np
        except ImportError:
            return
        link_indices = []
        entities = (
            getattr(scene, "entities", None)
            or getattr(scene, "entity_refs", None)
            or []
        )
        for entity in entities:
            if not hasattr(entity, "links"):
                continue
            for link in entity.links:
                idx = getattr(link, "idx", None)
                if idx is not None:
                    link_indices.append(idx)
        if not link_indices:
            return
        n = len(link_indices)
        zero_force = np.zeros((n, 3), dtype=np.float64)
        try:
            rigid_solver.apply_links_external_force(
                force=zero_force,
                links_idx=link_indices,
                envs_idx=None,
                ref="link_com",
                local=False,
            )
        except Exception:
            # Some backends may expect a single (3,) force for all links
            try:
                rigid_solver.apply_links_external_force(
                    force=[0.0, 0.0, 0.0],
                    links_idx=link_indices,
                    envs_idx=None,
                    ref="link_com",
                    local=False,
                )
            except Exception:
                pass
