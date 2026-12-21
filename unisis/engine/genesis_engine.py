"""
Genesis Backend implementation.
"""
import logging
import warnings
from typing import Any, Dict, Optional

from unisis.engine.base_engine import BaseEngine
from unisis.engine.config import Device
from unisis.engine.genesis_helpers import (  # noqa: F401
    _RIGID_MATERIAL_PARAMS,
    _SURFACE_TEXTURE_SPECS,
    _apply_robot_adapter_defaults,
    _apply_yaml_fixed_prop,
    _collect_rigid_material_kwargs,
    _create_textured_box_mesh,
    _genesis_backend_errors,
    _guard_viewer_keybinds,
    _is_robot_entity,
    _normalize_mesh_scale,
    _normalize_surface_color,
    _plane_size_from_entity_config,
    _prepare_fixed_mjcf_for_genesis,
    _surface_from_entity_config,
)
from unisis.engine.genesis_sensors import _GenesisSensorMixin
from unisis.engine.genesis_state import _GenesisStateMixin

logger = logging.getLogger(__name__)


class GenesisEngine(_GenesisSensorMixin, _GenesisStateMixin, BaseEngine):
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
                raise ImportError(f"Genesis module not available: {e}") from e
        return self._genesis_module

    def initialize(self, device: Device = Device.CPU, **kwargs) -> None:
        """Initialize Genesis backend. Device from Unisis enum is mapped to gs.cpu / gs.gpu."""
        gs = self._get_genesis_module()

        # Skip if already initialized
        if gs._initialized:
            active_backend = getattr(gs, "backend", None)
            requested_cpu = device == Device.CPU
            if active_backend is not None and (active_backend == gs.cpu) != requested_cpu:
                warnings.warn(
                    f"Genesis is already initialized on {active_backend}; ignoring requested device {device.value}.",
                    UserWarning,
                    stacklevel=2,
                )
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
        except _genesis_backend_errors(ImportError):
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
        _guard_viewer_keybinds()

        # Create scene
        scene = gs.Scene(**kwargs)

        # Mouse drag only. The ImGui control panel is not attached.
        if scene.viewer is not None:
            scene.viewer.add_plugin(
                gs.vis.viewer_plugins.MouseInteractionPlugin(
                    use_force=True,  # False = set position, True = spring force
                    color=(0.1, 0.6, 0.8, 0.6),  # rgba
                )
            )

        return scene

    def create_entity(
        self, scene: Any, entity_config: dict, set_pose: bool = True
    ) -> Any:
        """
        Create entity and add to scene

        Args:
            scene: Genesis scene object
            entity_config: Entity configuration dictionary
                - type: Entity type ('plane', 'box', 'sphere', 'cylinder', 'mesh', 'mjcf', 'urdf', 'usd')
                - size: Size (only valid for box)
                - radius: Radius (only valid for sphere/cylinder)
                - height: Height (only valid for cylinder)
                - position: Initial position [x, y, z]
                - rotation: Initial rotation (quaternion) [w, x, y, z]
                - file: File path (mjcf/urdf/mesh: .obj, .stl, .glb, .gltf)
                - surface_color: Optional RGB ``[r, g, b]`` (0–1). If omitted or invalid, mesh/box uses
                  ``gs.surfaces.Default()`` without a preset diffuse so GLB/GLTF embedded materials apply.
                - surface_texture: Optional diffuse texture path for a primitive or mesh.
                - surface_normal_texture / surface_roughness_texture / surface_specular_texture:
                  Optional linear PBR texture paths.
                - scale (mesh only): uniform number, or ``[sx, sy, sz]`` for non-uniform scaling.
                - rho / density: Rigid-body density; optional, defaults when using material branch.
                - sdf_cell_size / sdf_min_res / sdf_max_res: Rigid material SDF grid controls, passed to Genesis.
                - material: Genesis material instance (e.g. FEM.Elastic or SPH.Liquid),
                  or the existing rigid-material configuration dictionary.
                - watertighten: FileMorph collision preprocess (0–8, or null); passed to Genesis when set.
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
            # Nested YAML materials are handled by Unisis, not Genesis morphs.
            "material",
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
            "surface_texture",
            "surface_normal_texture",
            "surface_roughness_texture",
            "surface_specular_texture",
            "density",
            "rho",
            "mass",
            # Not a gs.morphs.Mesh field in current Genesis. Kept on the entity config only.
            "friction",
            "friction_torsional",
            "friction_rolling",
            "restitution",
            "kinematic",
            "group_by_material",
            "tags",
            "sdf_cell_size",
            "sdf_min_res",
            "sdf_max_res",
            "use_fixed_base",  # Mapped to gs.morphs.URDF ``fixed`` for type urdf (see below)
            # gs.morphs.Mesh optional kwargs (passed when type == mesh)
            "scale",
            "fixed",
            "decimate",
            "convexify",
            "decimate_face_num",
            "watertighten",
            "file_meshes_are_zup",
            "merge_submeshes_for_collision",
            "decompose_object_error_threshold",
            # Unisis YAML only — gs.morphs.MJCF/URDF forbid extras (would crash repr during validation)
            "robot",
            "robot_adapter",
            "robot_adapter_kwargs",
            "position_random",
        }
        surface_color = _normalize_surface_color(entity_config.get("surface_color"))
        configured_surface = _surface_from_entity_config(
            gs, entity_config, surface_color
        )
        material_kw, material_requested = _collect_rigid_material_kwargs(entity_config)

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
            if "plane_size" not in morph_kwargs:
                plane_size = _plane_size_from_entity_config(entity_config)
                if plane_size is not None:
                    morph_kwargs["plane_size"] = plane_size
            _apply_pose(morph_kwargs)
            morph = gs.morphs.Plane(**morph_kwargs)
        elif entity_type == "box":
            size = entity_config.get("size", [1.0, 1.0, 1.0])
            morph_kwargs = custom_params.copy()
            _apply_pose(morph_kwargs)
            _apply_yaml_fixed_prop(entity_type, entity_config, morph_kwargs)
            if any(
                entity_config.get(field) is not None for field in _SURFACE_TEXTURE_SPECS
            ):
                morph_kwargs.update(
                    files=(_create_textured_box_mesh(size),),
                    decimate=False,
                    convexify=False,
                    watertighten=None,
                    align=False,
                )
                morph = gs.morphs.MeshSet(**morph_kwargs)
            else:
                morph_kwargs["size"] = size
                morph = gs.morphs.Box(**morph_kwargs)
        elif entity_type == "sphere":
            radius = entity_config.get("radius", 0.5)
            morph_kwargs = custom_params.copy()
            morph_kwargs["radius"] = radius
            _apply_pose(morph_kwargs)
            _apply_yaml_fixed_prop(entity_type, entity_config, morph_kwargs)
            morph = gs.morphs.Sphere(**morph_kwargs)
        elif entity_type == "cylinder":
            radius = entity_config.get("radius", 0.5)
            height = entity_config.get("height", 1.0)
            morph_kwargs = custom_params.copy()
            morph_kwargs["radius"] = radius
            morph_kwargs["height"] = height
            _apply_pose(morph_kwargs)
            _apply_yaml_fixed_prop(entity_type, entity_config, morph_kwargs)
            morph = gs.morphs.Cylinder(**morph_kwargs)
        elif entity_type == "mjcf":
            file_path = entity_config.get("file")
            if not file_path:
                raise ValueError("MJCF entity requires 'file' in config")
            if bool(entity_config.get("fixed", False)) or bool(
                entity_config.get("kinematic", False)
            ):
                file_path = _prepare_fixed_mjcf_for_genesis(str(file_path))
            morph_kwargs = custom_params.copy()
            morph_kwargs["file"] = file_path
            _apply_pose(morph_kwargs)
            for key in (
                "decimate",
                "convexify",
                "decimate_face_num",
                "watertighten",
                "decompose_object_error_threshold",
                "decompose_robot_error_threshold",
                "recompute_inertia",
                "file_meshes_are_zup",
            ):
                if key in entity_config:
                    morph_kwargs[key] = entity_config[key]
            morph = gs.morphs.MJCF(**morph_kwargs)
        elif entity_type == "urdf":
            file_path = entity_config.get("file")
            if not file_path:
                raise ValueError("URDF entity requires 'file' in config")
            morph_kwargs = custom_params.copy()
            morph_kwargs["file"] = file_path
            _apply_pose(morph_kwargs)
            if entity_config.get("fixed") is not None:
                morph_kwargs["fixed"] = bool(entity_config["fixed"])
            elif entity_config.get("use_fixed_base"):
                morph_kwargs["fixed"] = True
            for key in (
                "scale",
                "decimate",
                "convexify",
                "decimate_face_num",
                "watertighten",
                "merge_submeshes_for_collision",
                "decompose_object_error_threshold",
                "decompose_robot_error_threshold",
                "recompute_inertia",
                "file_meshes_are_zup",
                "enable_custom_vverts",
            ):
                if key in entity_config:
                    morph_kwargs[key] = entity_config[key]
            morph = gs.morphs.URDF(**morph_kwargs)
        elif entity_type == "usd":
            file_path = entity_config.get("file")
            if not file_path:
                raise ValueError("usd entity requires 'file' in config")
            morph_kwargs = custom_params.copy()
            morph_kwargs["file"] = file_path
            # Same keys as gs.morphs.Mesh: these live in standard_params so they are not in custom_params.
            # If omitted, Genesis USD defaults apply (e.g. decimate=True for RigidEntity), which can destroy
            # thin collision geometry and look like "no ground contact" / sinking under gravity.
            for key in (
                "scale",
                "decimate",
                "convexify",
                "decimate_face_num",
                "decimate_aggressiveness",
                "watertighten",
                "file_meshes_are_zup",
                "decompose_object_error_threshold",
                "decompose_robot_error_threshold",
                "recompute_inertia",
                "visualization",
                "collision",
                "fixed",
                "prim_path",
                "visual_mesh_prim_patterns",
                "collision_mesh_prim_patterns",
            ):
                if key in entity_config:
                    if key == "scale":
                        morph_kwargs[key] = _normalize_mesh_scale(entity_config[key])
                    else:
                        morph_kwargs[key] = entity_config[key]
            # Isaac/Omniverse often uses a prim named "visuals"; Genesis default ^([vV]isual).* matches it and
            # marks the subtree as visual-only (no collision). Empty tuple disables name-based visual-only rules.
            if "visual_mesh_prim_patterns" not in entity_config:
                morph_kwargs["visual_mesh_prim_patterns"] = ()
            _apply_pose(morph_kwargs)
            _apply_yaml_fixed_prop(entity_type, entity_config, morph_kwargs)
            morph = gs.morphs.USD(**morph_kwargs)
        elif entity_type == "mesh":
            file_path = entity_config.get("file")
            if not file_path:
                raise ValueError("mesh entity requires 'file' in config")
            morph_kwargs = custom_params.copy()
            morph_kwargs["file"] = file_path
            for key in (
                "scale",
                "fixed",
                "decimate",
                "convexify",
                "decimate_face_num",
                "watertighten",
                "file_meshes_are_zup",
                "merge_submeshes_for_collision",
                "decompose_object_error_threshold",
            ):
                if key in entity_config:
                    if key == "scale":
                        morph_kwargs[key] = _normalize_mesh_scale(entity_config[key])
                    else:
                        morph_kwargs[key] = entity_config[key]
            _apply_pose(morph_kwargs)
            _apply_yaml_fixed_prop(entity_type, entity_config, morph_kwargs)
            morph = gs.morphs.Mesh(**morph_kwargs)
        else:
            raise ValueError(f"Unsupported entity type: {entity_type}")

        # Python callers can select non-rigid solvers through a native material instance.
        # Keep the existing dictionary-based rigid configuration behavior below.
        from genesis.engine.materials.base import Material

        configured_material = entity_config.get("material")
        if isinstance(configured_material, Material):
            add_kwargs = {"morph": morph, "material": configured_material}
            if configured_surface is not None:
                add_kwargs["surface"] = configured_surface
            return scene.add_entity(**add_kwargs)

        if entity_type == "plane":
            add_kwargs: dict[str, Any] = {"morph": morph}
            if material_requested:
                add_kwargs["material"] = gs.materials.Rigid(**material_kw)
            if configured_surface is not None:
                add_kwargs["surface"] = configured_surface
            return scene.add_entity(**add_kwargs)

        # Add entity to scene with explicit rigid material when requested.
        rigid_material_entity_types = (
            "box",
            "sphere",
            "cylinder",
            "mesh",
            "mjcf",
            "urdf",
            "usd",
        )
        if entity_type in rigid_material_entity_types and (
            material_requested or configured_surface is not None
        ):
            # Preserve the existing material-branch density default when a material is requested for color only.
            if "rho" not in material_kw:
                material_kw["rho"] = 300
            material = gs.materials.Rigid(**material_kw)
            surface = (
                configured_surface
                if configured_surface is not None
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
            logger.warning(f"Warning: Failed to set entity pose/velocity: {e}")

    def to_scene_kwargs(
        self,
        camera: Any = None,
        sim_options: Any = None,
        rigid_options: Any = None,
        show_viewer: bool = False,
        show_fps_console: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Convert Unisis config to Genesis create_scene kwargs (ViewerOptions, SimOptions, RigidOptions)."""
        import genesis as gs

        out = dict(kwargs)
        if isinstance(out.get("vis_options"), dict):
            out["vis_options"] = gs.options.VisOptions(**out["vis_options"])
        if camera is not None:
            res = getattr(camera, "res", None)
            vo = dict(
                camera_pos=camera.camera_pos,
                camera_lookat=camera.camera_lookat,
                camera_up=getattr(camera, "camera_up", (0.0, 0.0, 1.0)),
                camera_fov=camera.camera_fov,
                refresh_rate=camera.max_FPS,
                max_FPS=None,
                enable_gui=False,
                enable_help_text=False,
            )
            if res is not None:
                vo["res"] = res
            out["viewer_options"] = gs.options.ViewerOptions(**vo)
        if sim_options is not None:
            sim_kw = dict(dt=sim_options.dt, gravity=sim_options.gravity)
            if getattr(sim_options, "substeps", None) is not None:
                sim_kw["substeps"] = sim_options.substeps
            if getattr(sim_options, "substeps_local", None) is not None:
                sim_kw["substeps_local"] = sim_options.substeps_local
            if getattr(sim_options, "floor_height", None) is not None:
                sim_kw["floor_height"] = sim_options.floor_height
            if getattr(sim_options, "requires_grad", None) is not None:
                sim_kw["requires_grad"] = sim_options.requires_grad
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
                sim_dt = getattr(sim_options, "dt", None) if sim_options is not None else None
                sim_substeps = (
                    getattr(sim_options, "substeps", None)
                    if sim_options is not None
                    else None
                )
                # Genesis 1.4.5 raises GenesisException if both SimOptions.substeps (>1)
                # and RigidOptions.dt (== SimOptions.dt) are specified simultaneously.
                if not (
                    sim_dt is not None
                    and sim_substeps is not None
                    and int(sim_substeps) != 1
                    and abs(float(rigid_options.dt) - float(sim_dt)) < 1e-9
                ):
                    rigid_kw["dt"] = rigid_options.dt
            if getattr(rigid_options, "gravity", None) is not None:
                rigid_kw["gravity"] = rigid_options.gravity
            if getattr(rigid_options, "integrator", None) is not None:
                integrator_name = rigid_options.integrator
                rigid_kw["integrator"] = getattr(
                    gs.integrator, integrator_name, integrator_name
                )
            if getattr(rigid_options, "IK_max_targets", None) is not None:
                rigid_kw["IK_max_targets"] = rigid_options.IK_max_targets
            if getattr(rigid_options, "constraint_solver", None) is not None:
                solver_name = rigid_options.constraint_solver
                rigid_kw["constraint_solver"] = getattr(
                    gs.constraint_solver, solver_name, solver_name
                )
            if getattr(rigid_options, "enable_collision", None) is not None:
                rigid_kw["enable_collision"] = rigid_options.enable_collision
            if getattr(rigid_options, "enable_joint_limit", None) is not None:
                rigid_kw["enable_joint_limit"] = rigid_options.enable_joint_limit
            if getattr(rigid_options, "enable_self_collision", None) is not None:
                rigid_kw["enable_self_collision"] = rigid_options.enable_self_collision
            if getattr(rigid_options, "enable_neutral_collision", None) is not None:
                rigid_kw["enable_neutral_collision"] = (
                    rigid_options.enable_neutral_collision
                )
            if getattr(rigid_options, "enable_adjacent_collision", None) is not None:
                rigid_kw["enable_adjacent_collision"] = (
                    rigid_options.enable_adjacent_collision
                )
            if getattr(rigid_options, "disable_constraint", None) is not None:
                rigid_kw["disable_constraint"] = rigid_options.disable_constraint
            if getattr(rigid_options, "max_collision_pairs", None) is not None:
                rigid_kw["max_collision_pairs"] = rigid_options.max_collision_pairs
            if (
                getattr(rigid_options, "multiplier_collision_broad_phase", None)
                is not None
            ):
                rigid_kw["multiplier_collision_broad_phase"] = (
                    rigid_options.multiplier_collision_broad_phase
                )
            if getattr(rigid_options, "batch_links_info", None) is not None:
                rigid_kw["batch_links_info"] = rigid_options.batch_links_info
            if getattr(rigid_options, "batch_joints_info", None) is not None:
                rigid_kw["batch_joints_info"] = rigid_options.batch_joints_info
            if getattr(rigid_options, "batch_dofs_info", None) is not None:
                rigid_kw["batch_dofs_info"] = rigid_options.batch_dofs_info
            if getattr(rigid_options, "ls_tolerance", None) is not None:
                rigid_kw["ls_tolerance"] = rigid_options.ls_tolerance
            if getattr(rigid_options, "noslip_tolerance", None) is not None:
                rigid_kw["noslip_tolerance"] = rigid_options.noslip_tolerance
            if getattr(rigid_options, "sparse_solve", None) is not None:
                rigid_kw["sparse_solve"] = rigid_options.sparse_solve
            if getattr(rigid_options, "use_contact_island", None) is not None:
                rigid_kw["use_contact_island"] = rigid_options.use_contact_island
            if getattr(rigid_options, "use_gjk_collision", None) is not None:
                rigid_kw["use_gjk_collision"] = rigid_options.use_gjk_collision
            if getattr(rigid_options, "box_box_detection", None) is not None:
                rigid_kw["box_box_detection"] = rigid_options.box_box_detection
            if getattr(rigid_options, "use_hibernation", None) is not None:
                rigid_kw["use_hibernation"] = rigid_options.use_hibernation
            if getattr(rigid_options, "hibernation_thresh_vel", None) is not None:
                rigid_kw["hibernation_thresh_vel"] = (
                    rigid_options.hibernation_thresh_vel
                )
            if getattr(rigid_options, "hibernation_thresh_acc", None) is not None:
                rigid_kw["hibernation_thresh_acc"] = (
                    rigid_options.hibernation_thresh_acc
                )
            if getattr(rigid_options, "max_dynamic_constraints", None) is not None:
                rigid_kw["max_dynamic_constraints"] = (
                    rigid_options.max_dynamic_constraints
                )
            if getattr(rigid_options, "enable_multi_contact", None) is not None:
                rigid_kw["enable_multi_contact"] = rigid_options.enable_multi_contact
            if getattr(rigid_options, "enable_mujoco_compatibility", None) is not None:
                rigid_kw["enable_mujoco_compatibility"] = (
                    rigid_options.enable_mujoco_compatibility
                )
            if getattr(rigid_options, "prefer_parallel_linesearch", None) is not None:
                rigid_kw["prefer_parallel_linesearch"] = (
                    rigid_options.prefer_parallel_linesearch
                )
            if getattr(rigid_options, "broadphase_traversal", None) is not None:
                traversal_name = rigid_options.broadphase_traversal
                rigid_kw["broadphase_traversal"] = getattr(
                    gs.broadphase_traversal, traversal_name, traversal_name
                )
            out["rigid_options"] = gs.options.RigidOptions(**rigid_kw)
        out["show_viewer"] = show_viewer
        out["profiling_options"] = gs.options.ProfilingOptions(
            show_FPS=show_fps_console
        )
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
