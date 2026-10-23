"""
Genesis Backend implementation.
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

from unisis.engine.base_engine import BaseEngine
from unisis.engine.config import Device


def _normalize_mesh_scale(value: Any) -> Union[float, Tuple[float, float, float]]:
    """
    Parse ``scale`` for mesh entities from YAML/config.

    Accepts a uniform scalar or per-axis ``[sx, sy, sz]`` (or length-1 sequence).
    """
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, (list, tuple)):
        n = len(value)
        if n == 1:
            return float(value[0])
        if n == 3:
            return (float(value[0]), float(value[1]), float(value[2]))
        raise ValueError(
            "mesh scale must be a number or a sequence of 1 or 3 floats, "
            f"got length {n}"
        )
    raise TypeError(
        f"mesh scale must be a number or sequence, got {type(value).__name__}"
    )


def _apply_yaml_fixed_prop(
    entity_type: str, entity_config: dict, morph_kwargs: dict
) -> None:
    """
    Scene YAML ``fixed`` → Genesis morph ``fixed`` (weld world pose). Does not change
    ``collision`` / ``visualization`` (use separate YAML keys). Skipped for ``plane``,
    ``mjcf``, ``urdf`` (robots use ``fixed`` / ``use_fixed_base`` on URDF morph only).
    """
    if entity_type in ("plane", "mjcf", "urdf"):
        return
    if entity_type not in ("mesh", "box", "sphere", "cylinder", "usd"):
        return
    if "fixed" not in entity_config:
        return
    morph_kwargs["fixed"] = bool(entity_config["fixed"])


def _plane_size_from_entity_config(entity_config: dict) -> tuple[float, float] | None:
    """YAML ``size`` or ``plane_size`` → Genesis ``plane_size`` (width, length) in meters."""
    raw = entity_config.get("plane_size")
    if raw is None:
        raw = entity_config.get("size")
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)):
        if len(raw) >= 2:
            return (float(raw[0]), float(raw[1]))
        if len(raw) >= 1:
            s = float(raw[0])
            return (s, s)
        return None
    s = float(raw)
    return (s, s)


def _apply_robot_adapter_defaults(backend_entity: Any, entity_config: dict) -> None:
    """
    YAML may specify robot_adapter_kwargs.default_qpos for MJCF/URDF robots.
    These keys must not be passed to gs.morphs (extra_forbidden); apply after add_entity.
    """
    rk = entity_config.get("robot_adapter_kwargs")
    if not isinstance(rk, dict):
        return
    dq = rk.get("default_qpos")
    if dq is None:
        return
    arr = np.asarray(dq, dtype=np.float64).flatten()
    if arr.size == 0:
        return
    n_dofs = getattr(backend_entity, "n_dofs", None)
    if n_dofs is None or int(n_dofs) <= 0:
        return
    n_dofs = int(n_dofs)
    if arr.size < n_dofs:
        print(
            f"[GenesisEngine] robot_adapter_kwargs.default_qpos length {arr.size} < n_dofs={n_dofs}, skip"
        )
        return
    positions = arr[:n_dofs]
    dofs_idx = list(range(n_dofs))
    try:
        if hasattr(backend_entity, "set_dofs_position"):
            backend_entity.set_dofs_position(positions, dofs_idx)
        else:
            print(
                "[GenesisEngine] default_qpos: backend entity has no set_dofs_position"
            )
    except Exception as e:
        print(f"[GenesisEngine] default_qpos apply failed: {e}")


def _normalize_surface_color(value: Any) -> Optional[Tuple[float, float, float]]:
    """
    Parse entity ``surface_color`` from YAML/config.

    Returns ``None`` when the key is absent, null, or invalid so Genesis can keep
    embedded GLB/GLTF PBR materials (a preset solid color would override them).
    """
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    try:
        return (float(value[0]), float(value[1]), float(value[2]))
    except (TypeError, ValueError):
        return None


_RIGID_MATERIAL_PARAMS = (
    "friction",
    "coup_friction",
    "coup_softness",
    "coup_restitution",
    "sdf_cell_size",
    "sdf_min_res",
    "sdf_max_res",
)


def _default_gravity_compensation(entity_config: dict) -> float | None:
    """Fixed-base / marked robots default to full gravity compensation.

    Teleop and LIBERO demos repeatedly forgot ``gravity_compensation: 1.0`` and the
    arm collapsed under gravity. Explicit ``0`` / ``False`` still disables it.

    Do **not** default for arbitrary fixed MJCF fixtures (cabinets/drawers need gravity).
    """
    if entity_config.get("robot"):
        return 1.0
    etype = str(entity_config.get("type", "")).lower()
    if etype == "urdf" and (
        entity_config.get("use_fixed_base") or entity_config.get("fixed")
    ):
        return 1.0
    return None


def _collect_rigid_material_kwargs(entity_config: dict) -> Tuple[Dict[str, Any], bool]:
    """Collect Unisis YAML fields that map to ``gs.materials.Rigid`` kwargs."""
    material_cfg = entity_config.get("material")
    if not isinstance(material_cfg, dict):
        material_cfg = {}

    material_type = material_cfg.get("type")
    material_requested = (
        str(material_type).lower() == "rigid" if material_type else False
    )
    material_kw: Dict[str, Any] = {}

    custom_rho = material_cfg.get("density")
    if custom_rho is None:
        custom_rho = material_cfg.get("rho")
    if entity_config.get("density") is not None:
        custom_rho = entity_config["density"]
    elif entity_config.get("rho") is not None:
        custom_rho = entity_config["rho"]
    if custom_rho is not None:
        material_kw["rho"] = custom_rho
        material_requested = True

    gravity_compensation = material_cfg.get("gravity_compensation")
    if "gravity_compensation" in entity_config:
        gravity_compensation = entity_config["gravity_compensation"]
    elif gravity_compensation is None:
        gravity_compensation = _default_gravity_compensation(entity_config)
    if gravity_compensation is not None:
        material_kw["gravity_compensation"] = float(gravity_compensation)
        material_requested = True

    for key in _RIGID_MATERIAL_PARAMS:
        value = material_cfg.get(key)
        if entity_config.get(key) is not None:
            value = entity_config[key]
        if value is None:
            continue
        material_kw[key] = int(value) if key.endswith("_res") else float(value)
        material_requested = True

    return material_kw, material_requested


def _is_robot_entity(entity: Any) -> bool:
    cfg = getattr(entity, "config", None) or {}
    return bool(cfg.get("robot", False))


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

        # Viewer plugins only apply when the interactive viewer is enabled.
        # Do not attach ImGuiOverlayPlugin here — Genesis ViewerOptions.enable_gui
        # already defaults False, and the side control panel is unwanted noise for
        # demos/teleop (users had to close it every launch).
        if scene.viewer is not None:
            scene.viewer.add_plugin(
                gs.vis.viewer_plugins.MouseInteractionPlugin(
                    use_force=True,  # False = set position, True = spring force
                    spring_const=1000.0,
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
                - surface_texture: Optional image path for a diffuse texture (plane, or box/sphere/cylinder/mesh).
                - scale (mesh only): uniform number, or ``[sx, sy, sz]`` for non-uniform scaling.
                - rho / density: Rigid-body density; optional, defaults when using material branch.
                - sdf_cell_size / sdf_min_res / sdf_max_res: Rigid material SDF grid controls, passed to Genesis.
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
            # Some scene YAMLs include a nested material block (e.g. {type: Rigid}).
            # Genesis morphs do not accept this key; it is handled (or ignored) at the Unisis layer.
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
            "density",
            "rho",
            "friction",
            "coup_friction",
            "coup_softness",
            "coup_restitution",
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
            "group_by_material",
            # Unisis YAML only — gs.morphs.MJCF/URDF forbid extras (would crash repr during validation)
            "robot",
            "robot_adapter",
            "robot_adapter_kwargs",
            "position_random",
        }
        surface_color = _normalize_surface_color(entity_config.get("surface_color"))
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
            morph_kwargs["size"] = size
            _apply_pose(morph_kwargs)
            _apply_yaml_fixed_prop(entity_type, entity_config, morph_kwargs)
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
                "prioritize_urdf_material",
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
                "group_by_material",
            ):
                if key in entity_config:
                    if key == "scale":
                        morph_kwargs[key] = _normalize_mesh_scale(entity_config[key])
                    else:
                        morph_kwargs[key] = entity_config[key]
            # Genesis default False merges every GLB primitive onto the first material
            # (PCB hole bottoms SmoothLightOrange become SmoothBlack). Keep file colors.
            morph_kwargs.setdefault("group_by_material", True)
            _apply_pose(morph_kwargs)
            _apply_yaml_fixed_prop(entity_type, entity_config, morph_kwargs)
            morph = gs.morphs.Mesh(**morph_kwargs)
        else:
            raise ValueError(f"Unsupported entity type: {entity_type}")

        if entity_type == "plane":
            add_kwargs: dict[str, Any] = {"morph": morph}
            surface_texture = entity_config.get("surface_texture")
            if surface_texture is not None:
                add_kwargs["surface"] = gs.surfaces.Rough(
                    diffuse_texture=gs.textures.ImageTexture(
                        image_path=str(surface_texture)
                    )
                )
            elif surface_color is not None:
                add_kwargs["surface"] = gs.surfaces.Default(color=tuple(surface_color))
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
        surface_texture = entity_config.get("surface_texture")
        if entity_type in rigid_material_entity_types and (
            material_requested
            or surface_color is not None
            or surface_texture is not None
        ):
            # Preserve the existing material-branch density default when a material is requested for color only.
            if "rho" not in material_kw:
                material_kw["rho"] = 300
            material = gs.materials.Rigid(**material_kw)
            if surface_texture is not None:
                surface = gs.surfaces.Rough(
                    diffuse_texture=gs.textures.ImageTexture(
                        image_path=str(surface_texture)
                    )
                )
            elif surface_color is not None:
                surface = gs.surfaces.Default(color=tuple(surface_color))
            else:
                surface = gs.surfaces.Default()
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
            if res is None:
                # Genesis defaults to ~0.5× screen height; use 2× that (~full height).
                try:
                    from genesis.vis.visualizer import (
                        VIEWER_DEFAULT_ASPECT_RATIO,
                        VIEWER_DEFAULT_HEIGHT_RATIO,
                    )

                    screen_height, screen_width, screen_scale = gs.utils.try_get_display_size()
                    if screen_height and screen_scale:
                        viewer_height = (float(screen_height) * float(screen_scale)) * (
                            VIEWER_DEFAULT_HEIGHT_RATIO * 2.0
                        )
                        viewer_width = viewer_height / VIEWER_DEFAULT_ASPECT_RATIO
                        if screen_width and screen_scale:
                            max_w = float(screen_width) * float(screen_scale) * 0.98
                            if viewer_width > max_w:
                                viewer_width = max_w
                                viewer_height = viewer_width * VIEWER_DEFAULT_ASPECT_RATIO
                        res = (max(int(viewer_width), 640), max(int(viewer_height), 480))
                except Exception:
                    res = (1280, 960)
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

    def add_entity_sensor(self, scene: Any, entity: Any, config: Dict[str, Any]) -> Any:
        """Add camera or tactile sensor attached to entity link. entity is Unisis BaseEntity with backend_entity set."""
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

        if config.get("type") == "tactile":
            from unisis.sensors.adapters.genesis import create_entity_tactile

            return create_entity_tactile(
                scene,
                entity,
                config,
                entity_idx=int(entity_idx),
                link_idx_local=int(link_idx_local),
                gs=gs,
            )

        from unisis.sensors.adapters.genesis import create_entity_camera

        return create_entity_camera(
            scene,
            entity,
            config,
            entity_idx=int(entity_idx),
            link_idx_local=int(link_idx_local),
            gs=gs,
        )

    @staticmethod
    def _apply_rasterizer_shadow_config(
        backend_obj: Any, config: Dict[str, Any]
    ) -> None:
        from unisis.sensors.adapters.genesis import apply_rasterizer_shadow_config

        apply_rasterizer_shadow_config(backend_obj, config)

    def get_sensor_output(
        self, scene: Any, backend_sensor: Any, config: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Return current frame: for camera rgb/depth; for tactile displacement (N,3) and n_probes."""
        if config.get("type") == "tactile":
            from unisis.sensors.adapters.genesis import read_entity_tactile

            return read_entity_tactile(backend_sensor, config)

        from unisis.sensors.adapters.genesis import read_entity_camera

        return read_entity_camera(backend_sensor, config)

    def add_scene_camera(self, scene: Any, config: Dict[str, Any]) -> Any:
        """Add scene-level camera (headless). Must be called before scene is built."""
        from unisis.sensors.adapters.genesis import create_scene_camera

        return create_scene_camera(scene, config)

    def get_scene_camera_output(
        self, scene: Any, backend_camera: Any, config: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Get frame from scene camera via render()."""
        from unisis.sensors.adapters.genesis import read_scene_camera

        del scene
        return read_scene_camera(backend_camera, config)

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

    def save_checkpoint(self, scene: Any, path: Union[str, os.PathLike]) -> None:
        """Pickle Genesis Scene physics state to *path* (delegates to ``Scene.save_checkpoint``)."""
        if scene is None:
            raise ValueError("scene is None")
        if not hasattr(scene, "save_checkpoint"):
            raise NotImplementedError("Genesis scene does not provide save_checkpoint")
        scene.save_checkpoint(path)

    def load_checkpoint(self, scene: Any, path: Union[str, os.PathLike]) -> None:
        """Restore Genesis Scene physics state from *path* (delegates to ``Scene.load_checkpoint``)."""
        if scene is None:
            raise ValueError("scene is None")
        if not hasattr(scene, "load_checkpoint"):
            raise NotImplementedError("Genesis scene does not provide load_checkpoint")
        scene.load_checkpoint(path)

    def get_backend_state(self, scene: Any) -> Any:
        """Return Genesis ``SimState`` (delegates to ``Scene.get_state``)."""
        if scene is None:
            raise ValueError("scene is None")
        if not hasattr(scene, "get_state"):
            raise NotImplementedError("Genesis scene does not provide get_state")
        return scene.get_state()

    def reset_backend_state(
        self,
        scene: Any,
        state: Any = None,
        *,
        envs_idx: Any = None,
    ) -> None:
        """Reset Genesis scene (delegates to ``Scene.reset``)."""
        if scene is None:
            raise ValueError("scene is None")
        if not hasattr(scene, "reset"):
            raise NotImplementedError("Genesis scene does not provide reset")
        if envs_idx is not None:
            scene.reset(state, envs_idx)
        else:
            scene.reset(state)

    @staticmethod
    def _tensor_to_float_list(value: Any) -> list[float]:
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        return [float(x) for x in np.asarray(value, dtype=np.float64).reshape(-1)]

    def capture_control_snapshot(
        self,
        scene: Any,
        entity_manager: Any,
    ) -> dict[str, list[float]] | None:
        """Capture per-robot ``get_dofs_control_force()`` vectors.

        TODO: also snapshot POSITION/VELOCITY control modes via dofs_state ctrl_pos/ctrl_vel.
        """
        del scene
        snapshot: dict[str, list[float]] = {}
        for entity in entity_manager.get_all_entities():
            if not _is_robot_entity(entity):
                continue
            backend_entity = getattr(entity, "backend_entity", None)
            if backend_entity is None or not hasattr(
                backend_entity, "get_dofs_control_force"
            ):
                continue
            forces = backend_entity.get_dofs_control_force()
            snapshot[str(entity.id)] = self._tensor_to_float_list(forces)
        return snapshot or None

    def restore_control_snapshot(
        self,
        scene: Any,
        entity_manager: Any,
        snapshot: dict[str, list[float]] | None,
    ) -> None:
        """Re-apply captured control forces with ``control_dofs_force``.

        TODO: restore POSITION/VELOCITY targets when ctrl_mode snapshot is available.
        """
        del scene
        if not snapshot:
            return
        for entity_id, forces in snapshot.items():
            entity = entity_manager.get_entity(entity_id)
            if entity is None:
                continue
            backend_entity = getattr(entity, "backend_entity", None)
            if backend_entity is None or not hasattr(
                backend_entity, "control_dofs_force"
            ):
                continue
            force_arr = np.asarray(forces, dtype=np.float32)
            backend_entity.control_dofs_force(force_arr)
