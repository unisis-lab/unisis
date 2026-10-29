"""
Genesis Backend implementation.
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

from unisis.engine.base_engine import BaseEngine
from unisis.engine.config import Device


def _guard_viewer_keybinds() -> None:
    """Keep a stray viewer shortcut from killing the process.

    Help text off skips ``_ticks_till_fade``, but default keys (C = camera
    frustum, and others) still call ``set_message_text`` and the exception
    escapes pyglet, which closes the whole session.
    """
    try:
        from genesis.ext.pyrender.viewer import Viewer
    except Exception:
        return
    if getattr(Viewer, "_unisis_keybind_guard", False):
        return

    original_message = Viewer.set_message_text
    original_keybind = Viewer._call_keybind_callback

    def set_message_text(self, text: str):
        if not hasattr(self, "_ticks_till_fade"):
            rate = 60.0
            flags = getattr(self, "viewer_flags", None) or {}
            try:
                raw = flags.get("refresh_rate")
                if raw:
                    rate = float(raw)
            except Exception:
                rate = 60.0
            self._message_text = None
            self._ticks_till_fade = 2.0 / 3.0 * rate
            self._message_opac = 1.0 + self._ticks_till_fade
        try:
            return original_message(self, text)
        except Exception:
            return None

    def _call_keybind_callback(self, symbol, modifiers, action):
        try:
            return original_keybind(self, symbol, modifiers, action)
        except Exception as exc:
            print(f"[viewer] ignored keybind error: {exc}", flush=True)
            return None

    Viewer.set_message_text = set_message_text
    Viewer._call_keybind_callback = _call_keybind_callback
    Viewer._unisis_keybind_guard = True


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


_SURFACE_TEXTURE_SPECS = {
    "surface_texture": ("diffuse_texture", "srgb"),
    "surface_normal_texture": ("normal_texture", "linear"),
    "surface_roughness_texture": ("roughness_texture", "linear"),
    "surface_specular_texture": ("specular_texture", "linear"),
}


def _create_textured_box_mesh(size: Any) -> Any:
    """Create a box mesh with per-face UV coordinates for Genesis textures."""
    import trimesh

    extents = np.asarray(size, dtype=np.float64)
    if (
        extents.shape != (3,)
        or not np.all(np.isfinite(extents))
        or np.any(extents <= 0)
    ):
        raise ValueError(
            f"box size must contain 3 positive finite values, got {size!r}"
        )

    box = trimesh.creation.box(extents=extents)
    triangle_vertices = np.asarray(box.vertices)[np.asarray(box.faces)]
    vertices = triangle_vertices.reshape(-1, 3)
    faces = np.arange(len(vertices), dtype=np.int64).reshape(-1, 3)

    # Each face uses the complete texture. Vertices are intentionally duplicated at
    # face boundaries so every side can have an independent UV orientation.
    uvs = np.empty((len(vertices), 2), dtype=np.float64)
    for face_index, normal in enumerate(np.asarray(box.face_normals)):
        axis = int(np.argmax(np.abs(normal)))
        texture_axes = tuple(index for index in range(3) if index != axis)
        face_vertices = triangle_vertices[face_index]
        face_uvs = (face_vertices[:, texture_axes] / extents[list(texture_axes)]) + 0.5
        uvs[face_index * 3 : (face_index + 1) * 3] = face_uvs

    visual = trimesh.visual.TextureVisuals(uv=uvs)
    return trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        visual=visual,
        process=False,
    )


def _surface_from_entity_config(
    gs: Any,
    entity_config: dict,
    surface_color: Optional[Tuple[float, float, float]],
) -> Any:
    """Build the optional Genesis surface configured by scene YAML fields."""
    texture_kwargs = {}
    for field, (surface_field, encoding) in _SURFACE_TEXTURE_SPECS.items():
        path = entity_config.get(field)
        if path is not None:
            texture_kwargs[surface_field] = gs.textures.ImageTexture(
                image_path=str(path),
                encoding=encoding,
            )
    if texture_kwargs:
        return gs.surfaces.Plastic(**texture_kwargs)
    if surface_color is not None:
        return gs.surfaces.Default(color=tuple(surface_color))
    return None


_RIGID_MATERIAL_PARAMS = (
    "sdf_cell_size",
    "sdf_min_res",
    "sdf_max_res",
)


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
    if entity_config.get("gravity_compensation") is not None:
        gravity_compensation = entity_config["gravity_compensation"]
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
            # Some scene YAMLs include a nested material block (e.g. {type: Rigid}).
            # Genesis morphs do not accept this key; it is handled at the Unisis layer.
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
            # Not a gs.morphs.Mesh field in current Genesis. Kept on the entity config only.
            "friction",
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
            return self._add_tactile_sensor(
                scene, entity_idx, link_idx_local, config, gs
            )

        # Camera sensor (default)
        pos = tuple(config.get("pos", (0.05, 0.0, 0.02)))[:3]
        lookat = tuple(config.get("lookat", (0.2, 0.0, 0.0)))[:3]
        up = tuple(config.get("up", (0.0, 0.0, 1.0)))[:3]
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
            up=up,
            fov=fov,
            near=near,
            far=far,
            entity_idx=entity_idx,
            link_idx_local=int(link_idx_local),
        )
        sensor = scene.add_sensor(opts)
        return sensor

    @staticmethod
    def _apply_rasterizer_shadow_config(
        backend_obj: Any, config: Dict[str, Any]
    ) -> None:
        if "shadow" not in config:
            return
        context = None
        shared_metadata = getattr(backend_obj, "_shared_metadata", None)
        if shared_metadata is not None:
            context = getattr(shared_metadata, "context", None)
        if context is None:
            visualizer = getattr(backend_obj, "_visualizer", None)
            context = getattr(visualizer, "context", None)
        if context is not None and hasattr(context, "shadow"):
            context.shadow = bool(config["shadow"])

    @staticmethod
    def _link_name(link: Any) -> str:
        return str(getattr(link, "name", "") or "")

    @classmethod
    def _select_preferred_track_links(cls, links: list[Any]) -> list[Any]:
        """Prefer Libero/Hope ``object`` child links over other MJCF links."""
        object_links = [
            link
            for link in links
            if cls._link_name(link) == "object"
            and cls._link_has_trackable_point_cloud_mesh(link)
        ]
        if object_links:
            return object_links
        return [
            link for link in links if cls._link_has_trackable_point_cloud_mesh(link)
        ]

    @staticmethod
    def _entity_is_scene_fixed(ent: Any) -> bool:
        """True for YAML ``fixed: true`` props (table, walls, etc.), not manipulable objects."""
        morph = getattr(ent, "_morph", None)
        if morph is not None and bool(getattr(morph, "fixed", False)):
            return True
        return bool(getattr(ent, "is_fixed", False))

    @staticmethod
    def _link_has_trackable_point_cloud_mesh(link: Any) -> bool:
        """Whether Genesis ElastomerTaxel can sample a mesh point cloud from this link.

        Libero/MJCF assets often add a free-joint parent link with no geoms; auto-tracking
        those links makes ``sensor.build()`` fail with "No mesh geometry on tracked link".
        """
        n_geoms = int(getattr(link, "n_geoms", len(getattr(link, "geoms", ()))))
        n_vgeoms = int(getattr(link, "n_vgeoms", len(getattr(link, "vgeoms", ()))))
        if n_geoms > 0 or n_vgeoms > 0:
            return True
        return False

    def _resolve_elastomer_track_link_idxs(
        self,
        scene: Any,
        entity_idx: int,
        config: Dict[str, Any],
    ) -> list[int]:
        """Global link indices for Genesis 0.4.7+ ElastomerTaxel SDF / point-cloud tracking."""
        explicit = config.get("track_link_idx")
        if explicit is not None:
            return [int(x) for x in explicit]

        track_entity_idxs = config.get("track_entity_idx")
        if track_entity_idxs is not None:
            wanted = {int(x) for x in track_entity_idxs}
            out: list[int] = []
            for ent in scene.entities:
                if ent.idx not in wanted:
                    continue
                if self._entity_is_scene_fixed(ent):
                    continue
                for link in self._select_preferred_track_links(list(ent.links)):
                    out.append(int(link.idx))
            if out:
                return out

        out = []
        for ent in scene.entities:
            if ent.idx == entity_idx:
                continue
            if self._entity_is_scene_fixed(ent):
                continue
            for link in self._select_preferred_track_links(list(ent.links)):
                out.append(int(link.idx))
        if not out:
            raise RuntimeError(
                "ElastomerTaxel (genesis-world>=0.4.7) requires track_link_idx or other "
                "scene entities with mesh geometry to auto-track. Set track_link_idx / "
                "track_entity_idx in the tactile config."
            )
        return out

    @staticmethod
    def _build_tactile_probe_layout(
        config: Dict[str, Any],
    ) -> tuple[Any, Any]:
        """Return (probe_local_pos, probe_local_normal) for tactile sensors."""
        from unisis.sensors.tactile import grid_on_plane, hemisphere

        layout = config.get("layout", "grid_on_plane")
        if layout == "grid_on_plane":
            grid_lo = tuple(config.get("grid_lo", (-0.006, 0.0, 0.04)))[:3]
            grid_hi = tuple(config.get("grid_hi", (0.008, 0.0, 0.05)))[:3]
            normal = tuple(config.get("normal", (0.0, -1.0, 0.0)))[:3]
            nx = int(config.get("nx", 8))
            ny = int(config.get("ny", 8))
            grid = grid_on_plane(grid_lo, grid_hi, normal, nx, ny)
            return grid, normal
        if layout == "hemisphere":
            radius = float(config.get("radius", 0.1))
            n_theta = int(config.get("n_theta", 4))
            n_phi = int(config.get("n_phi", 12))
            probe_local_pos = hemisphere(radius, n_theta, n_phi, lower=True)
            probe_local_normal = tuple(config.get("normal", (0.0, 0.0, -1.0)))[:3]
            return probe_local_pos, probe_local_normal
        if layout == "points":
            import numpy as np

            probe_local_pos = config.get("probe_local_pos")
            if probe_local_pos is None:
                raise ValueError(
                    "layout='points' requires config['probe_local_pos'] (N, 3)"
                )
            if hasattr(probe_local_pos, "cpu") and hasattr(probe_local_pos, "numpy"):
                probe_local_pos = probe_local_pos.cpu().numpy()
            else:
                probe_local_pos = np.asarray(probe_local_pos, dtype=np.float64)
            if probe_local_pos.ndim == 1 and len(probe_local_pos) == 3:
                probe_local_pos = probe_local_pos.reshape(1, 3)
            probe_local_normal = tuple(
                config.get("probe_local_normal", (0.0, 0.0, 1.0))
            )[:3]
            return probe_local_pos, probe_local_normal
        raise ValueError(
            f"tactile layout must be 'grid_on_plane', 'hemisphere', or 'points'; got '{layout}'"
        )

    @staticmethod
    def _resolve_tactile_impl(config: Dict[str, Any], gs: Any) -> str:
        """Pick Genesis tactile backend.

        ``contact`` (default on Genesis 1.0+): finger probes vs any rigid body in
        physics contact — no ``track_entity_id`` / mesh point cloud.
        ``elastomer``: legacy ElastomerDisplacement or ElastomerTaxel SDF tracking.
        """
        mode = str(config.get("mode", "auto")).lower()
        contact_opts = getattr(gs.sensors, "ContactDepthProbe", None)
        elastomer_disp = getattr(gs.sensors, "ElastomerDisplacement", None)
        elastomer_taxel = getattr(gs.sensors, "ElastomerTaxel", None)

        if mode in ("contact", "contact_depth"):
            if contact_opts is None:
                raise RuntimeError(
                    "tactile mode='contact' requires gs.sensors.ContactDepthProbe."
                )
            return "contact_depth"
        if mode == "elastomer":
            if elastomer_disp is not None:
                return "elastomer_displacement"
            if elastomer_taxel is not None:
                return "elastomer_taxel"
            raise RuntimeError(
                "tactile mode='elastomer' requires ElastomerDisplacement or ElastomerTaxel."
            )
        if mode not in ("auto", ""):
            raise ValueError(
                f"tactile mode must be 'auto', 'contact', or 'elastomer'; got {mode!r}"
            )
        if contact_opts is not None:
            return "contact_depth"
        if elastomer_disp is not None:
            return "elastomer_displacement"
        if elastomer_taxel is not None:
            return "elastomer_taxel"
        raise RuntimeError(
            "No tactile sensor backend in this Genesis build "
            "(ContactDepthProbe / ElastomerDisplacement / ElastomerTaxel)."
        )

    @staticmethod
    def _flatten_probe_positions(probe_local_pos: Any) -> Any:
        """Genesis ContactDepthProbe expects (N, 3); grid layouts are (ny, nx, 3)."""
        import numpy as np

        pos = np.asarray(probe_local_pos, dtype=np.float64)
        if pos.ndim == 3:
            return pos.reshape(-1, 3)
        if pos.ndim == 2 and pos.shape[-1] == 3:
            return pos
        if pos.ndim == 1 and pos.size == 3:
            return pos.reshape(1, 3)
        return pos.reshape(-1, 3)

    @staticmethod
    def _tactile_depth_to_displacement(depth: Any, probe_local_normal: Any) -> Any:
        """Map per-probe contact depth (m) to link-frame displacement (N, 3)."""
        import numpy as np

        depth_arr = np.asarray(depth, dtype=np.float64)
        if depth_arr.ndim == 2:
            depth_arr = depth_arr.reshape(-1)
        elif depth_arr.ndim > 2:
            depth_arr = depth_arr.reshape(-1)
        n_probes = int(depth_arr.shape[0])

        normal = np.asarray(probe_local_normal, dtype=np.float64)
        if normal.ndim == 1 and len(normal) == 3:
            normals = np.broadcast_to(normal.reshape(1, 3), (n_probes, 3)).copy()
        else:
            normals = np.asarray(normal, dtype=np.float64).reshape(n_probes, 3)
        return depth_arr.reshape(n_probes, 1) * normals

    def _add_tactile_sensor(
        self,
        scene: Any,
        entity_idx: int,
        link_idx_local: int,
        config: Dict[str, Any],
        gs: Any,
    ) -> Any:
        """Add tactile sensor on a robot link (contact-depth or elastomer)."""
        probe_local_pos, probe_local_normal = self._build_tactile_probe_layout(config)
        probe_radius = float(config.get("probe_radius", 0.002))
        dilate_coefficient = float(config.get("dilate_coefficient", 1e1))
        shear_coefficient = float(config.get("shear_coefficient", 1e-2))
        twist_coefficient = float(config.get("twist_coefficient", 1e-2))
        draw_debug = bool(config.get("draw_debug", False))

        impl = self._resolve_tactile_impl(config, gs)
        config["_tactile_impl"] = impl
        config["_probe_local_normal"] = probe_local_normal

        if impl == "contact_depth":
            ContactDepthProbeOpts = gs.sensors.ContactDepthProbe
            return scene.add_sensor(
                ContactDepthProbeOpts(
                    entity_idx=entity_idx,
                    link_idx_local=link_idx_local,
                    probe_local_pos=self._flatten_probe_positions(probe_local_pos),
                    probe_radius=probe_radius,
                    draw_debug=draw_debug,
                )
            )

        if impl == "elastomer_displacement":
            opts = gs.sensors.ElastomerDisplacement(
                entity_idx=entity_idx,
                link_idx_local=link_idx_local,
                probe_local_pos=probe_local_pos,
                probe_local_normal=probe_local_normal,
                probe_radius=probe_radius,
                dilate_coefficient=dilate_coefficient,
                shear_coefficient=shear_coefficient,
                twist_coefficient=twist_coefficient,
                draw_debug=draw_debug,
            )
            return scene.add_sensor(opts)

        track_link_idx = self._resolve_elastomer_track_link_idxs(
            scene, entity_idx, config
        )
        n_track = max(1, len(track_link_idx))
        default_samples = max(500, 250 * n_track)
        taxel_kwargs: Dict[str, Any] = dict(
            entity_idx=entity_idx,
            link_idx_local=link_idx_local,
            probe_local_pos=probe_local_pos,
            probe_local_normal=probe_local_normal,
            track_link_idx=track_link_idx,
            n_sample_points=int(config.get("n_sample_points", default_samples)),
            dilate_scale=float(config.get("dilate_scale", dilate_coefficient)),
            shear_scale=float(config.get("shear_scale", shear_coefficient)),
        )
        if "lambda_d" in config:
            taxel_kwargs["lambda_d"] = float(config["lambda_d"])
        elif "dilate_coefficient" in config:
            taxel_kwargs["lambda_d"] = float(config["dilate_coefficient"])
        if "lambda_s" in config:
            taxel_kwargs["lambda_s"] = float(config["lambda_s"])
        return scene.add_sensor(gs.sensors.ElastomerTaxel(**taxel_kwargs))

    def _read_camera_bypassing_cache(
        self, backend_sensor: Any, config: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Render the sensor camera and resize to the configured resolution."""
        import cv2
        import numpy as np

        rgb_arr, _, _, _ = backend_sensor._shared_metadata.renderer.render_camera(
            backend_sensor._camera_wrapper,
            rgb=True,
            depth=False,
            segmentation=False,
            normal=False,
        )
        rgb = np.asarray(rgb_arr)
        if rgb.ndim == 4:
            rgb = rgb[0]
        res = config.get("res", (640, 480))
        width, height = int(res[0]), int(res[1])
        if int(rgb.shape[1]) != width or int(rgb.shape[0]) != height:
            rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        return {"rgb": np.ascontiguousarray(rgb[..., :3]), "depth": None}

    def get_sensor_output(
        self, scene: Any, backend_sensor: Any, config: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Return current frame: for camera rgb/depth; for tactile displacement (N,3) and n_probes."""
        if config.get("type") == "tactile":
            import numpy as np

            impl = config.get("_tactile_impl", "")
            data = backend_sensor.read()
            if impl == "contact_depth":
                depth = data if hasattr(data, "shape") else data
                if hasattr(depth, "cpu"):
                    depth = depth.cpu()
                if hasattr(depth, "numpy"):
                    depth = depth.numpy()
                disp = self._tactile_depth_to_displacement(
                    depth, config.get("_probe_local_normal", (0.0, 0.0, -1.0))
                )
            else:
                disp = (
                    data
                    if hasattr(data, "shape")
                    else getattr(data, "displacement", data)
                )
                if hasattr(disp, "cpu"):
                    disp = disp.cpu()
                if hasattr(disp, "numpy"):
                    disp = disp.numpy()
                disp = np.asarray(disp, dtype=np.float64)
                if disp.ndim == 3:
                    disp = disp.reshape(-1, 3)
                elif disp.ndim == 2 and disp.shape[-1] != 3 and disp.size % 3 == 0:
                    disp = disp.reshape(-1, 3)
            n_probes = int(disp.shape[0]) if disp.ndim >= 1 else 0
            return {"displacement": disp, "n_probes": n_probes}

        # Camera sensor
        self._apply_rasterizer_shadow_config(backend_sensor, config)
        try:
            data = backend_sensor.read()
        except RuntimeError as exc:
            # Current Genesis renders the sensor into the viewer framebuffer, then
            # copies into a cache sized to the requested res. Those sizes differ.
            if "expanded size of the tensor" not in str(exc):
                raise
            return self._read_camera_bypassing_cache(backend_sensor, config)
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
        up = tuple(config.get("up", (0.0, 0.0, 1.0)))[:3]
        res = config.get("res", (320, 240))
        if isinstance(res, (list, tuple)) and len(res) >= 2:
            res = (int(res[0]), int(res[1]))
        else:
            res = (320, 240)
        fov = float(config.get("fov", 60.0))
        near = float(config.get("near", 0.05))
        far = float(config.get("far", 100.0))
        gui = config.get("GUI", False)
        debug = config.get("debug", False)
        cam = scene.add_camera(
            pos=pos,
            lookat=lookat,
            up=up,
            res=res,
            fov=fov,
            near=near,
            far=far,
            GUI=gui,
            debug=debug,
        )
        return cam

    def get_scene_camera_output(
        self, scene: Any, backend_camera: Any, config: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Get frame from scene camera via render()."""
        want_depth = "depth" in (config.get("output") or ("rgb",))
        self._apply_rasterizer_shadow_config(backend_camera, config)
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

    def save_checkpoint(self, scene: Any, path: Union[str, os.PathLike]) -> None:
        """Write a Genesis trajectory checkpoint via ``Scene.save_checkpoint``."""
        if scene is None:
            raise ValueError("scene is None")
        if not hasattr(scene, "save_checkpoint"):
            raise NotImplementedError("Genesis scene does not provide save_checkpoint")
        scene.save_checkpoint(path)

    def load_checkpoint(self, scene: Any, path: Union[str, os.PathLike]) -> int:
        """Restore into the existing scene, preserving entity and camera bindings."""
        if scene is None:
            raise ValueError("scene is None")
        from genesis.recorders.trajectory import STEPS_FIELD, Trajectory

        # Scene.load_checkpoint creates a new scene; Trajectory can restore in place.
        trajectory = Trajectory(path, scene=scene)
        trajectory.seek(-1)
        return int(np.asarray(trajectory.frame(-1)[STEPS_FIELD]).max())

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
