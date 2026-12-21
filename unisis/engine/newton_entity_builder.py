"""Entity construction helpers for NewtonEngine (primitives, URDF, USD, MJCF, mesh)."""

from __future__ import annotations

import math
import os
import warnings
from typing import Any

import numpy as np

from unisis.engine.geometry import (
    parse_entity_density as _parse_entity_density,
)
from unisis.engine.geometry import (
    parse_entity_mass as _parse_entity_mass,
)
from unisis.engine.newton_body import (
    NewtonBackendBody,
    _entity_collision_enabled,
    _newton_shape_cfg,
    _parse_surface_color,
    _pose_from_entity_config,
)


def _configure_primitive_shape_density(
    entity_config: dict, shape_cfg: Any, volume: float
) -> None:
    """Set ``shape_cfg.density`` from explicit ``mass / volume`` or ``density``/``rho``."""
    mass = _parse_entity_mass(entity_config)
    rho = _parse_entity_density(entity_config)
    shape_cfg.density = (
        (mass / volume)
        if (mass is not None and volume > 0.0)
        else (rho if rho is not None else 300.0)
    )


def create_newton_entity(
    engine: Any, scene: Any, entity_config: dict, set_pose: bool = True
) -> NewtonBackendBody:
    """Build one Unisis entity onto ``scene.builder`` and register its ``NewtonBackendBody``."""
    del set_pose
    newton, _ = engine._ensure_newton()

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
    shape_cfg = _newton_shape_cfg(newton, collide, entity_config=entity_config)
    grav_comp = entity_config.get("gravity_compensation")
    is_kinematic = (
        bool(entity_config.get("fixed", False))
        or bool(entity_config.get("kinematic", False))
        or (grav_comp is not None and bool(grav_comp))
    )
    surface_color = _parse_surface_color(entity_config)

    if et == "plane":
        xf = _pose_from_entity_config(entity_config)
        plane_color = (
            surface_color if surface_color is not None else (0.125, 0.125, 0.15)
        )
        b.add_shape_plane(
            xform=xf,
            body=-1,
            width=0.0,
            length=0.0,
            cfg=shape_cfg,
            color=plane_color,
        )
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
        _configure_primitive_shape_density(
            entity_config, shape_cfg, (2 * hx) * (2 * hy) * (2 * hz)
        )
        link = b.add_body(
            xform=_pose_from_entity_config(entity_config),
            mass=0.0,
            label=f"box_{eid}",
            is_kinematic=is_kinematic,
        )
        b.add_shape_box(
            link, hx=hx, hy=hy, hz=hz, cfg=shape_cfg, color=surface_color
        )
        if b.joint_count > j0:
            be.kinematic_joint_q_start = int(b.joint_q_start[b.joint_count - 1])
        if is_kinematic:
            be.is_kinematic_primitive = True
    elif et == "sphere":
        r = float(entity_config.get("radius", 0.5))
        _configure_primitive_shape_density(
            entity_config, shape_cfg, (4.0 / 3.0) * math.pi * (r**3)
        )
        link = b.add_body(
            xform=_pose_from_entity_config(entity_config),
            mass=0.0,
            label=f"sphere_{eid}",
            is_kinematic=is_kinematic,
        )
        b.add_shape_sphere(link, radius=r, cfg=shape_cfg, color=surface_color)
        if b.joint_count > j0:
            be.kinematic_joint_q_start = int(b.joint_q_start[b.joint_count - 1])
        if is_kinematic:
            be.is_kinematic_primitive = True
    elif et == "cylinder":
        r = float(entity_config.get("radius", 0.5))
        hh = float(entity_config.get("height", 1.0)) * 0.5
        _configure_primitive_shape_density(
            entity_config, shape_cfg, math.pi * r * r * (2 * hh)
        )
        link = b.add_body(
            xform=_pose_from_entity_config(entity_config),
            mass=0.0,
            label=f"cyl_{eid}",
            is_kinematic=is_kinematic,
        )
        b.add_shape_cylinder(
            link, radius=r, half_height=hh, cfg=shape_cfg, color=surface_color
        )
        if b.joint_count > j0:
            be.kinematic_joint_q_start = int(b.joint_q_start[b.joint_count - 1])
        if is_kinematic:
            be.is_kinematic_primitive = True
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
            # URDF defaults to a floating base when fixed/use_fixed_base are False.
            raw_fixed = entity_config.get("fixed")
            fixed_base = (
                bool(entity_config.get("use_fixed_base", False))
                if raw_fixed is None
                else bool(raw_fixed)
            )
            kwargs_u["floating"] = not fixed_base
        # URDF inertia and passive damping describe the mechanism, not its servo.
        kwargs_u["ignore_inertial_definitions"] = bool(
            entity_config.get("ignore_inertial_definitions", False)
        )
        kwargs_u["joint_damping_mode"] = entity_config.get("joint_damping_mode", "passive")
        collapse_fixed_default = scene.newton_solver != "mujoco"
        if entity_config.get("collapse_fixed_joints", collapse_fixed_default):
            import warp as wp

            # A separate builder preserves existing entity indices.
            robot = newton.ModelBuilder(up_axis=newton.Axis.Z)
            if scene._steel_solver_type is not None:
                scene._steel_solver_type.register_custom_attributes(robot)
            # Importing through a temporary builder must preserve scene physics.
            # Otherwise URDF shapes inherit Newton's 10 cm gap, and add_builder
            # replaces the scene's gravity with the temporary builder's default.
            robot.rigid_gap = b.rigid_gap
            robot.gravity = b.gravity
            robot.default_joint_cfg = b.default_joint_cfg
            robot.default_shape_cfg = b.default_shape_cfg
            robot.add_urdf(os.fspath(path), **kwargs_u)
            be._link_names = list(robot.body_label)
            roots = [j for j, parent in enumerate(robot.joint_parent) if parent == -1]
            mapping = robot.collapse_fixed_joints(joints_to_keep=roots)
            for i in range(len(be._link_names)):
                parent = mapping["body_merged_parent"].get(i, i)
                be._link_body_indices.append(start_b + mapping["body_remap"][parent])
                be._link_body_transforms.append(
                    mapping["body_merged_transform"].get(i, wp.transform_identity())
                )
            b.add_builder(robot)
        else:
            b.add_urdf(os.fspath(path), **kwargs_u)
        # Optional: convex_hull / coacd / ... on mesh collision shapes (improves mesh-primitive contact).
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
        newton, _wp = engine._ensure_newton()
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
        mjcf_kwargs = {
            "ignore_names": ignore,
            "xform": _pose_from_entity_config(entity_config),
        }
        if entity_config.get("floating") is not None:
            mjcf_kwargs["floating"] = bool(entity_config["floating"])
        elif bool(entity_config.get("fixed", False)) or bool(
            entity_config.get("kinematic", False)
        ):
            mjcf_kwargs["floating"] = False
        preserve_plane_textures = bool(entity_config.get("preserve_mjcf_plane_textures", False))
        if preserve_plane_textures:
            from unisis.engine.newton_mjcf_visuals import add_textured_plane_visuals
        if entity_config.get("collapse_fixed_joints", False):
            import warp as wp

            # add_mjcf(collapse_fixed_joints=True) collapses the entire
            # builder. Isolate this import to preserve earlier entity spans
            # and retain the original body frames for semantic MJCF sites.
            asset = newton.ModelBuilder(up_axis=newton.Axis.Z)
            newton.solvers.SolverMuJoCo.register_custom_attributes(asset)
            if scene._steel_solver_type is not None:
                scene._steel_solver_type.register_custom_attributes(asset)
            asset.rigid_gap, asset.gravity = b.rigid_gap, b.gravity
            asset.default_joint_cfg = b.default_joint_cfg
            asset.default_shape_cfg = b.default_shape_cfg
            asset.add_mjcf(os.fspath(path), **mjcf_kwargs)
            if preserve_plane_textures:
                add_textured_plane_visuals(asset, path, 0)
            be._link_names = list(asset.body_label)
            roots = [j for j, parent in enumerate(asset.joint_parent) if parent == -1]
            mapping = asset.collapse_fixed_joints(joints_to_keep=roots)
            for i in range(len(be._link_names)):
                parent = mapping["body_merged_parent"].get(i, i)
                be._link_body_indices.append(start_b + mapping["body_remap"][parent])
                be._link_body_transforms.append(
                    mapping["body_merged_transform"].get(i, wp.transform_identity())
                )
            b.add_builder(asset)
        else:
            shape_start = b.shape_count
            b.add_mjcf(os.fspath(path), **mjcf_kwargs)
            if preserve_plane_textures:
                add_textured_plane_visuals(b, path, shape_start)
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
        meshes = load_meshes_from_file(
            os.fspath(path),
            scale=np.array(sc, dtype=np.float64),
            maxhullvert=int(entity_config.get("maxhullvert", 64)),
        )
        mesh_mass = _parse_entity_mass(entity_config)
        mesh_rho = _parse_entity_density(entity_config)
        if mesh_mass is not None:
            shape_cfg.density = 1.0
            body_mass = 0.0
        elif mesh_rho is not None:
            shape_cfg.density = mesh_rho
            body_mass = 0.0
        else:
            shape_cfg.density = 0.0
            body_mass = 1.0
        link = b.add_body(
            xform=_pose_from_entity_config(entity_config),
            mass=body_mass,
            label=f"mesh_{eid}",
            is_kinematic=is_kinematic,
        )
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
        if mesh_mass is not None:
            cur_mass = float(b.body_mass[link])
            if cur_mass > 0.0:
                scale_m = mesh_mass / cur_mass
                b.body_mass[link] = cur_mass * scale_m
                b.body_inertia[link] = b.body_inertia[link] * scale_m
            else:
                b.body_mass[link] = mesh_mass
        if b.joint_count > j0:
            be.kinematic_joint_q_start = int(b.joint_q_start[b.joint_count - 1])
        if is_kinematic:
            be.is_kinematic_primitive = True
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
