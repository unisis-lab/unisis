from __future__ import annotations

import numpy as np

from ..grasp.geometry import (
    merge_trimesh,
    normalize,
    quat_to_rotmat_wxyz,
    rotmat_to_quat_wxyz,
)
from ..shape import (
    CompositeShapeEngine,
    ExplicitAxisShapeEngine,
    MediumTubeRackShapeEngine,
    PcaShapeEngine,
    ScrewRackHoleShapeEngine,
    ShapeContext,
    ZAlignedShapeEngine,
)
from .base import BaseContactEngine
from .models import ContactCandidate, ContactContext


class AxisToHoleContactEngine(BaseContactEngine):
    """Generate a simple axis-to-hole contact candidate."""

    name = "axis_to_hole"

    def _generate_raw_candidates(
        self, grasped_mesh, target_mesh, context: ContactContext
    ) -> list[ContactCandidate]:
        grasped_mesh = merge_trimesh(grasped_mesh)
        target_mesh = merge_trimesh(target_mesh)

        metadata = dict(context.metadata)
        grasped_shape_engine = _build_shape_engine(
            metadata.get("grasped_shape_engine"),
            default_engine_name="pca",
            role="grasped",
        )
        target_shape_engine = _build_shape_engine(
            metadata.get("target_shape_engine"),
            default_engine_name="z_aligned",
            role="target",
        )
        grasped_features = grasped_shape_engine.run(
            grasped_mesh,
            ShapeContext(
                object_pos=context.grasped_object_pos,
                object_quat_wxyz=context.grasped_object_quat_wxyz,
            ),
        )
        if not grasped_features:
            raise ValueError("Grasped shape engine returned no shape features.")
        grasped_feature = grasped_features[0]
        target_features = target_shape_engine.run(
            target_mesh,
            ShapeContext(
                object_pos=context.target_object_pos,
                object_quat_wxyz=context.target_object_quat_wxyz,
            ),
        )
        if not target_features:
            raise ValueError("Target shape engine returned no shape features.")
        target_feature = target_features[0]

        current_object_rot = quat_to_rotmat_wxyz(context.grasped_object_quat_wxyz)

        # `grasped_center` is a local mesh-space reference point for the grasped
        # object. It is not guaranteed to be the visible geometric center.
        grasped_center = np.asarray(
            grasped_feature.metadata["local_center"],
            dtype=np.float64,
        )
        # The PCA feature provides the grasped object's principal local axis.
        primary_axis_local = normalize(
            np.asarray(
                grasped_feature.metadata["primary_axis_local"],
                dtype=np.float64,
            )
        )
        contact_kwargs = dict(context.metadata.get("contact_kwargs", {}))
        contact_end = str(contact_kwargs.get("contact_end", "down")).lower()
        if contact_end not in {"up", "down"}:
            raise ValueError(
                "axis_to_hole contact_kwargs['contact_end'] must be either 'up' or 'down'."
            )
        # `contact_end` selects which end of the PCA axis should be used as the
        # assembly tip. That selected local direction is then used consistently
        # for both pose alignment and contact-point extraction.
        contact_axis_local = (
            primary_axis_local.copy()
            if contact_end == "up"
            else -primary_axis_local.copy()
        )
        current_contact_axis_world = normalize(current_object_rot @ contact_axis_local)
        hole_axis_world = normalize(target_feature.axis_dir)
        insertion_dir_world = -hole_axis_world

        # Rotate the grasped object so its primary axis aligns with the target
        # insertion direction.
        # TODO: This currently only constrains the main axis alignment. We still
        # do not resolve the roll/yaw ambiguity around the insertion axis, so
        # axis-symmetric objects can end up with inconsistent around-axis
        # orientation. Add a secondary feature or reference direction to make
        # the final contact orientation fully determined.
        align_rot = _rotation_matrix_aligning(
            current_contact_axis_world,
            insertion_dir_world,
        )
        desired_object_rot = align_rot @ current_object_rot
        desired_object_quat = rotmat_to_quat_wxyz(desired_object_rot)

        # Project the mesh vertices onto the PCA axis and use the farthest point
        # along that direction as the tube tip for contact alignment. `tip_local`
        # is a local mesh-space point on the grasped object, not the mesh origin.
        local_vertices = np.asarray(grasped_mesh.vertices, dtype=np.float64)
        centered_vertices = local_vertices - grasped_center[None, :]
        axis_projection = centered_vertices @ contact_axis_local
        tip_local = grasped_center + contact_axis_local * float(axis_projection.max())
        # `hole_center_world` is the target world-space point that the local tip
        # should land on. It comes from the target shape feature, not from the
        # target mesh origin or bounding-box center.
        hole_center_world = np.asarray(target_feature.center_pos, dtype=np.float64)

        # Place the rotated tip onto the target center and back off along the
        # insertion direction to generate a pre-contact pose. `object_contact_pos`
        # is the world position of the grasped mesh origin after alignment, so it
        # may differ noticeably from the visible tube center.
        object_contact_pos = hole_center_world - desired_object_rot @ tip_local
        precontact_offset = min(
            context.precontact_offset,
            context.max_approach_distance,
        )
        object_precontact_pos = (
            object_contact_pos - insertion_dir_world * precontact_offset
        )

        return [
            ContactCandidate(
                object_contact_pos=object_contact_pos,
                object_contact_quat=desired_object_quat,
                object_precontact_pos=object_precontact_pos,
                object_precontact_quat=desired_object_quat,
                approach_dir=insertion_dir_world,
                score=1.0,
                source=self.name,
                label="axis_to_hole_center_align",
                metadata={
                    "grasped_center": grasped_center,
                    "target_center_world": hole_center_world,
                    "grasped_shape_feature": grasped_feature,
                    "target_shape_feature": target_feature,
                    "contact_end": contact_end,
                    "contact_axis_local": contact_axis_local,
                    "primary_axis_local": primary_axis_local,
                    "tip_local": tip_local,
                    "hole_axis_world": hole_axis_world,
                },
            )
        ]


def _build_shape_engine(
    engine_spec: dict[str, dict[str, object]] | None,
    *,
    default_engine_name: str,
    role: str,
) -> CompositeShapeEngine:
    if engine_spec is None:
        engine_spec = {default_engine_name: {}}
    if not isinstance(engine_spec, dict) or not engine_spec:
        raise ValueError(
            f"{role}_shape_engine must be a non-empty mapping from engine name to engine parameters."
        )
    if len(engine_spec) != 1:
        raise ValueError(
            f"{role}_shape_engine currently supports exactly one engine entry."
        )

    engine_name, engine_params = next(iter(engine_spec.items()))
    if engine_params is None:
        engine_params = {}
    if not isinstance(engine_params, dict):
        raise ValueError(
            f"{role}_shape_engine[engine_name] must be a mapping of engine-specific parameters."
        )

    engine_factory = {
        "explicit_axis": ExplicitAxisShapeEngine,
        "pca": PcaShapeEngine,
        "z_aligned": ZAlignedShapeEngine,
        "medium_tube_rack": MediumTubeRackShapeEngine,
        "screw_rack_hole": ScrewRackHoleShapeEngine,
    }.get(str(engine_name))
    if engine_factory is None:
        raise ValueError(f"Unsupported {role} shape engine {engine_name!r}.")
    return CompositeShapeEngine([engine_factory(**engine_params)])


def _rotation_matrix_aligning(source_vec, target_vec) -> np.ndarray:
    source = normalize(source_vec)
    target = normalize(target_vec)
    cross = np.cross(source, target)
    dot = float(np.clip(np.dot(source, target), -1.0, 1.0))

    if np.linalg.norm(cross) < 1e-8:
        if dot > 0.0:
            return np.eye(3, dtype=np.float64)
        helper = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(source[0]) > 0.9:
            helper = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        axis = normalize(np.cross(source, helper))
        return _axis_angle_to_rotmat(axis, np.pi)

    axis = normalize(cross)
    angle = np.arccos(dot)
    return _axis_angle_to_rotmat(axis, angle)


def _axis_angle_to_rotmat(axis, angle) -> np.ndarray:
    x, y, z = normalize(axis)
    c = np.cos(angle)
    s = np.sin(angle)
    one_minus_c = 1.0 - c
    return np.array(
        [
            [
                c + x * x * one_minus_c,
                x * y * one_minus_c - z * s,
                x * z * one_minus_c + y * s,
            ],
            [
                y * x * one_minus_c + z * s,
                c + y * y * one_minus_c,
                y * z * one_minus_c - x * s,
            ],
            [
                z * x * one_minus_c - y * s,
                z * y * one_minus_c + x * s,
                c + z * z * one_minus_c,
            ],
        ],
        dtype=np.float64,
    )
