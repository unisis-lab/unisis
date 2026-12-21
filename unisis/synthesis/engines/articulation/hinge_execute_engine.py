from __future__ import annotations

from typing import Any

import numpy as np

from ..grasp.geometry import (
    normalize,
    quat_to_rotmat_wxyz,
    rotmat_to_quat_wxyz,
    to_numpy,
    transform_dir,
    transform_point,
)
from .base import BaseExecuteEngine
from .geometry import rotate_point_about_axis, rotation_matrix_about_axis
from .models import ArticulationContext, ExecuteSpec


class HingeExecuteEngine(BaseExecuteEngine):
    name = "hinge"

    @classmethod
    def allowed_context_keys(cls) -> set[str]:
        return {
            "joint",
            "target_joint_position",
            "angle_deg",
            "angle_rad",
            "axis",
            "axis_point",
            "frame",
            "step_size",
            "hold_orientation",
        }

    def generate_spec(
        self,
        *,
        entity: Any,
        link_name: str,
        link_mesh_entity: Any,
        current_push_center: Any,
        current_hand_quat: Any,
        common_context: ArticulationContext,
        private_context: dict[str, Any],
    ) -> ExecuteSpec:
        del link_mesh_entity, common_context

        step_size = float(private_context.get("step_size", 0.002))
        hold_orientation = bool(private_context.get("hold_orientation", True))
        frame = str(private_context.get("frame", "world")).lower()
        if frame not in {"world", "link"}:
            raise ValueError(
                "articulation_engine.hinge context frame must be 'world' or 'link'."
            )

        link_pos, link_quat = entity.get_link_pose(link_name)
        joint_info = self._resolve_joint_info(entity, link_name, private_context)
        axis, axis_source = self._resolve_axis(
            joint_info=joint_info,
            private_context=private_context,
            frame=frame,
            link_quat=link_quat,
        )
        axis_point, axis_point_source = self._resolve_axis_point(
            joint_info=joint_info,
            private_context=private_context,
            frame=frame,
            link_pos=link_pos,
            link_quat=link_quat,
        )
        angle_rad, angle_source = self._resolve_angle_rad(
            entity=entity,
            joint_info=joint_info,
            private_context=private_context,
        )

        push_center = to_numpy(current_push_center).astype(np.float64).reshape(3)
        hand_quat = to_numpy(current_hand_quat).astype(np.float64).reshape(4)
        target_push_center = rotate_point_about_axis(
            push_center,
            axis_point=axis_point,
            axis=axis,
            angle_rad=angle_rad,
        )
        if hold_orientation:
            target_hand_quat = hand_quat.copy()
        else:
            target_rot = rotation_matrix_about_axis(
                axis, angle_rad
            ) @ quat_to_rotmat_wxyz(hand_quat)
            target_hand_quat = rotmat_to_quat_wxyz(target_rot)

        displacement = target_push_center - push_center
        distance = float(np.linalg.norm(displacement))
        push_direction = normalize(displacement)
        if np.linalg.norm(push_direction) < 1e-8:
            push_direction = normalize(np.cross(axis, np.array([1.0, 0.0, 0.0])))
            if np.linalg.norm(push_direction) < 1e-8:
                push_direction = normalize(np.cross(axis, np.array([0.0, 1.0, 0.0])))

        return ExecuteSpec(
            target_push_center=target_push_center,
            target_hand_quat=target_hand_quat,
            push_direction=push_direction,
            distance=distance,
            step_size=step_size,
            rotation_axis=axis,
            rotation_axis_point=axis_point,
            rotation_angle_rad=angle_rad,
            metadata={
                "angle_source": angle_source,
                "axis_source": axis_source,
                "axis_point_source": axis_point_source,
                "frame": frame,
                "hold_orientation": hold_orientation,
            },
        )

    def _resolve_joint_info(
        self,
        entity: Any,
        link_name: str,
        private_context: dict[str, Any],
    ) -> dict[str, Any] | None:
        joint_name = private_context.get("joint")
        if joint_name is not None:
            if not hasattr(entity, "get_joint"):
                raise ValueError("Target object does not support joint lookup.")
            joint_info = entity.get_joint(str(joint_name))
            if joint_info is None:
                raise ValueError(f"Joint {joint_name!r} was not found.")
            return joint_info

        if not hasattr(entity, "get_link_joints"):
            return None
        connected_joints = entity.get_link_joints(link_name)
        if len(connected_joints) == 1:
            return connected_joints[0]
        return None

    def _resolve_axis(
        self,
        *,
        joint_info: dict[str, Any] | None,
        private_context: dict[str, Any],
        frame: str,
        link_quat: Any,
    ) -> tuple[np.ndarray, str]:
        if private_context.get("axis") is not None:
            axis = to_numpy(private_context["axis"]).astype(np.float64).reshape(3)
            source = "explicit"
        elif joint_info is not None and joint_info.get("anchor_axis") is not None:
            axis = to_numpy(joint_info["anchor_axis"]).astype(np.float64).reshape(3)
            source = f"joint:{joint_info.get('name', 'unknown')}"
        else:
            raise ValueError(
                "articulation_engine.hinge context requires 'axis' or a joint "
                "with anchor_axis."
            )

        if frame == "link" and not source.startswith("joint:"):
            axis = transform_dir(link_quat, axis)
        axis = normalize(axis)
        if np.linalg.norm(axis) < 1e-8:
            raise ValueError("hinge rotation axis must be non-zero.")
        return axis, source

    def _resolve_axis_point(
        self,
        *,
        joint_info: dict[str, Any] | None,
        private_context: dict[str, Any],
        frame: str,
        link_pos: Any,
        link_quat: Any,
    ) -> tuple[np.ndarray, str]:
        if private_context.get("axis_point") is not None:
            axis_point = (
                to_numpy(private_context["axis_point"]).astype(np.float64).reshape(3)
            )
            source = "explicit"
        elif joint_info is not None and joint_info.get("anchor_position") is not None:
            axis_point = (
                to_numpy(joint_info["anchor_position"]).astype(np.float64).reshape(3)
            )
            source = f"joint:{joint_info.get('name', 'unknown')}"
        elif joint_info is not None:
            axis_point = to_numpy(link_pos).astype(np.float64).reshape(3)
            source = "link_pose_fallback"
        else:
            raise ValueError(
                "articulation_engine.hinge context requires 'axis_point' or a joint "
                "with anchor_position."
            )

        if (
            frame == "link"
            and source != "link_pose_fallback"
            and not source.startswith("joint:")
        ):
            axis_point = transform_point(link_pos, link_quat, axis_point)
        return axis_point, source

    def _resolve_angle_rad(
        self,
        *,
        entity: Any,
        joint_info: dict[str, Any] | None,
        private_context: dict[str, Any],
    ) -> tuple[float, str]:
        if private_context.get("target_joint_position") is not None:
            current_position = self._current_joint_position(entity, joint_info)
            target_position = float(private_context["target_joint_position"])
            return target_position - current_position, "target_joint_position"

        if private_context.get("angle_rad") is not None:
            return float(private_context["angle_rad"]), "angle_rad"

        if private_context.get("angle_deg") is not None:
            return float(np.deg2rad(float(private_context["angle_deg"]))), "angle_deg"

        raise ValueError(
            "articulation_engine.hinge context requires 'target_joint_position', "
            "'angle_rad', or 'angle_deg'."
        )

    def _current_joint_position(
        self,
        entity: Any,
        joint_info: dict[str, Any] | None,
    ) -> float:
        joint_name = None if joint_info is None else joint_info.get("name")
        state = None
        if joint_name is not None and hasattr(entity, "get_joint_state_value"):
            state = entity.get_joint_state_value(str(joint_name))
        if isinstance(state, dict) and state.get("angle") is not None:
            return float(to_numpy(state["angle"]).reshape(-1)[0])
        if joint_info is not None and joint_info.get("position") is not None:
            return float(to_numpy(joint_info["position"]).reshape(-1)[0])
        raise ValueError(
            "target_joint_position requires a joint with a readable current position."
        )
