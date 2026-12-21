from __future__ import annotations

from typing import Any

from .base import BaseApproachEngine
from .geometry import (
    direction_to_world,
    hand_pose_for_push,
    pick_contact_point,
    resolve_push_direction,
)
from .models import ApproachCandidate, ArticulationContext


class PushApproachEngine(BaseApproachEngine):
    name = "push"

    @classmethod
    def allowed_context_keys(cls) -> set[str]:
        return {
            "direction",
            "frame",
            "offset",
            "contact_point",
            "face_percentile",
            "approach_style",
            "approach_direction",
            "closing_axis",
            "closing_axis_frame",
            "closing_axis_angle_deg",
            "closing_axis_rotation_deg",
            "approach_rotation_deg",
            "step_size",
        }

    def _generate_raw_candidates(
        self,
        *,
        entity: Any,
        link_name: str,
        link_mesh_entity: Any,
        common_context: ArticulationContext,
        private_context: dict[str, Any],
    ) -> list[ApproachCandidate]:
        del common_context

        frame = str(private_context.get("frame", "world")).lower()
        offset = float(private_context.get("offset", 0.06))
        push_direction, direction_source = resolve_push_direction(
            entity,
            link_name,
            link_mesh_entity,
            direction=private_context.get("direction"),
            frame=frame,
        )
        link_pos, link_quat = entity.get_link_pose(link_name)
        contact_point, contact_source = pick_contact_point(
            link_mesh_entity,
            link_pos=link_pos,
            link_quat=link_quat,
            push_direction=push_direction,
            contact_point=private_context.get("contact_point"),
            face_percentile=float(private_context.get("face_percentile", 15.0)),
        )
        approach_style = str(private_context.get("approach_style", "along_push"))
        approach_axis_override = None
        if private_context.get("approach_direction") is not None:
            approach_axis_override, approach_dir_source = direction_to_world(
                private_context["approach_direction"],
                frame=frame,
                link_pos=link_pos,
                link_quat=link_quat,
            )
        else:
            approach_dir_source = None
        if "closing_axis_angle_deg" in private_context:
            closing_axis_angle_deg = float(private_context["closing_axis_angle_deg"])
        else:
            closing_axis_angle_deg = float(
                private_context.get("approach_rotation_deg", 0.0)
            )
        push_center_pos, hand_quat, pose_metadata = hand_pose_for_push(
            contact_point,
            push_direction,
            offset=offset,
            approach_style=approach_style,
            approach_axis_override=approach_axis_override,
            closing_axis=private_context.get("closing_axis"),
            closing_axis_frame=str(private_context.get("closing_axis_frame", "world")),
            closing_axis_angle_deg=closing_axis_angle_deg,
            closing_axis_rotation_deg=float(
                private_context.get("closing_axis_rotation_deg", 0.0)
            ),
            link_quat=link_quat,
        )
        return [
            ApproachCandidate(
                push_center_pos=push_center_pos,
                hand_quat=hand_quat,
                push_direction=push_direction,
                contact_point=contact_point,
                metadata={
                    "direction_source": direction_source,
                    "contact_source": contact_source,
                    "approach_style": approach_style,
                    "approach_direction_source": approach_dir_source,
                    "frame": frame,
                    "offset": offset,
                    **pose_metadata,
                },
            )
        ]
