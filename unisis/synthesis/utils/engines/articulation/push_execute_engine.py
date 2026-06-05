from __future__ import annotations

from typing import Any

import numpy as np

from ..grasp.geometry import to_numpy
from .base import BaseExecuteEngine
from .geometry import resolve_push_direction
from .models import ArticulationContext, ExecuteSpec


class PushExecuteEngine(BaseExecuteEngine):
    name = "push"

    @classmethod
    def allowed_context_keys(cls) -> set[str]:
        return {"direction", "frame", "distance", "step_size", "hold_orientation"}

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
        del common_context

        if "distance" not in private_context:
            raise ValueError(
                "articulation_engine.push context requires 'distance' for execute."
            )

        frame = str(private_context.get("frame", "world")).lower()
        distance = float(private_context["distance"])
        step_size = float(private_context.get("step_size", 0.002))
        hold_orientation = bool(private_context.get("hold_orientation", True))

        push_direction, direction_source = resolve_push_direction(
            entity,
            link_name,
            link_mesh_entity,
            direction=private_context.get("direction"),
            frame=frame,
        )

        push_center = to_numpy(current_push_center).astype(np.float64).reshape(3)
        hand_quat = to_numpy(current_hand_quat).astype(np.float64).reshape(4)
        target_push_center = push_center + push_direction * distance
        target_hand_quat = hand_quat.copy() if hold_orientation else hand_quat.copy()

        return ExecuteSpec(
            target_push_center=target_push_center,
            target_hand_quat=target_hand_quat,
            push_direction=push_direction,
            distance=distance,
            step_size=step_size,
            metadata={
                "direction_source": direction_source,
                "hold_orientation": hold_orientation,
            },
        )
