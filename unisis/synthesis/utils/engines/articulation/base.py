from __future__ import annotations

from typing import Any

from .models import ApproachCandidate, ArticulationContext, ExecuteSpec


class BaseApproachEngine:
    """Computes a pre-contact end-effector pose for approach_articulation."""

    name = "base"

    @classmethod
    def allowed_init_keys(cls) -> set[str]:
        return set()

    @classmethod
    def allowed_context_keys(cls) -> set[str]:
        return set()

    def run(
        self,
        *,
        entity: Any,
        link_name: str,
        link_mesh_entity: Any,
        common_context: ArticulationContext,
        private_context: dict[str, Any] | None = None,
    ) -> list[ApproachCandidate]:
        return self.generate_candidates(
            entity=entity,
            link_name=link_name,
            link_mesh_entity=link_mesh_entity,
            common_context=common_context,
            private_context=private_context,
        )

    def generate_candidates(
        self,
        *,
        entity: Any,
        link_name: str,
        link_mesh_entity: Any,
        common_context: ArticulationContext,
        private_context: dict[str, Any] | None = None,
    ) -> list[ApproachCandidate]:
        candidates = self._generate_raw_candidates(
            entity=entity,
            link_name=link_name,
            link_mesh_entity=link_mesh_entity,
            common_context=common_context,
            private_context=private_context or {},
        )
        if common_context.budget > 0:
            return candidates[: common_context.budget]
        return candidates

    def _generate_raw_candidates(
        self,
        *,
        entity: Any,
        link_name: str,
        link_mesh_entity: Any,
        common_context: ArticulationContext,
        private_context: dict[str, Any],
    ) -> list[ApproachCandidate]:
        raise NotImplementedError


class BaseExecuteEngine:
    """Computes push execution targets for execute_articulation."""

    name = "base"

    @classmethod
    def allowed_init_keys(cls) -> set[str]:
        return set()

    @classmethod
    def allowed_context_keys(cls) -> set[str]:
        return set()

    def run(
        self,
        *,
        entity: Any,
        link_name: str,
        link_mesh_entity: Any,
        current_push_center: Any,
        current_hand_quat: Any,
        common_context: ArticulationContext,
        private_context: dict[str, Any] | None = None,
    ) -> ExecuteSpec:
        return self.generate_spec(
            entity=entity,
            link_name=link_name,
            link_mesh_entity=link_mesh_entity,
            current_push_center=current_push_center,
            current_hand_quat=current_hand_quat,
            common_context=common_context,
            private_context=private_context or {},
        )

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
        raise NotImplementedError
