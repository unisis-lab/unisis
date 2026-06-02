from __future__ import annotations

from typing import Iterable

import numpy as np

from .models import PlacementContext, PlacementRegionCandidate


class BasePlacementRegionEngine:
    """Base class for placement region candidate generation engines."""

    name = "base"

    def run(
        self,
        object_mesh,
        target_mesh,
        context: PlacementContext,
    ) -> list[PlacementRegionCandidate]:
        relation = context.relation.strip().lower()
        if relation not in {"in", "on"}:
            raise ValueError("PlacementContext.relation must be 'in' or 'on'.")
        candidates = self.generate_candidates(
            object_mesh=object_mesh,
            target_mesh=target_mesh,
            context=context,
        )
        return self.postprocess_candidates(candidates, context)

    def generate_candidates(
        self,
        object_mesh,
        target_mesh,
        context: PlacementContext,
    ) -> list[PlacementRegionCandidate]:
        return self._generate_raw_candidates(
            object_mesh=object_mesh,
            target_mesh=target_mesh,
            context=context,
        )

    def _generate_raw_candidates(
        self,
        object_mesh,
        target_mesh,
        context: PlacementContext,
    ) -> list[PlacementRegionCandidate]:
        raise NotImplementedError

    def postprocess_candidates(
        self,
        candidates: Iterable[PlacementRegionCandidate],
        context: PlacementContext,
    ) -> list[PlacementRegionCandidate]:
        deduped = self.deduplicate_candidates(list(candidates), context)
        deduped.sort(key=lambda candidate: candidate.score, reverse=True)
        if context.budget > 0:
            return deduped[: context.budget]
        return deduped

    def deduplicate_candidates(
        self,
        candidates: list[PlacementRegionCandidate],
        context: PlacementContext,
    ) -> list[PlacementRegionCandidate]:
        deduped: list[PlacementRegionCandidate] = []
        pos_tol = float(context.metadata.get("dedup_pos_tol", 0.01))
        for candidate in candidates:
            duplicate = False
            for kept in deduped:
                if (
                    np.linalg.norm(candidate.placement_point - kept.placement_point)
                    <= pos_tol
                ):
                    duplicate = True
                    break
            if not duplicate:
                deduped.append(candidate)
        return deduped


class CompositePlacementRegionEngine(BasePlacementRegionEngine):
    """Combine multiple placement region engines into one candidate set."""

    name = "composite"

    def __init__(self, engines: Iterable[BasePlacementRegionEngine]):
        self.engines = list(engines)

    def _generate_raw_candidates(
        self,
        object_mesh,
        target_mesh,
        context: PlacementContext,
    ) -> list[PlacementRegionCandidate]:
        candidates: list[PlacementRegionCandidate] = []
        for engine in self.engines:
            candidates.extend(
                engine._generate_raw_candidates(
                    object_mesh=object_mesh,
                    target_mesh=target_mesh,
                    context=context,
                )
            )
        return candidates


class PlacementRegionEngine(CompositePlacementRegionEngine):
    """Backward-friendly alias for composing placement region engines."""

    name = "placement"
