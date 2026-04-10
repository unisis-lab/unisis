from __future__ import annotations

from typing import Iterable

import numpy as np

from .models import GraspCandidate, GraspContext


class BaseGraspEngine:
    """Base class for grasp candidate generation engines."""

    name = "base"

    def run(self, mesh, context: GraspContext) -> list[GraspCandidate]:
        return self.generate_candidates(mesh=mesh, context=context)

    def generate_candidates(self, mesh, context: GraspContext) -> list[GraspCandidate]:
        candidates = self._generate_raw_candidates(mesh=mesh, context=context)
        return self.postprocess_candidates(candidates, context)

    def _generate_raw_candidates(
        self, mesh, context: GraspContext
    ) -> list[GraspCandidate]:
        raise NotImplementedError

    def postprocess_candidates(
        self,
        candidates: Iterable[GraspCandidate],
        context: GraspContext,
    ) -> list[GraspCandidate]:
        deduped = self.deduplicate_candidates(list(candidates), context)
        deduped.sort(key=lambda candidate: candidate.score, reverse=True)
        if context.budget > 0:
            return deduped[: context.budget]
        return deduped

    def deduplicate_candidates(
        self,
        candidates: list[GraspCandidate],
        context: GraspContext,
    ) -> list[GraspCandidate]:
        deduped: list[GraspCandidate] = []
        quat_dot_threshold = np.cos(np.deg2rad(context.dedup_rot_tol_deg) * 0.5)
        for candidate in candidates:
            is_duplicate = False
            for kept in deduped:
                if np.linalg.norm(candidate.pos - kept.pos) > context.dedup_pos_tol:
                    continue
                if abs(candidate.width - kept.width) > context.dedup_width_tol:
                    continue
                if abs(float(np.dot(candidate.rot, kept.rot))) < quat_dot_threshold:
                    continue
                is_duplicate = True
                break
            if not is_duplicate:
                deduped.append(candidate)
        return deduped


class CompositeGraspEngine(BaseGraspEngine):
    """Combine multiple engines into one candidate set."""

    name = "composite"

    def __init__(self, engines: Iterable[BaseGraspEngine]):
        self.engines = list(engines)

    def _generate_raw_candidates(
        self, mesh, context: GraspContext
    ) -> list[GraspCandidate]:
        candidates: list[GraspCandidate] = []
        for engine in self.engines:
            candidates.extend(engine._generate_raw_candidates(mesh, context))
        return candidates


class GraspEngine(CompositeGraspEngine):
    """Backward-friendly alias for combining multiple grasp engines."""

    name = "grasp"
