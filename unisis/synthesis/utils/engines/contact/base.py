from __future__ import annotations

from typing import Iterable

import numpy as np

from .models import ContactCandidate, ContactContext


class BaseContactEngine:
    """Base class for contact candidate generation engines."""

    name = "base"

    def run(
        self, grasped_mesh, target_mesh, context: ContactContext
    ) -> list[ContactCandidate]:
        return self.generate_candidates(
            grasped_mesh=grasped_mesh,
            target_mesh=target_mesh,
            context=context,
        )

    def generate_candidates(
        self, grasped_mesh, target_mesh, context: ContactContext
    ) -> list[ContactCandidate]:
        candidates = self._generate_raw_candidates(
            grasped_mesh=grasped_mesh,
            target_mesh=target_mesh,
            context=context,
        )
        return self.postprocess_candidates(candidates, context)

    def _generate_raw_candidates(
        self, grasped_mesh, target_mesh, context: ContactContext
    ) -> list[ContactCandidate]:
        raise NotImplementedError

    def postprocess_candidates(
        self,
        candidates: Iterable[ContactCandidate],
        context: ContactContext,
    ) -> list[ContactCandidate]:
        deduped = self.deduplicate_candidates(list(candidates), context)
        deduped.sort(key=lambda candidate: candidate.score, reverse=True)
        if context.budget > 0:
            return deduped[: context.budget]
        return deduped

    def deduplicate_candidates(
        self,
        candidates: list[ContactCandidate],
        context: ContactContext,
    ) -> list[ContactCandidate]:
        deduped: list[ContactCandidate] = []
        quat_dot_threshold = np.cos(np.deg2rad(context.dedup_rot_tol_deg) * 0.5)
        for candidate in candidates:
            is_duplicate = False
            for kept in deduped:
                if (
                    np.linalg.norm(
                        candidate.object_contact_pos - kept.object_contact_pos
                    )
                    > context.dedup_pos_tol
                ):
                    continue
                if (
                    abs(
                        float(
                            np.dot(
                                candidate.object_contact_quat,
                                kept.object_contact_quat,
                            )
                        )
                    )
                    < quat_dot_threshold
                ):
                    continue
                is_duplicate = True
                break
            if not is_duplicate:
                deduped.append(candidate)
        return deduped


class CompositeContactEngine(BaseContactEngine):
    """Combine multiple engines into one candidate set."""

    name = "composite"

    def __init__(self, engines: Iterable[BaseContactEngine]):
        self.engines = list(engines)

    def _generate_raw_candidates(
        self, grasped_mesh, target_mesh, context: ContactContext
    ) -> list[ContactCandidate]:
        candidates: list[ContactCandidate] = []
        for engine in self.engines:
            candidates.extend(
                engine._generate_raw_candidates(
                    grasped_mesh=grasped_mesh,
                    target_mesh=target_mesh,
                    context=context,
                )
            )
        return candidates


class ContactEngine(CompositeContactEngine):
    """Backward-friendly alias for combining multiple contact engines."""

    name = "contact"
