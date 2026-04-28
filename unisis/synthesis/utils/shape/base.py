from __future__ import annotations

from typing import Iterable

from .models import ShapeContext, ShapeFeature


class BaseShapeEngine:
    """Base class for mesh shape feature extraction."""

    name = "base"

    def run(self, mesh, context: ShapeContext) -> list[ShapeFeature]:
        return self.extract_features(mesh=mesh, context=context)

    def extract_features(self, mesh, context: ShapeContext) -> list[ShapeFeature]:
        return self._extract_raw_features(mesh=mesh, context=context)

    def _extract_raw_features(self, mesh, context: ShapeContext) -> list[ShapeFeature]:
        raise NotImplementedError


class CompositeShapeEngine(BaseShapeEngine):
    """Combine multiple shape engines into one feature set."""

    name = "composite"

    def __init__(self, engines: Iterable[BaseShapeEngine]):
        self.engines = list(engines)

    def _extract_raw_features(self, mesh, context: ShapeContext) -> list[ShapeFeature]:
        features: list[ShapeFeature] = []
        for engine in self.engines:
            features.extend(engine._extract_raw_features(mesh, context))
        return features


class ShapeEngine(CompositeShapeEngine):
    """Backward-friendly alias for combining multiple shape engines."""

    name = "shape"
