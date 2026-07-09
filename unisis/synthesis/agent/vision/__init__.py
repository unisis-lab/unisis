"""Vision capture helpers for the synthesis agent."""

from .capture import capture_views, write_manifest_json
from .types import (
    VisionCaptureItem,
    VisionCaptureManifest,
    VisionCaptureRequest,
    VisionViewSpec,
)
from .viewpoints import (
    build_fixed_view_specs,
    build_hybrid_view_specs,
    build_relative_view_specs,
)

__all__ = [
    "VisionCaptureItem",
    "VisionCaptureManifest",
    "VisionCaptureRequest",
    "VisionViewSpec",
    "build_fixed_view_specs",
    "build_hybrid_view_specs",
    "build_relative_view_specs",
    "capture_views",
    "write_manifest_json",
]
