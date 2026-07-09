"""Types for Agent vision capture manifests."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(slots=True)
class VisionViewSpec:
    view_id: str
    view_kind: str
    pos: tuple[float, float, float]
    lookat: tuple[float, float, float]
    up: tuple[float, float, float] = (0.0, 0.0, 1.0)
    res: tuple[int, int] = (640, 480)
    fov: float = 60.0
    output: tuple[str, ...] = ("rgb",)
    gui: bool = False
    context: dict[str, Any] = field(default_factory=dict)

    def camera_config(self) -> dict[str, Any]:
        return {
            "pos": tuple(float(x) for x in self.pos),
            "lookat": tuple(float(x) for x in self.lookat),
            "up": tuple(float(x) for x in self.up),
            "res": tuple(int(x) for x in self.res),
            "fov": float(self.fov),
            "output": tuple(str(x) for x in self.output),
            "GUI": bool(self.gui),
        }


@dataclass(slots=True)
class VisionCaptureRequest:
    run_id: str
    phase: str
    output_dir: Path
    task_text: str = ""
    scene_yaml: str = ""
    subtask_index: int | None = None
    primitive_index: int | None = None
    tool: str = ""
    source_object: str = ""
    target_object: str = ""
    target_region: str = ""
    views: list[VisionViewSpec] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class VisionCaptureItem:
    view_id: str
    view_kind: str
    camera_handle: str = ""
    camera_config: dict[str, Any] = field(default_factory=dict)
    image_path: str = ""
    width: int = 0
    height: int = 0
    ok: bool = False
    error: str = ""
    context: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=utc_now_iso)


@dataclass(slots=True)
class VisionCaptureManifest:
    run_id: str
    phase: str
    output_dir: str
    task_text: str = ""
    scene_yaml: str = ""
    capture_time: str = field(default_factory=utc_now_iso)
    subtask_index: int | None = None
    primitive_index: int | None = None
    tool: str = ""
    source_object: str = ""
    target_object: str = ""
    target_region: str = ""
    captures: list[VisionCaptureItem] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_request(cls, req: VisionCaptureRequest) -> VisionCaptureManifest:
        return cls(
            run_id=req.run_id,
            phase=req.phase,
            output_dir=str(req.output_dir),
            task_text=req.task_text,
            scene_yaml=req.scene_yaml,
            subtask_index=req.subtask_index,
            primitive_index=req.primitive_index,
            tool=req.tool,
            source_object=req.source_object,
            target_object=req.target_object,
            target_region=req.target_region,
            metadata=dict(req.metadata),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
