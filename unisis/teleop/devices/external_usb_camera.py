"""USB camera selection helpers for real-robot teleoperation and capture.

Select by AVFoundation uniqueID substring or explicit device name rather than
enumeration index, which shifts whenever virtual or depth cameras are present.
"""

from __future__ import annotations

import os
from typing import Any, Iterable

_DEFAULT_EXTERNAL_MARKS = ("0c456368", "0c456362")
_DEFAULT_EXTERNAL_NAME = "USB摄像头"
_DEFAULT_WRIST_MARK = "1e450209"
_BLOCKED_NAME_PARTS = ("obs", "facetime", "realsense")


def _name(device: Any) -> str:
    return str(device.localizedName())


def _unique_id(device: Any) -> str:
    return str(device.uniqueID())


def _blocked(name: str) -> bool:
    lowered = name.lower()
    return any(part in lowered for part in _BLOCKED_NAME_PARTS)


def _env_marks(var_name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = os.environ.get(var_name, "").strip()
    if not raw:
        return default
    parts = tuple(p.strip().lower() for p in raw.split(",") if p.strip())
    return parts or default


def _wrist_mark(wrist_id_mark: str | None = None) -> str:
    if wrist_id_mark:
        return str(wrist_id_mark).strip().lower()
    return os.environ.get("UNISIS_WRIST_USB_CAMERA_ID_MARK", _DEFAULT_WRIST_MARK).strip().lower()


def _is_wrist(device: Any, *, wrist_id_mark: str | None = None) -> bool:
    mark = _wrist_mark(wrist_id_mark)
    return bool(mark) and mark in _unique_id(device).lower()


def _scene_devices(
    devices: list[Any], *, wrist_id_mark: str | None = None
) -> list[Any]:
    return [
        device
        for device in devices
        if not _is_wrist(device, wrist_id_mark=wrist_id_mark)
        and not _blocked(_name(device))
    ]


def pick_wrist_usb_camera(
    devices: list[Any], *, wrist_id_mark: str | None = None
) -> Any:
    """Return the follower wrist camera. Raises if it is not plugged in."""
    mark = _wrist_mark(wrist_id_mark)
    for device in devices:
        if _is_wrist(device, wrist_id_mark=mark) and not _blocked(_name(device)):
            return device
    seen = ", ".join(f"{_name(d)} ({_unique_id(d)})" for d in devices) or "none"
    raise RuntimeError(
        f"Wrist USB camera not found (want id containing {mark}). Seen: {seen}"
    )


def pick_external_usb_camera(
    devices: list[Any],
    *,
    id_marks: Iterable[str] | None = None,
    device_name: str | None = None,
    wrist_id_mark: str | None = None,
) -> Any:
    """Return the fixed scene camera, excluding wrist/virtual/depth devices."""
    marks = (
        tuple(str(m).strip().lower() for m in id_marks if str(m).strip())
        if id_marks is not None
        else _env_marks("UNISIS_EXTERNAL_USB_CAMERA_ID_MARKS", _DEFAULT_EXTERNAL_MARKS)
    )
    target_name = (
        device_name
        if device_name is not None
        else os.environ.get("UNISIS_EXTERNAL_USB_CAMERA_NAME", _DEFAULT_EXTERNAL_NAME)
    )
    scene = _scene_devices(devices, wrist_id_mark=wrist_id_mark)
    for mark in marks:
        for device in scene:
            if mark in _unique_id(device).lower():
                return device
    if target_name:
        for device in scene:
            if _name(device) == target_name:
                return device
    seen = ", ".join(f"{_name(d)} ({_unique_id(d)})" for d in devices) or "none"
    raise RuntimeError(
        f"External USB camera not found (want id containing {marks}). Seen: {seen}"
    )


def list_video_devices() -> list[Any]:
    """Enumerate AVFoundation video capture devices on macOS."""
    import objc

    objc.loadBundle(
        "AVFoundation",
        bundle_path="/System/Library/Frameworks/AVFoundation.framework",
        module_globals=globals(),
    )
    capture_device = objc.lookUpClass("AVCaptureDevice")
    devices = capture_device.devicesWithMediaType_("vide")
    return list(devices or [])
