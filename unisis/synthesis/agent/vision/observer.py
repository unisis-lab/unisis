"""Independent vision observer for revise-time visual guidance."""

from __future__ import annotations

import base64
import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from openai import OpenAI

from unisis.synthesis.agent.vision.types import VisionCaptureManifest
from unisis.utils.llm_client import completion_usage_dict, parse_json_object

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from unisis.synthesis.agent.llm_transcript import LLMTranscriptRecorder

_ENV_KEY = "UNISIS_VISION_LLM_API_KEY"
_ENV_BASE = "UNISIS_VISION_LLM_BASE_URL"
_ENV_MODEL = "UNISIS_VISION_LLM_MODEL"
_ENV_TIMEOUT = "UNISIS_VISION_LLM_TIMEOUT_S"
_ENV_MAX_IMAGES = "UNISIS_VISION_LLM_MAX_IMAGES"


@dataclass(frozen=True, slots=True)
class VisionLLMConfig:
    api_key: str
    base_url: str
    model: str
    timeout_s: float = 120.0
    max_images: int = 4

    @classmethod
    def from_env_optional(cls) -> "VisionLLMConfig | None":
        key = os.environ.get(_ENV_KEY, "").strip()
        model = os.environ.get(_ENV_MODEL, "").strip()
        if not key or not model:
            return None
        base = os.environ.get(_ENV_BASE, "").strip() or "https://api.openai.com/v1"
        timeout_s = float(os.environ.get(_ENV_TIMEOUT, "").strip() or "120")
        max_images = max(1, int(os.environ.get(_ENV_MAX_IMAGES, "").strip() or "4"))
        return cls(
            api_key=key,
            base_url=base,
            model=model,
            timeout_s=timeout_s,
            max_images=max_images,
        )


def _image_data_url(path: Path) -> str:
    raw = path.read_bytes()
    encoded = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _selected_captures(manifest: VisionCaptureManifest, max_images: int) -> list[Any]:
    ok_items = [item for item in manifest.captures if item.ok and item.image_path]
    preferred = {
        "front": 0,
        "top": 1,
        "rel_source_diag": 2,
        "rel_target_diag": 3,
        "left": 4,
        "right": 5,
        "rel_source_side": 6,
    }
    ok_items.sort(key=lambda item: preferred.get(item.view_id, 100))
    return ok_items[:max_images]


def _primitive_for_check(
    manifest: VisionCaptureManifest,
    primitive: dict[str, Any] | None,
) -> dict[str, Any]:
    if isinstance(primitive, dict) and primitive:
        return dict(primitive)
    metadata = manifest.metadata if isinstance(manifest.metadata, dict) else {}
    raw = metadata.get("primitive")
    if isinstance(raw, dict) and raw:
        return dict(raw)
    params = metadata.get("primitive_params")
    if isinstance(params, dict):
        return {
            "tool": str(metadata.get("tool") or manifest.tool or ""),
            "params": dict(params),
        }
    return {
        "tool": str(manifest.tool or ""),
        "params": {},
    }


def _observer_prompt(
    manifest: VisionCaptureManifest,
    *,
    output_language: str = "en",
) -> str:
    use_zh = str(output_language or "").strip().lower() == "zh"
    language_instruction = (
        "Use Chinese for all natural-language JSON values. Keep JSON keys in English.\n"
        if use_zh
        else "Use English for natural-language JSON values. Keep JSON keys in English.\n"
    )
    return (
        "You are a visual observer for a robot manipulation simulation. "
        "Analyze the rendered images and return ONLY JSON. Do not propose new "
        "primitive params; only describe visual evidence useful for revising the "
        "failed primitive.\n"
        f"{language_instruction}"
        "Expected JSON shape:\n"
        "{"
        '"view_summary":"...",'
        '"object_visibility":{"source_object_visible":true,'
        '"target_object_visible":true,"gripper_visible":true},'
        '"spatial_observation":{"gripper_object_relation":"...",'
        '"object_target_relation":"...","object_state":"..."},'
        '"failure_hypothesis":{"likely_cause":"...",'
        '"suggested_revise_focus":["..."],"confidence":"low|medium|high"}'
        "}\n"
        "Task and capture metadata:\n"
        f"- task_text: {manifest.task_text}\n"
        f"- phase: {manifest.phase}\n"
        f"- tool: {manifest.tool}\n"
        f"- source_object: {manifest.source_object}\n"
        f"- target_object: {manifest.target_object}\n"
        f"- target_region: {manifest.target_region}\n"
        f"- failure_reason: {manifest.metadata.get('failure_reason', '')}\n"
    )


def _check_prompt(
    manifest: VisionCaptureManifest,
    *,
    primitive: dict[str, Any],
    output_language: str = "en",
) -> str:
    use_zh = str(output_language or "").strip().lower() == "zh"
    language_instruction = (
        "Use Chinese for all natural-language JSON values. Keep JSON keys in English.\n"
        if use_zh
        else "Use English for natural-language JSON values. Keep JSON keys in English.\n"
    )
    return (
        "You are a visual success checker for a robot manipulation primitive. "
        "Analyze the rendered images and decide whether the primitive appears to "
        "have executed successfully. Return ONLY JSON.\n"
        f"{language_instruction}"
        "Expected JSON shape:\n"
        "{"
        '"success":true,'
        '"reason":"...",'
        '"confidence":"low|medium|high",'
        '"evidence":["..."],'
        '"failure_mode":"none|not_visible|not_grasped|not_lifted|misplaced|'
        'collision_or_drop|uncertain"'
        "}\n"
        "Use success=false when the images show a clear failure or when the "
        "important objects/gripper are not visible enough to judge. Use "
        'failure_mode="uncertain" when evidence is insufficient.\n'
        "Primitive to check:\n"
        f"{primitive}\n"
        "Capture metadata:\n"
        f"- phase: {manifest.phase}\n"
    )


def _request_vision_json(
    manifest: VisionCaptureManifest,
    *,
    cfg: VisionLLMConfig,
    prompt: str,
    ui_pump: Callable[[], None] | None = None,
    ui_pump_interval_s: float = 0.016,
    transcript_recorder: LLMTranscriptRecorder | None = None,
    transcript_phase: str = "vision_revise_guidance",
) -> dict[str, Any]:
    captures = _selected_captures(manifest, cfg.max_images)
    if not captures:
        return {
            "observer": "vision_llm",
            "ok": False,
            "reason": "NO_CAPTURED_IMAGES",
            "manifest": manifest.to_dict(),
        }

    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for item in captures:
        image_path = Path(item.image_path)
        content.append(
            {
                "type": "text",
                "text": (
                    f"view_id={item.view_id}, view_kind={item.view_kind}, "
                    f"context={item.context}"
                ),
            }
        )
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": _image_data_url(image_path)},
            }
        )

    resp = _create_chat_completion(
        cfg,
        content,
        ui_pump=ui_pump,
        ui_pump_interval_s=ui_pump_interval_s,
    )
    raw = (resp.choices[0].message.content or "").strip()
    usage = completion_usage_dict(getattr(resp, "usage", None))
    if transcript_recorder is not None:
        image_paths = [
            str(Path(item.image_path)) for item in captures if item.image_path
        ]
        transcript_recorder.record_turn(
            transcript_phase,
            [{"role": "user", "content": content}],
            raw,
            temperature=0.0,
            model=cfg.model,
            usage=usage or None,
            metadata={
                "manifest_path": str(Path(manifest.output_dir) / "manifest.json"),
                "image_paths": image_paths,
                "used_views": [item.view_id for item in captures],
            },
        )
    try:
        parsed = parse_json_object(raw)
    except Exception:
        parsed = {"raw": raw}
    return {
        "observer": "vision_llm",
        "ok": True,
        "model": cfg.model,
        "used_views": [item.view_id for item in captures],
        "observation": parsed,
    }


def _create_chat_completion(
    cfg: VisionLLMConfig,
    content: list[dict[str, Any]],
    *,
    ui_pump: Callable[[], None] | None = None,
    ui_pump_interval_s: float = 0.016,
) -> Any:
    def _blocking_create() -> Any:
        client = OpenAI(
            api_key=cfg.api_key,
            base_url=cfg.base_url,
            timeout=cfg.timeout_s,
        )
        return client.chat.completions.create(
            model=cfg.model,
            temperature=0.0,
            messages=[{"role": "user", "content": content}],
        )

    if ui_pump is None:
        return _blocking_create()

    result: list[Any] = []
    error: list[BaseException] = []
    done = threading.Event()

    def _worker() -> None:
        try:
            result.append(_blocking_create())
        except BaseException as exc:
            error.append(exc)
        finally:
            done.set()

    worker = threading.Thread(target=_worker, daemon=True)
    worker.start()
    interval = max(0.001, float(ui_pump_interval_s))
    while not done.is_set():
        try:
            ui_pump()
        except Exception as exc:
            logger.debug("observer ui_pump ignored error: %s", exc)
        time.sleep(interval)
    worker.join()
    if error:
        raise error[0]
    return result[0]


def observe_revise_vision(
    manifest: VisionCaptureManifest,
    *,
    config: VisionLLMConfig | None = None,
    output_language: str = "en",
    ui_pump: Callable[[], None] | None = None,
    transcript_recorder: LLMTranscriptRecorder | None = None,
) -> dict[str, Any] | None:
    """Return structured visual guidance for a revise prompt, or None if disabled."""
    cfg = config if config is not None else VisionLLMConfig.from_env_optional()
    if cfg is None:
        return None
    return _request_vision_json(
        manifest,
        cfg=cfg,
        prompt=_observer_prompt(manifest, output_language=output_language),
        ui_pump=ui_pump,
        transcript_recorder=transcript_recorder,
        transcript_phase="vision_revise_guidance",
    )


def observe_primitive_check(
    manifest: VisionCaptureManifest,
    *,
    config: VisionLLMConfig | None = None,
    output_language: str = "en",
    primitive: dict[str, Any] | None = None,
    ui_pump: Callable[[], None] | None = None,
) -> dict[str, Any] | None:
    """Return a VLM success/failure judgment for a primitive capture."""
    cfg = config if config is not None else VisionLLMConfig.from_env_optional()
    if cfg is None:
        return None
    return _request_vision_json(
        manifest,
        cfg=cfg,
        prompt=_check_prompt(
            manifest,
            primitive=_primitive_for_check(manifest, primitive),
            output_language=output_language,
        ),
        ui_pump=ui_pump,
    )
