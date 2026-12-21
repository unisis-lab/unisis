"""Persist raw LLM request/response transcripts for agent runs."""

from __future__ import annotations

import json
import re
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_DEFAULT_LLM_TRANSCRIPT_DIR = (
    Path(__file__).resolve().parents[3] / "outputs" / "agent_llm"
)


def default_llm_transcript_dir() -> Path:
    return _DEFAULT_LLM_TRANSCRIPT_DIR.resolve()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize_phase(phase: str) -> str:
    out = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(phase or "").strip())
    return out.strip("_") or "unknown"


@dataclass
class LLMTranscriptRecorder:
    """Write one JSON file per LLM turn plus a run-level index."""

    run_id: str
    output_dir: Path
    model_name: str
    run_dir_override: Path | None = None
    _turn: int = 0
    _entries: list[dict[str, Any]] = field(default_factory=list)

    @property
    def run_dir(self) -> Path:
        if self.run_dir_override is not None:
            return self.run_dir_override
        return self.output_dir / self.run_id

    def record_turn(
        self,
        phase: str,
        messages: list[dict[str, Any]],
        response: str,
        *,
        temperature: float | None = None,
        metadata: dict[str, Any] | None = None,
        model: str | None = None,
        usage: dict[str, Any] | None = None,
    ) -> Path:
        self._turn += 1
        phase_safe = _sanitize_phase(phase)
        filename = f"turn_{self._turn:04d}_{phase_safe}.json"
        turn_path = self.run_dir / filename
        turn_path.parent.mkdir(parents=True, exist_ok=True)
        model_name = str(model or self.model_name)

        payload: dict[str, Any] = {
            "run_id": self.run_id,
            "turn": self._turn,
            "phase": phase,
            "timestamp": _utc_now_iso(),
            "model": model_name,
            "messages": deepcopy(messages),
            "response": response,
            "metadata": deepcopy(metadata) if metadata else {},
        }
        if temperature is not None:
            payload["temperature"] = float(temperature)
        if usage:
            payload["usage"] = deepcopy(usage)

        with turn_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

        entry = {
            "turn": self._turn,
            "phase": phase,
            "file": filename,
            "model": model_name,
            "timestamp": payload["timestamp"],
        }
        if usage:
            entry["usage"] = deepcopy(usage)
        self._entries.append(entry)
        return turn_path

    def finalize(self) -> Path:
        index_path = self.run_dir / "index.json"
        index_path.parent.mkdir(parents=True, exist_ok=True)
        usage_totals = {
            key: sum(
                int(entry.get("usage", {}).get(key, 0) or 0) for entry in self._entries
            )
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        }
        body = {
            "run_id": self.run_id,
            "model": self.model_name,
            "turn_count": len(self._entries),
            "usage": usage_totals,
            "turns": list(self._entries),
        }
        with index_path.open("w", encoding="utf-8") as f:
            json.dump(body, f, ensure_ascii=False, indent=2)
        return self.run_dir
