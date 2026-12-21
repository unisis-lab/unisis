"""Human-maintained sub-templates: reusable task/scene patterns above raw YAML."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover
    yaml = None


@dataclass(frozen=True, slots=True)
class SubtemplateRecord:
    id: str
    title: str
    ontology: tuple[str, ...]
    description: str
    notes: str


def _dir() -> Path:
    return Path(__file__).resolve().parent / "subtemplates"


def load_all() -> list[SubtemplateRecord]:
    if yaml is None:
        raise RuntimeError("PyYAML required")
    out: list[SubtemplateRecord] = []
    d = _dir()
    if not d.is_dir():
        return out
    for p in sorted(d.glob("*.yaml")):
        with open(p, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        if not isinstance(raw, dict):
            continue
        oid = raw.get("id")
        if not oid:
            continue
        ont = raw.get("ontology") or []
        if not isinstance(ont, list):
            ont = []
        out.append(
            SubtemplateRecord(
                id=str(oid),
                title=str(raw.get("title", oid)),
                ontology=tuple(str(x) for x in ont),
                description=str(raw.get("description", "")),
                notes=str(raw.get("notes", "")),
            )
        )
    return out


def filter_by_ontology(records: list[SubtemplateRecord], kinds: list[str]) -> list[SubtemplateRecord]:
    if not kinds:
        return list(records)
    want = set(kinds)
    return [r for r in records if want.intersection(set(r.ontology))]


def format_for_prompt(records: list[SubtemplateRecord]) -> str:
    lines = []
    for r in records:
        lines.append(
            f"- id={r.id!r} title={r.title!r} ontology={list(r.ontology)}\n"
            f"  description: {r.description.strip()}\n"
            f"  notes: {r.notes.strip()}"
        )
    return "\n".join(lines) if lines else "(no sub-templates matched)"
