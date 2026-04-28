"""Index existing bundle YAMLs for ontology-filtered agent context (deduplication)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover
    yaml = None


@dataclass(frozen=True, slots=True)
class BundleTaskEntry:
    """One row in the catalog (one bundle file)."""

    path: Path
    task_name: str
    ontology_tags: tuple[str, ...]
    task_definition: Optional[str]
    description: str


def _task_block(doc: dict[str, Any]) -> Optional[dict[str, Any]]:
    if "task" in doc and isinstance(doc["task"], dict):
        return doc["task"]
    if "success" in doc:
        return {k: v for k, v in doc.items() if k != "scene"}
    return None


def _infer_ontology_from_name(name: str) -> list[str]:
    n = name.lower()
    out: list[str] = []
    if "egg" in n or "fragile" in n:
        out.append("over_squeeze")
    if "block" in n or "tower" in n or "stack" in n:
        if "tilt" not in n:
            out.append("instability")
    if "scissor" in n or "sharp" in n:
        out.append("collision")
    if "cup" in n or "tilt" in n or "glass" in n or "bowl" in n:
        out.append("tilt")
        out.append("over_squeeze")
    if "medicine" in n or "pill" in n:
        out.append("wrong_object")
    # dedupe
    seen: set[str] = set()
    uniq: list[str] = []
    for x in out:
        if x not in seen:
            seen.add(x)
            uniq.append(x)
    return uniq


def load_bundle_entry(path: Path) -> Optional[BundleTaskEntry]:
    if yaml is None:
        raise RuntimeError("PyYAML required")
    with open(path, "r", encoding="utf-8") as f:
        doc = yaml.safe_load(f)
    if not isinstance(doc, dict):
        return None
    tb = _task_block(doc)
    if not tb:
        return None
    name = str(tb.get("name", path.stem))
    tags = tb.get("ontology_tags")
    if isinstance(tags, list) and len(tags) > 0:
        ot = tuple(str(x).strip() for x in tags if str(x).strip())
    else:
        ot = tuple(_infer_ontology_from_name(name))
    td = tb.get("task_definition")
    task_definition = str(td).strip() if td else None
    desc = str(tb.get("description", ""))
    return BundleTaskEntry(
        path=path.resolve(),
        task_name=name,
        ontology_tags=ot,
        task_definition=task_definition,
        description=desc,
    )


def scan_bundle_directory(directory: Path) -> list[BundleTaskEntry]:
    """All ``*.yaml`` under ``directory`` (recursive), e.g. ``bundles/tilt+over_squeeze/*.yaml``."""
    directory = directory.resolve()
    rows: list[BundleTaskEntry] = []
    for p in sorted(directory.rglob("*.yaml")):
        if p.name.startswith("."):
            continue
        ent = load_bundle_entry(p)
        if ent:
            rows.append(ent)
    return rows


def filter_entries_for_ontology(
    entries: list[BundleTaskEntry], kinds: list[str]
) -> list[BundleTaskEntry]:
    """Keep entries whose ontology_tags intersect ``kinds`` (OR semantics)."""
    if not kinds:
        return list(entries)
    want = set(kinds)
    out: list[BundleTaskEntry] = []
    for e in entries:
        if not e.ontology_tags:
            continue
        if want.intersection(set(e.ontology_tags)):
            out.append(e)
    return out


def catalog_task_definition_lines(entries: list[BundleTaskEntry]) -> list[str]:
    """One comparable line per bundle for deduplication."""
    lines: list[str] = []
    for e in entries:
        if e.task_definition and str(e.task_definition).strip():
            lines.append(str(e.task_definition).strip())
        elif e.description.strip():
            lines.append(e.description.replace("\n", " ").strip()[:400])
    return lines


def existing_task_names(entries: list[BundleTaskEntry]) -> set[str]:
    return {e.task_name for e in entries}


def _bundle_file_ref(path: Path, bundle_root: Optional[Path]) -> str:
    if bundle_root is None:
        return path.name
    try:
        return str(path.resolve().relative_to(bundle_root.resolve())).replace("\\", "/")
    except ValueError:
        return path.name


def format_full_catalog_for_dedup(
    entries: list[BundleTaskEntry],
    max_chars: int = 24000,
    *,
    bundle_root: Optional[Path] = None,
) -> str:
    """Every bundle: file, task_name, ontology_tags, task_definition (required for agent)."""
    lines: list[str] = []
    for e in entries:
        td = e.task_definition or e.description.replace("\n", " ")[:300]
        ref = _bundle_file_ref(e.path, bundle_root)
        lines.append(
            f"- file={ref} | task_name={e.task_name!r} | "
            f"ontology_tags={list(e.ontology_tags)} | task_definition={td!r}"
        )
    text = "\n".join(lines)
    if len(text) > max_chars:
        return text[:max_chars] + "\n... (truncated)"
    return text


def format_entries_for_prompt(
    entries: list[BundleTaskEntry],
    max_chars: int = 12000,
    *,
    bundle_root: Optional[Path] = None,
) -> str:
    """Compact lines for LLM: avoid dumping full YAML."""
    lines: list[str] = []
    for e in entries:
        td = e.task_definition or e.description.replace("\n", " ")[:200]
        ref = _bundle_file_ref(e.path, bundle_root)
        lines.append(
            f"- file={ref} task_name={e.task_name!r} "
            f"ontology_tags={list(e.ontology_tags)} task_definition={td!r}"
        )
    text = "\n".join(lines)
    if len(text) > max_chars:
        return text[:max_chars] + "\n... (truncated)"
    return text
