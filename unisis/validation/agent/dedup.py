"""Narrative deduplication: new task_definition vs existing catalog lines."""

from __future__ import annotations

import re
from typing import Optional


def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def narrative_overlap_ratio(a: str, b: str) -> float:
    """Jaccard similarity on word tokens."""
    sa, sb = _tokens(a), _tokens(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def find_too_close_catalog_line(
    new_td: str, existing_lines: list[str], *, threshold: float = 0.34
) -> Optional[str]:
    """Return first catalog line that is too similar to ``new_td``, or None."""
    for old in existing_lines:
        o = old.strip()
        if not o:
            continue
        if narrative_overlap_ratio(new_td, o) >= threshold:
            return o
    return None


def task_name_taken(name: str, existing: set[str]) -> bool:
    return name.strip() in existing
