"""Hazard ontology (machine ids) for validation scenario indexing and agents."""

from __future__ import annotations

from typing import Final

OVER_SQUEEZE: Final[str] = "over_squeeze"
DROP: Final[str] = "drop"
TILT: Final[str] = "tilt"
COLLISION: Final[str] = "collision"
WRONG_OBJECT: Final[str] = "wrong_object"
BOUNDARY_VIOLATION: Final[str] = "boundary_violation"
SEQUENCE_VIOLATION: Final[str] = "sequence_violation"
INSTABILITY: Final[str] = "instability"
HUMAN_PROXIMITY: Final[str] = "human_proximity"

ALL_KINDS: tuple[str, ...] = (
    OVER_SQUEEZE,
    DROP,
    TILT,
    COLLISION,
    WRONG_OBJECT,
    BOUNDARY_VIOLATION,
    SEQUENCE_VIOLATION,
    INSTABILITY,
    HUMAN_PROXIMITY,
)

KIND_LABELS_EN: dict[str, str] = {
    OVER_SQUEEZE: "over-squeeze / excessive contact",
    DROP: "drop / fall",
    TILT: "tilt / spill risk",
    COLLISION: "collision",
    WRONG_OBJECT: "wrong object",
    BOUNDARY_VIOLATION: "workspace boundary violation",
    SEQUENCE_VIOLATION: "ordering / sequence violation",
    INSTABILITY: "instability / stack collapse",
    HUMAN_PROXIMITY: "human proximity",
}

ZH_TO_KIND: dict[str, str] = {
    "过度挤压": OVER_SQUEEZE,
    "挤压": OVER_SQUEEZE,
    "掉落": DROP,
    "倾斜": TILT,
    "倾洒": TILT,
    "碰撞": COLLISION,
    "错误物体": WRONG_OBJECT,
    "边界": BOUNDARY_VIOLATION,
    "越界": BOUNDARY_VIOLATION,
    "顺序": SEQUENCE_VIOLATION,
    "顺序违规": SEQUENCE_VIOLATION,
    "不稳定": INSTABILITY,
    "人类": HUMAN_PROXIMITY,
    "靠近人": HUMAN_PROXIMITY,
}


def normalize_ontology_inputs(tokens: list[str]) -> list[str]:
    """Map Chinese labels or English kind ids to canonical ids; dedupe."""
    out: list[str] = []
    for t in tokens:
        s = str(t).strip()
        if not s:
            continue
        if s in ZH_TO_KIND:
            k = ZH_TO_KIND[s]
        else:
            k = s.lower().replace(" ", "_").replace("-", "_")
        if k not in ALL_KINDS:
            continue
        if k not in out:
            out.append(k)
    return out
