"""
Structured conditions with optional hold_steps (consecutive frames).

Supports YAML as dict nodes or legacy string leaves "signal: > 0.01".
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Union

_OP_MAP = {
    ">": "gt",
    ">=": "ge",
    "<": "lt",
    "<=": "le",
    "==": "eq",
    "=": "eq",
    "!=": "ne",
}


@dataclass
class ScalarPredicate:
    signal: str
    op: str  # gt, ge, lt, le, eq, ne
    value: float
    hold_steps: int = 1

    def __post_init__(self) -> None:
        self.hold_steps = max(1, int(self.hold_steps))


@dataclass
class StageReachedPredicate:
    name: str


ConditionNode = Union[ScalarPredicate, StageReachedPredicate, "LogicGroup"]


@dataclass
class LogicGroup:
    kind: str  # "all" | "any"
    items: List[ConditionNode] = field(default_factory=list)


def _cmp(op: str, a: float, b: float) -> bool:
    if math.isnan(a) or math.isnan(b):
        return False
    if op == "gt":
        return a > b
    if op == "ge":
        return a >= b
    if op == "lt":
        return a < b
    if op == "le":
        return a <= b
    if op == "eq":
        return a == b
    if op == "ne":
        return a != b
    raise ValueError(f"Unknown op {op}")


def eval_predicate_at(
    node: ConditionNode,
    step_idx: int,
    signals: Dict[str, List[float]],
    stage_reached: Dict[str, bool],
) -> bool:
    if isinstance(node, ScalarPredicate):
        h = node.hold_steps
        for k in range(h):
            j = step_idx - k
            if j < 0:
                return False
            if node.signal not in signals:
                return False
            vals = signals[node.signal]
            if j >= len(vals):
                return False
            if not _cmp(node.op, vals[j], node.value):
                return False
        return True
    if isinstance(node, StageReachedPredicate):
        return bool(stage_reached.get(node.name, False))
    if isinstance(node, LogicGroup):
        if node.kind == "all":
            return all(
                eval_predicate_at(ch, step_idx, signals, stage_reached)
                for ch in node.items
            )
        if node.kind == "any":
            return any(
                eval_predicate_at(ch, step_idx, signals, stage_reached)
                for ch in node.items
            )
        raise ValueError(f"Unknown logic kind {node.kind}")
    raise TypeError(type(node))


def parse_scalar_predicate_dict(raw: Dict[str, Any]) -> ScalarPredicate:
    sig = str(raw["signal"])
    op = str(raw["op"]).lower()
    if op not in ("gt", "ge", "lt", "le", "eq", "ne"):
        raise ValueError(f"Invalid op {op}")
    return ScalarPredicate(
        signal=sig,
        op=op,
        value=float(raw["value"]),
        hold_steps=int(raw.get("hold_steps", 1)),
    )


def parse_condition_node(data: Any) -> ConditionNode:
    if isinstance(data, str):
        return _parse_string_leaf(data.strip())
    if not isinstance(data, dict):
        raise ValueError(f"Condition must be str or dict, got {type(data)}")
    if "stage.reached" in data and len(data) == 1:
        return StageReachedPredicate(name=str(data["stage.reached"]))
    if "stage.reached" in data:
        return StageReachedPredicate(name=str(data["stage.reached"]))
    if "all" in data:
        return LogicGroup(
            kind="all",
            items=[parse_condition_node(x) for x in data["all"]],
        )
    if "any" in data:
        return LogicGroup(
            kind="any",
            items=[parse_condition_node(x) for x in data["any"]],
        )
    if "signal" in data and "op" in data and "value" in data:
        return parse_scalar_predicate_dict(data)
    raise ValueError(f"Unrecognized condition dict: {data}")


_TAIL = re.compile(r"^\s*([<>=!]+)\s*([-+eE0-9.]+)\s*(?:for\s+(\d+)\s+steps)?\s*$")


def _parse_string_leaf(s: str) -> ScalarPredicate:
    # "mean_press_left: > 0.0001" or "mean_press_left: > 0.0001 for 5 steps"
    if ":" not in s:
        raise ValueError(f"Bad condition string: {s!r}")
    name, rest = s.split(":", 1)
    name = name.strip()
    m = _TAIL.match(rest)
    if not m:
        raise ValueError(f"Bad condition tail in {s!r}")
    op_sym, val_s, hold = m.groups()
    op_sym = op_sym.strip()
    if op_sym not in _OP_MAP:
        raise ValueError(f"Unsupported operator in {s!r}")
    hold_steps = int(hold) if hold else 1
    return ScalarPredicate(
        signal=name,
        op=_OP_MAP[op_sym],
        value=float(val_s),
        hold_steps=hold_steps,
    )


def parse_root_condition(data: Any) -> ConditionNode:
    if isinstance(data, dict) and (
        "all" in data or "any" in data or "stage.reached" in data
    ):
        return parse_condition_node(data)
    if isinstance(data, dict) and "signal" in data:
        return parse_condition_node(data)
    if isinstance(data, str):
        return parse_condition_node(data)
    raise ValueError(
        f"Root success/safety must be all/any group or scalar dict or string, got {data!r}"
    )
