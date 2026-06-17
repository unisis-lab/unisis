from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

Atom = str
SExpr = Atom | list["SExpr"]


@dataclass(frozen=True, slots=True)
class GoalPredicate:
    name: str
    args: tuple[str, ...]
    expression: str


def parse_goal_expression(text: str) -> SExpr:
    """Parse a LIBERO BDDL goal expression into a tiny S-expression tree."""
    tokens = _tokenize(text)
    if not tokens:
        raise ValueError("Goal expression is empty.")

    index = 0
    expr, index = _parse_expr(tokens, index)
    if index != len(tokens):
        raise ValueError(f"Unexpected trailing goal tokens: {tokens[index:]!r}")
    return expr


def flatten_goal_predicates(expr: SExpr) -> tuple[GoalPredicate, ...]:
    """Return atomic predicates in left-to-right order."""
    predicates: list[GoalPredicate] = []

    def visit(node: SExpr) -> None:
        if isinstance(node, str):
            predicates.append(GoalPredicate(node, (), node))
            return
        if not node:
            raise ValueError("Empty goal expression.")
        op = _as_atom(node[0])
        if op.lower() == "and":
            for child in node[1:]:
                visit(child)
            return
        args = tuple(_as_atom(arg) for arg in node[1:])
        predicates.append(GoalPredicate(op, args, expression_to_string(node)))

    visit(expr)
    return tuple(predicates)


def iter_children(expr: SExpr) -> Iterator[SExpr]:
    if isinstance(expr, str):
        return
    for child in expr[1:]:
        yield child


def expression_to_string(expr: SExpr) -> str:
    if isinstance(expr, str):
        return expr
    return "(" + " ".join(expression_to_string(child) for child in expr) + ")"


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    current: list[str] = []
    for char in text:
        if char in "()":
            if current:
                tokens.append("".join(current))
                current.clear()
            tokens.append(char)
        elif char.isspace():
            if current:
                tokens.append("".join(current))
                current.clear()
        else:
            current.append(char)
    if current:
        tokens.append("".join(current))
    return tokens


def _parse_expr(tokens: list[str], index: int) -> tuple[SExpr, int]:
    if index >= len(tokens):
        raise ValueError("Unexpected end of goal expression.")

    token = tokens[index]
    if token != "(":
        if token == ")":
            raise ValueError("Unexpected ')' in goal expression.")
        return token, index + 1

    index += 1
    items: list[SExpr] = []
    while index < len(tokens) and tokens[index] != ")":
        item, index = _parse_expr(tokens, index)
        items.append(item)
    if index >= len(tokens):
        raise ValueError("Unclosed '(' in goal expression.")
    return items, index + 1


def _as_atom(expr: SExpr) -> str:
    if not isinstance(expr, str):
        raise ValueError(f"Expected atom, got {expression_to_string(expr)!r}.")
    return expr
