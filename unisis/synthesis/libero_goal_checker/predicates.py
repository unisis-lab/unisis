from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from .bddl import LiberoBddlProblem
from .debug_regions import draw_libero_debug_point, draw_libero_debug_region

logger = logging.getLogger(__name__)
from .object_states import (
    LiberoObjectState,
    LiberoRegionState,
    iter_close_predicate_debug,
    iter_open_predicate_debug,
    make_object_state,
)

LiberoState = LiberoObjectState | LiberoRegionState


def eval_predicate(
    predicate_name: str,
    args: tuple[str, ...],
    *,
    env: Any,
    problem: LiberoBddlProblem,
    draw_debug_regions: bool = True,
) -> bool:
    name = predicate_name.lower()

    if name == "true":
        return True
    if name == "false":
        return False
    if name == "printjointstate":
        state = _unary_state(name, args, env, problem)
        if isinstance(state, LiberoObjectState):
            print(state.get_joint_state())
        return True
    if name == "in":
        if len(args) != 2:
            raise ValueError(f"In expects 2 args, got {args!r}.")
        arg1 = make_object_state(env, args[0], problem)
        arg2 = make_object_state(env, args[1], problem)
        if not isinstance(arg1, LiberoObjectState):
            raise TypeError(f"In first arg must be an object, got {args[0]!r}.")
        result = bool(arg2.check_contact(arg1) and arg2.check_contain(arg1))
        if draw_debug_regions:
            try:
                draw_libero_debug_point(
                    env,
                    key=f"point:in:{args[0]}:{args[1]}",
                    position=arg1.semantic_position(),
                )
                draw_libero_debug_region(
                    env,
                    key=f"in:{args[0]}:{args[1]}",
                    region=arg2.contain_debug_region(),
                )
            except Exception as exc:
                logger.debug("Libero in-region debug draw skipped: %s", exc)
        return result
    if name == "on":
        if len(args) != 2:
            raise ValueError(f"On expects 2 args, got {args!r}.")
        arg1 = make_object_state(env, args[0], problem)
        arg2 = make_object_state(env, args[1], problem)
        if not isinstance(arg1, LiberoObjectState):
            raise TypeError(f"On first arg must be an object, got {args[0]!r}.")
        result = bool(arg2.check_ontop(arg1))
        if draw_debug_regions:
            try:
                draw_libero_debug_point(
                    env,
                    key=f"point:on:{args[0]}:{args[1]}",
                    position=arg1.semantic_position(),
                )
                draw_libero_debug_region(
                    env,
                    key=f"on:{args[0]}:{args[1]}",
                    region=arg2.ontop_debug_region(),
                )
            except Exception as exc:
                logger.debug("Libero on-region debug draw skipped: %s", exc)
        return result
    if name == "up":
        state = _unary_state(name, args, env, problem)
        return bool(state.get_geom_state()["pos"][2] >= 1.0)
    if name == "open":
        state = _unary_state(name, args, env, problem)
        result = bool(state.is_open())
        _print_articulation_predicate_debug(
            "Open", args[0], state, result, iter_open_predicate_debug
        )
        return result
    if name == "close":
        state = _unary_state(name, args, env, problem)
        result = bool(state.is_close())
        _print_articulation_predicate_debug(
            "Close", args[0], state, result, iter_close_predicate_debug
        )
        return result
    if name == "turnon":
        return bool(_unary_state(name, args, env, problem).turn_on())
    if name == "turnoff":
        return bool(_unary_state(name, args, env, problem).turn_off())

    raise NotImplementedError(f"Unsupported LIBERO predicate {predicate_name!r}.")


def _unary_state(
    predicate_name: str,
    args: tuple[str, ...],
    env: Any,
    problem: LiberoBddlProblem,
) -> LiberoState:
    if len(args) != 1:
        raise ValueError(f"{predicate_name} expects 1 arg, got {args!r}.")
    return make_object_state(env, args[0], problem)


def _print_articulation_predicate_debug(
    predicate_label: str,
    target: str,
    state: LiberoState,
    result: bool,
    debug_iter: Callable[
        [LiberoState], list[tuple[str, str | None, str, float, str, bool]]
    ],
) -> None:
    try:
        entries = debug_iter(state)
    except Exception as exc:
        print(
            f"[libero goal] {predicate_label} {target!r}: debug unavailable "
            f"({type(exc).__name__}: {exc}) overall={result}"
        )
        return
    if not entries:
        print(
            f"[libero goal] {predicate_label} {target!r}: no articulation joints found "
            f"overall={result}"
        )
        return
    for object_name, joint_name, object_type, qpos, threshold, joint_ok in entries:
        print(
            f"[libero goal] {predicate_label} {target!r}: object={object_name!r} "
            f"joint={joint_name!r} type={object_type!r} qpos={qpos:.6f} "
            f"threshold={threshold} joint_ok={joint_ok} overall={result}"
        )
