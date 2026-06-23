from __future__ import annotations

from typing import Any

from .bddl import LiberoBddlProblem
from .debug_regions import draw_libero_debug_region
from .object_states import LiberoObjectState, LiberoRegionState, make_object_state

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
                draw_libero_debug_region(
                    env,
                    key=f"in:{args[0]}:{args[1]}",
                    region=arg2.contain_debug_region(),
                )
            except Exception:
                pass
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
                draw_libero_debug_region(
                    env,
                    key=f"on:{args[0]}:{args[1]}",
                    region=arg2.ontop_debug_region(),
                )
            except Exception:
                pass
        return result
    if name == "up":
        state = _unary_state(name, args, env, problem)
        return bool(state.get_geom_state()["pos"][2] >= 1.0)
    if name == "open":
        return bool(_unary_state(name, args, env, problem).is_open())
    if name == "close":
        return bool(_unary_state(name, args, env, problem).is_close())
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
