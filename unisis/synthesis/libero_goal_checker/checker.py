from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .bddl import (
    LiberoBddlProblem,
    load_bddl_problem,
    problem_from_goal,
    problem_from_path,
    problem_from_scene_yaml,
)
from .debug_regions import (
    begin_libero_debug_region_update,
    end_libero_debug_region_update,
)
from .goal import SExpr, expression_to_string, parse_goal_expression
from .predicates import eval_predicate


@dataclass(frozen=True, slots=True)
class LiberoPredicateResult:
    expression: str
    success: bool


@dataclass(frozen=True, slots=True)
class LiberoGoalCheckResult:
    success: bool
    predicate_results: tuple[LiberoPredicateResult, ...]


@dataclass(frozen=True, slots=True)
class LiberoGoalChecker:
    problem: LiberoBddlProblem

    @classmethod
    def from_path(cls, path: str | Path) -> "LiberoGoalChecker":
        return cls(problem_from_path(path))

    @classmethod
    def from_scene_yaml(cls, yaml_path: str | Path) -> "LiberoGoalChecker":
        return cls(problem_from_scene_yaml(yaml_path))

    @classmethod
    def from_bddl_file(cls, bddl_file: str | Path) -> "LiberoGoalChecker":
        return cls(load_bddl_problem(bddl_file))

    def check(self, env: Any, *, draw_debug_regions: bool = True) -> bool:
        return self.evaluate(env, draw_debug_regions=draw_debug_regions).success

    def evaluate(
        self,
        env: Any,
        *,
        draw_debug_regions: bool = True,
    ) -> LiberoGoalCheckResult:
        expr = parse_goal_expression(self.problem.goal)
        predicate_results: list[LiberoPredicateResult] = []
        if draw_debug_regions:
            begin_libero_debug_region_update(env)
        try:
            success = self._eval_expr(
                expr,
                env,
                predicate_results,
                draw_debug_regions=draw_debug_regions,
            )
        finally:
            if draw_debug_regions:
                end_libero_debug_region_update(env)
        return LiberoGoalCheckResult(
            success=success,
            predicate_results=tuple(predicate_results),
        )

    def _eval_expr(
        self,
        expr: SExpr,
        env: Any,
        predicate_results: list[LiberoPredicateResult],
        *,
        draw_debug_regions: bool,
    ) -> bool:
        if isinstance(expr, str):
            result = eval_predicate(
                expr,
                (),
                env=env,
                problem=self.problem,
                draw_debug_regions=draw_debug_regions,
            )
            predicate_results.append(LiberoPredicateResult(expr, result))
            return result
        if not expr:
            raise ValueError("Empty LIBERO goal expression.")

        op = _atom(expr[0])
        if op.lower() == "and":
            result = True
            for child in expr[1:]:
                result = (
                    self._eval_expr(
                        child,
                        env,
                        predicate_results,
                        draw_debug_regions=draw_debug_regions,
                    )
                    and result
                )
            return result

        args = tuple(_atom(arg) for arg in expr[1:])
        result = eval_predicate(
            op,
            args,
            env=env,
            problem=self.problem,
            draw_debug_regions=draw_debug_regions,
        )
        predicate_results.append(
            LiberoPredicateResult(expression_to_string(expr), result)
        )
        return result


def check_libero_success(
    env: Any,
    *,
    path: str | Path | None = None,
    scene_yaml: str | Path | None = None,
    bddl_file: str | Path | None = None,
    goal: str | None = None,
    draw_debug_regions: bool = True,
) -> bool:
    if goal is not None:
        if bddl_file is None:
            raise ValueError(
                "check_libero_success requires bddl_file when goal is provided."
            )
        checker = LiberoGoalChecker(problem_from_goal(goal, bddl_file=bddl_file))
    elif path is not None:
        checker = LiberoGoalChecker.from_path(path)
    elif scene_yaml is not None:
        checker = LiberoGoalChecker.from_scene_yaml(scene_yaml)
    elif bddl_file is not None:
        checker = LiberoGoalChecker.from_bddl_file(bddl_file)
    else:
        scene_yaml_path = getattr(env, "scene_yaml_path", None)
        if scene_yaml_path is None:
            raise ValueError(
                "check_libero_success requires path, scene_yaml, bddl_file, "
                "goal with bddl_file, or env.scene_yaml_path."
            )
        checker = LiberoGoalChecker.from_scene_yaml(scene_yaml_path)
    return checker.check(env, draw_debug_regions=draw_debug_regions)


def _atom(expr: SExpr) -> str:
    if not isinstance(expr, str):
        raise ValueError(
            f"Expected atom in LIBERO goal, got {expression_to_string(expr)!r}."
        )
    return expr
