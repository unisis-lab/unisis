from __future__ import annotations

"""
Usage guide:

Run every task in the default LIBERO suites 10 times:
    uv run python examples/synthesis/libero/run_task_trials.py -n 10

Write the JSON summary to a specific directory:
    uv run python examples/synthesis/libero/run_task_trials.py \
        -n 10 \
        --output-dir outputs/libero_task_trials/my_run

Run a specific task script 10 times:
    uv run python examples/synthesis/libero/run_task_trials.py \
        examples/synthesis/libero/libero_goal/open_the_top_drawer_and_put_the_bowl_inside.yaml.py \
        -n 10

Run multiple task scripts, each 10 times:
    uv run python examples/synthesis/libero/run_task_trials.py \
        examples/synthesis/libero/libero_goal/open_the_top_drawer_and_put_the_bowl_inside.yaml.py \
        examples/synthesis/libero/libero_goal/put_the_bowl_on_the_plate.yaml.py \
        -n 10

Run multiple task scripts with 4 independent worker processes:
    uv run python examples/synthesis/libero/run_task_trials.py \
        examples/synthesis/libero/libero_goal/open_the_top_drawer_and_put_the_bowl_inside.yaml.py \
        examples/synthesis/libero/libero_goal/put_the_bowl_on_the_plate.yaml.py \
        -n 10 \
        --workers 4

Runtime behavior:
- The runner imports each task script and executes task_module.main().
- Each task runs in its own subprocess, including when --workers is 1.
- --workers controls task-level parallelism: at most N task subprocesses run at
  the same time.
- Within one task subprocess, --num-runs trials run sequentially in that same
  process.
- Task subprocess stdout and stderr are discarded; the parent prints one compact
  completion line per task.
- The runner captures print_libero_goal_evaluation() to collect the LIBERO goal
  result; it does not build the environment or call run_task(env) itself.
- At completion it writes trial_summary.json with overall, per-task, and
  per-trial results. The default output directory includes a UTC timestamp.

Random seed behavior:
- --seed is forwarded to task_module.main(show_viewer=..., seed=...).
- Because Genesis seed/state is process-scoped, each task subprocess gets its
  own Genesis process state.
- Repeated trials of the same task share that task subprocess. If process-level
  Genesis state must reset between every trial, run with -n 1 and repeat the
  script externally.
"""

import argparse
import importlib.util
import json
import multiprocessing as mp
import os
import queue
import sys
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

from unisis.synthesis.utils.libero_goal_checker import LiberoGoalChecker
from unisis.synthesis.utils.libero_goal_checker.checker import LiberoGoalCheckResult

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TASK_SUITES = (
    "libero_10",
    "libero_spatial",
    "libero_object",
    "libero_goal",
)


@dataclass(frozen=True, slots=True)
class TrialResult:
    index: int
    success: bool
    error: str | None = None


@dataclass(frozen=True, slots=True)
class TaskRunSummary:
    task_script: Path
    scene_yaml_path: Path
    results: tuple[TrialResult, ...]

    @property
    def successes(self) -> int:
        return sum(result.success for result in self.results)

    @property
    def errors(self) -> int:
        return sum(result.error is not None for result in self.results)

    @property
    def failures(self) -> int:
        return len(self.results) - self.successes - self.errors


@dataclass(frozen=True, slots=True)
class WorkerTaskResult:
    summary: TaskRunSummary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run LIBERO task scripts multiple times and count successes."
    )
    parser.add_argument(
        "task_scripts",
        nargs="*",
        type=Path,
        help=(
            "Paths to LIBERO task scripts. When omitted, runs every task in "
            "libero_10, libero_spatial, libero_object, and libero_goal."
        ),
    )
    parser.add_argument(
        "-n",
        "--num-runs",
        type=int,
        default=10,
        help="Number of trials to run.",
    )
    parser.add_argument(
        "--vis",
        action="store_true",
        help="Enable viewer while running trials.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Genesis random seed. If omitted, Genesis uses its default RNG behavior.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of independent worker processes for task-level parallelism.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Directory for trial_summary.json. Defaults to a timestamped "
            "directory under outputs/libero_task_trials."
        ),
    )
    return parser.parse_args()


def resolve_repo_path(path: str | Path) -> Path:
    resolved_path = Path(path).expanduser()
    if not resolved_path.is_absolute():
        resolved_path = REPO_ROOT / resolved_path
    return resolved_path.resolve()


def load_task_module(task_script: Path) -> ModuleType:
    module_name = (
        "_libero_trial_task_"
        f"{abs(hash(task_script))}_{task_script.stem.replace('.', '_')}"
    )
    spec = importlib.util.spec_from_file_location(module_name, task_script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load task script: {task_script}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    if not callable(getattr(module, "main", None)):
        raise AttributeError(f"{task_script} does not define callable main().")
    return module


def display_task_name(task_script: Path) -> str:
    try:
        return str(task_script.relative_to(REPO_ROOT))
    except ValueError:
        return str(task_script)


def default_task_scripts() -> list[Path]:
    task_root = Path(__file__).resolve().parent
    return [
        task_script
        for suite in DEFAULT_TASK_SUITES
        for task_script in sorted((task_root / suite).glob("*.yaml.py"))
    ]


def run_trial(
    *,
    index: int,
    task_module: ModuleType,
    show_viewer: bool,
    seed: int | None,
) -> TrialResult:
    results: list[LiberoGoalCheckResult] = []

    class GoalEvaluationCaptured(Exception):
        pass

    def capture_goal_evaluation(env: Any, scene_yaml_path: str | Path) -> None:
        checker = LiberoGoalChecker.from_scene_yaml(scene_yaml_path)
        results.append(checker.evaluate(env, draw_debug_regions=True))
        raise GoalEvaluationCaptured

    previous_goal_evaluation = getattr(
        task_module,
        "print_libero_goal_evaluation",
        None,
    )
    task_module.print_libero_goal_evaluation = capture_goal_evaluation
    try:
        task_module.main(show_viewer=show_viewer, seed=seed)
    except GoalEvaluationCaptured:
        pass
    except Exception as exc:  # noqa: BLE001
        return TrialResult(
            index=index,
            success=False,
            error="".join(traceback.format_exception_only(type(exc), exc)).strip(),
        )
    finally:
        if previous_goal_evaluation is None:
            delattr(task_module, "print_libero_goal_evaluation")
        else:
            task_module.print_libero_goal_evaluation = previous_goal_evaluation

    if not results:
        return TrialResult(
            index=index,
            success=False,
            error="task main() did not evaluate the LIBERO goal",
        )
    return TrialResult(index=index, success=results[-1].success)


def run_task_script(
    *,
    task_script: Path,
    args: argparse.Namespace,
) -> TaskRunSummary:
    task_module = load_task_module(task_script)
    scene_yaml_path = resolve_repo_path(
        getattr(
            task_module,
            "SCENE_YAML",
            (
                Path("examples")
                / "synthesis"
                / "scene_yaml"
                / "libero"
                / task_script.parent.name
                / task_script.name.removesuffix(".py")
            ),
        )
    )
    checker = LiberoGoalChecker.from_scene_yaml(scene_yaml_path)

    print("[libero trials] ===== task =====")
    print(f"[libero trials] task: {display_task_name(task_script)}")
    print(f"[libero trials] scene: {scene_yaml_path}")
    print(f"[libero trials] goal: {checker.problem.goal}")
    print(f"[libero trials] runs: {args.num_runs}")

    results: list[TrialResult] = []
    for index in range(1, args.num_runs + 1):
        result = run_trial(
            index=index,
            task_module=task_module,
            show_viewer=args.vis,
            seed=args.seed,
        )
        results.append(result)

        status = "SUCCESS" if result.success else "FAIL"
        if result.error is not None:
            status = f"ERROR ({result.error})"
        print(f"[libero trials] {index}/{args.num_runs}: {status}")

    summary = TaskRunSummary(
        task_script=task_script,
        scene_yaml_path=scene_yaml_path,
        results=tuple(results),
    )
    print("[libero trials] ===== task summary =====")
    print(f"[libero trials] success: {summary.successes}")
    print(f"[libero trials] failure: {summary.failures}")
    print(f"[libero trials] error: {summary.errors}")
    print(f"[libero trials] total: {len(results)}")
    print("[libero trials] ===================")
    return summary


def run_task_script_worker(
    task_script: Path,
    args: argparse.Namespace,
    result_queue: mp.Queue,
) -> None:
    try:
        with open(os.devnull, "w", encoding="utf-8") as devnull:
            os.dup2(devnull.fileno(), sys.stdout.fileno())
            os.dup2(devnull.fileno(), sys.stderr.fileno())
            summary = run_task_script(task_script=task_script, args=args)
        result_queue.put(WorkerTaskResult(summary=summary))
    except BaseException as exc:  # noqa: BLE001
        summary = TaskRunSummary(
            task_script=task_script,
            scene_yaml_path=Path(),
            results=(
                TrialResult(
                    index=0,
                    success=False,
                    error="".join(
                        traceback.format_exception_only(type(exc), exc)
                    ).strip(),
                ),
            ),
        )
        result_queue.put(WorkerTaskResult(summary=summary))


def print_overall_summary(
    summaries: list[TaskRunSummary],
    *,
    total_task_count: int,
) -> None:
    total_successes = sum(summary.successes for summary in summaries)
    total_failures = sum(summary.failures for summary in summaries)
    total_errors = sum(summary.errors for summary in summaries)
    total_runs = sum(len(summary.results) for summary in summaries)
    print("[libero trials] ===== overall summary =====")
    print(f"[libero trials] tasks: {len(summaries)}/{total_task_count}")
    print(f"[libero trials] success: {total_successes}")
    print(f"[libero trials] failure: {total_failures}")
    print(f"[libero trials] error: {total_errors}")
    print(f"[libero trials] total: {total_runs}")
    print("[libero trials] ===========================")


def write_trial_summary(
    summaries: list[TaskRunSummary],
    *,
    total_task_count: int,
    args: argparse.Namespace,
) -> Path:
    generated_at = datetime.now(timezone.utc)
    output_dir = (
        resolve_repo_path(args.output_dir)
        if args.output_dir is not None
        else REPO_ROOT
        / "outputs"
        / "libero_task_trials"
        / generated_at.strftime("%Y%m%d_%H%M%S")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "trial_summary.json"

    total_successes = sum(summary.successes for summary in summaries)
    total_failures = sum(summary.failures for summary in summaries)
    total_errors = sum(summary.errors for summary in summaries)
    total_runs = sum(len(summary.results) for summary in summaries)
    suite_names = list(DEFAULT_TASK_SUITES)
    suite_names.extend(
        suite
        for suite in dict.fromkeys(
            summary.task_script.parent.name for summary in summaries
        )
        if suite not in DEFAULT_TASK_SUITES
    )
    per_suite = {}
    for suite in suite_names:
        suite_summaries = [
            summary for summary in summaries if summary.task_script.parent.name == suite
        ]
        if not suite_summaries:
            continue
        suite_successes = sum(summary.successes for summary in suite_summaries)
        suite_failures = sum(summary.failures for summary in suite_summaries)
        suite_errors = sum(summary.errors for summary in suite_summaries)
        suite_total_runs = sum(len(summary.results) for summary in suite_summaries)
        per_suite[suite] = {
            "tasks": len(suite_summaries),
            "successes": suite_successes,
            "failures": suite_failures,
            "errors": suite_errors,
            "total_runs": suite_total_runs,
            "success_rate": (
                float(suite_successes) / float(suite_total_runs)
                if suite_total_runs
                else 0.0
            ),
        }
    payload = {
        "generated_at": generated_at.isoformat(),
        "config": {
            "num_runs": args.num_runs,
            "workers": args.workers,
            "seed": args.seed,
            "show_viewer": args.vis,
        },
        "overall": {
            "tasks_completed": len(summaries),
            "tasks_requested": total_task_count,
            "successes": total_successes,
            "failures": total_failures,
            "errors": total_errors,
            "total_runs": total_runs,
            "success_rate": (
                float(total_successes) / float(total_runs) if total_runs else 0.0
            ),
        },
        "per_suite": per_suite,
        "tasks": [
            {
                "task_script": display_task_name(summary.task_script),
                "scene_yaml": str(summary.scene_yaml_path),
                "successes": summary.successes,
                "failures": summary.failures,
                "errors": summary.errors,
                "total_runs": len(summary.results),
                "success_rate": (
                    float(summary.successes) / float(len(summary.results))
                    if summary.results
                    else 0.0
                ),
                "trials": [
                    {
                        "index": result.index,
                        "success": result.success,
                        "error": result.error,
                    }
                    for result in summary.results
                ],
            }
            for summary in summaries
        ],
    }
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return output_path


def run_task_scripts_parallel(
    *,
    task_scripts: list[Path],
    args: argparse.Namespace,
) -> list[TaskRunSummary]:
    worker_count = min(args.workers, len(task_scripts))
    print(f"[libero trials] running with {worker_count} worker processes")
    if args.vis:
        print(
            "[libero trials] warning: --vis with multiple workers opens "
            "multiple viewers"
        )

    summaries: list[TaskRunSummary] = []
    mp_context = mp.get_context("spawn")
    pending_task_scripts = iter(task_scripts)
    active_workers: dict[mp.Process, tuple[Path, mp.Queue]] = {}

    def terminate_workers() -> None:
        for process in active_workers:
            if process.is_alive():
                process.terminate()
        for process in active_workers:
            process.join(timeout=5.0)
        for process in active_workers:
            if process.is_alive():
                process.kill()
                process.join(timeout=5.0)

    def start_next_worker() -> bool:
        try:
            task_script = next(pending_task_scripts)
        except StopIteration:
            return False
        result_queue = mp_context.Queue()
        process = mp_context.Process(
            target=run_task_script_worker,
            args=(task_script, args, result_queue),
        )
        process.start()
        active_workers[process] = (task_script, result_queue)
        return True

    for _ in range(worker_count):
        if not start_next_worker():
            break

    try:
        while active_workers:
            finished_processes: list[mp.Process] = []
            for process, (task_script, result_queue) in active_workers.items():
                process.join(timeout=0.1)
                if process.is_alive():
                    continue

                finished_processes.append(process)
                worker_result: WorkerTaskResult | None = None
                try:
                    worker_result = result_queue.get(timeout=1.0)
                except queue.Empty:
                    pass

                if worker_result is None:
                    exitcode = process.exitcode
                    worker_result = WorkerTaskResult(
                        summary=TaskRunSummary(
                            task_script=task_script,
                            scene_yaml_path=Path(),
                            results=(
                                TrialResult(
                                    index=0,
                                    success=False,
                                    error=(
                                        "worker terminated abruptly"
                                        f" with exit code {exitcode}"
                                    ),
                                ),
                            ),
                        ),
                    )

                summary = worker_result.summary
                summaries.append(summary)
                print(
                    f"[libero trials] completed "
                    f"{display_task_name(summary.task_script)}: "
                    f"success={summary.successes} failure={summary.failures} "
                    f"error={summary.errors}"
                )

            for process in finished_processes:
                active_workers.pop(process, None)

            while len(active_workers) < worker_count:
                if not start_next_worker():
                    break
    except KeyboardInterrupt:
        print("[libero trials] interrupted; terminating worker processes")
        terminate_workers()
        active_workers.clear()
        raise

    return summaries


def main() -> None:
    args = parse_args()
    if args.num_runs <= 0:
        raise ValueError("--num-runs must be positive.")
    if args.workers <= 0:
        raise ValueError("--workers must be positive.")

    task_scripts = args.task_scripts or default_task_scripts()
    resolved_task_scripts = [
        resolve_repo_path(task_script) for task_script in task_scripts
    ]

    summaries = run_task_scripts_parallel(
        task_scripts=resolved_task_scripts,
        args=args,
    )
    print_overall_summary(summaries, total_task_count=len(resolved_task_scripts))
    summary_path = write_trial_summary(
        summaries,
        total_task_count=len(resolved_task_scripts),
        args=args,
    )
    print(f"[libero trials] summary json: {summary_path}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("[libero trials] interrupted")
        raise SystemExit(130) from None
