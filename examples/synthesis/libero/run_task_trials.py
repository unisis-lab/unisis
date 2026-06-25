from __future__ import annotations

"""
Usage guide:

Run the default LIBERO task 10 times:
    uv run python examples/synthesis/libero/run_task_trials.py -n 10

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

Keep one success video and one failure/error video:
    uv run python examples/synthesis/libero/run_task_trials.py \
        examples/synthesis/libero/libero_goal/open_the_top_drawer_and_put_the_bowl_inside.yaml.py \
        -n 10 \
        --record-samples

Video samples are saved to output/libero_task_trials by default. Use
--record-output-dir to change the directory and --record-fps to change the
output FPS.
"""

import argparse
import contextlib
import importlib.util
import io
import multiprocessing as mp
import queue
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

from unisis.engine.config import Device
from unisis.synthesis.utils import BaseEnvConfig, UnisisBaseEnv
from unisis.synthesis.utils.libero_goal_checker import LiberoGoalChecker

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TASK_SCRIPT = (
    Path(__file__).resolve().parent
    / "libero_goal"
    / "open_the_top_drawer_and_put_the_bowl_inside.yaml.py"
)


@dataclass(frozen=True, slots=True)
class TrialResult:
    index: int
    success: bool
    error: str | None = None
    video_path: Path | None = None


@dataclass(frozen=True, slots=True)
class TaskRunSummary:
    task_script: Path
    scene_yaml_path: Path
    results: tuple[TrialResult, ...]
    success_video_path: Path | None
    failure_video_path: Path | None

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
    output: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run LIBERO task scripts multiple times and count successes."
    )
    parser.add_argument(
        "task_scripts",
        nargs="*",
        type=Path,
        help="Paths to LIBERO task scripts, for example "
        "examples/synthesis/libero/libero_goal/open_the_top_drawer_and_put_the_bowl_inside.yaml.py.",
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
        "--record-samples",
        action="store_true",
        help="Save at most one success video and one failure/error video.",
    )
    parser.add_argument(
        "--record-output-dir",
        type=Path,
        default=Path("output") / "libero_task_trials",
        help="Directory for videos saved by --record-samples.",
    )
    parser.add_argument(
        "--record-fps",
        type=float,
        default=None,
        help="Override output video FPS.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of independent worker processes for task-level parallelism.",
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

    if not hasattr(module, "SCENE_YAML"):
        raise AttributeError(f"{task_script} does not define SCENE_YAML.")
    if not callable(getattr(module, "run_task", None)):
        raise AttributeError(f"{task_script} does not define callable run_task(env).")
    return module


def build_env(
    task_module: ModuleType,
    *,
    show_viewer: bool,
    seed: int | None,
) -> UnisisBaseEnv:
    return UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU,
            genesis_precision="32",
            genesis_init_kwargs={"seed": seed} if seed is not None else {},
            show_viewer=show_viewer,
            enable_unity_sync=False,
            auto_add_ground=False,
            recording_camera_pos=getattr(task_module, "CAMERA_POS", None),
            recording_camera_lookat=getattr(task_module, "CAMERA_LOOKAT", None),
            recording_camera_fov=getattr(task_module, "CAMERA_FOV", None),
        )
    )


def task_output_stem(task_script: Path) -> str:
    stem = task_script.name
    if stem.endswith(".py"):
        stem = stem[:-3]
    return stem.replace(".", "_")


def display_task_name(task_script: Path) -> str:
    try:
        return str(task_script.relative_to(REPO_ROOT))
    except ValueError:
        return str(task_script)


def sample_video_path(
    *,
    output_dir: Path,
    task_stem: str,
    kind: str,
    trial_index: int,
) -> Path:
    return output_dir / f"{task_stem}_{kind}_run_{trial_index:04d}.mp4"


def discard_video_path(output_dir: Path, trial_index: int) -> Path:
    return output_dir / f".discard_run_{trial_index:04d}.mp4"


def stop_trial_recording(
    env: UnisisBaseEnv,
    *,
    output_path: Path,
    discard: bool,
    fps: float | None,
) -> Path | None:
    if output_path.exists():
        output_path.unlink()
    env.stop_recording(output_path, fps=fps)
    if discard and output_path.exists():
        output_path.unlink()
        return None
    return output_path


def run_trial(
    *,
    index: int,
    task_module: ModuleType,
    scene_yaml_path: Path,
    checker: LiberoGoalChecker,
    settle_steps: int,
    show_viewer: bool,
    record_success_sample: bool,
    record_failure_sample: bool,
    record_output_dir: Path,
    task_stem: str,
    record_fps: float | None,
    seed: int | None,
) -> TrialResult:
    env = build_env(task_module, show_viewer=show_viewer, seed=seed)
    should_record = record_success_sample or record_failure_sample
    recording_started = False
    try:
        env.load_scene_from_yaml(scene_yaml_path, auto_build=True)
        if should_record:
            env.start_recording()
            recording_started = True

        if settle_steps > 0:
            env.step(settle_steps)

        task_module.run_task(env)

        env.step(10)

        success = checker.check(env, draw_debug_regions=True)
        video_path = None
        if recording_started:
            keep_video = record_success_sample if success else record_failure_sample
            output_path = (
                sample_video_path(
                    output_dir=record_output_dir,
                    task_stem=task_stem,
                    kind="success" if success else "failure",
                    trial_index=index,
                )
                if keep_video
                else discard_video_path(record_output_dir, index)
            )
            video_path = stop_trial_recording(
                env,
                output_path=output_path,
                discard=not keep_video,
                fps=record_fps,
            )
            recording_started = False
        return TrialResult(index=index, success=success, video_path=video_path)
    except Exception as exc:  # noqa: BLE001
        video_path = None
        if recording_started:
            output_path = (
                sample_video_path(
                    output_dir=record_output_dir,
                    task_stem=task_stem,
                    kind="failure",
                    trial_index=index,
                )
                if record_failure_sample
                else discard_video_path(record_output_dir, index)
            )
            video_path = stop_trial_recording(
                env,
                output_path=output_path,
                discard=not record_failure_sample,
                fps=record_fps,
            )
        return TrialResult(
            index=index,
            success=False,
            error="".join(traceback.format_exception_only(type(exc), exc)).strip(),
            video_path=video_path,
        )
    finally:
        env.close()


def run_task_script(
    *,
    task_script: Path,
    args: argparse.Namespace,
    record_output_dir: Path,
) -> TaskRunSummary:
    task_module = load_task_module(task_script)
    scene_yaml_path = resolve_repo_path(getattr(task_module, "SCENE_YAML"))
    task_stem = task_output_stem(task_script)
    settle_steps = int(getattr(task_module, "PRE_TASK_SETTLE_STEPS", 200))
    if settle_steps < 0:
        raise ValueError("PRE_TASK_SETTLE_STEPS must be non-negative.")

    checker = LiberoGoalChecker.from_scene_yaml(scene_yaml_path)

    print("[libero trials] ===== task =====")
    print(f"[libero trials] task: {display_task_name(task_script)}")
    print(f"[libero trials] scene: {scene_yaml_path}")
    print(f"[libero trials] goal: {checker.problem.goal}")
    print(f"[libero trials] runs: {args.num_runs}")
    if args.record_samples:
        print(f"[libero trials] recording samples to: {record_output_dir}")

    results: list[TrialResult] = []
    success_video_path: Path | None = None
    failure_video_path: Path | None = None
    for index in range(1, args.num_runs + 1):
        result = run_trial(
            index=index,
            task_module=task_module,
            scene_yaml_path=scene_yaml_path,
            checker=checker,
            settle_steps=settle_steps,
            show_viewer=args.vis,
            record_success_sample=args.record_samples and success_video_path is None,
            record_failure_sample=args.record_samples and failure_video_path is None,
            record_output_dir=record_output_dir,
            task_stem=task_stem,
            record_fps=args.record_fps,
            seed=args.seed,
        )
        results.append(result)
        if result.video_path is not None:
            if result.success:
                success_video_path = result.video_path
            else:
                failure_video_path = result.video_path

        status = "SUCCESS" if result.success else "FAIL"
        if result.error is not None:
            status = f"ERROR ({result.error})"
        if result.video_path is not None:
            status = f"{status}; video={result.video_path}"
        print(f"[libero trials] {index}/{args.num_runs}: {status}")

    summary = TaskRunSummary(
        task_script=task_script,
        scene_yaml_path=scene_yaml_path,
        results=tuple(results),
        success_video_path=success_video_path,
        failure_video_path=failure_video_path,
    )
    print("[libero trials] ===== task summary =====")
    print(f"[libero trials] success: {summary.successes}")
    print(f"[libero trials] failure: {summary.failures}")
    print(f"[libero trials] error: {summary.errors}")
    print(f"[libero trials] total: {len(results)}")
    if args.record_samples:
        print(f"[libero trials] success_video: {success_video_path}")
        print(f"[libero trials] failure_video: {failure_video_path}")
    print("[libero trials] ===================")
    return summary


def run_task_script_worker(
    task_script: Path,
    args: argparse.Namespace,
    record_output_dir: Path,
    result_queue: mp.Queue,
) -> None:
    stdout_buffer = io.StringIO()
    stderr_buffer = io.StringIO()
    try:
        with (
            contextlib.redirect_stdout(stdout_buffer),
            contextlib.redirect_stderr(stderr_buffer),
        ):
            summary = run_task_script(
                task_script=task_script,
                args=args,
                record_output_dir=record_output_dir,
            )
        output = stdout_buffer.getvalue()
        stderr_output = stderr_buffer.getvalue()
        if stderr_output:
            output = f"{output}{stderr_output}"
        result_queue.put(WorkerTaskResult(summary=summary, output=output))
    except BaseException as exc:  # noqa: BLE001
        output = stdout_buffer.getvalue()
        stderr_output = stderr_buffer.getvalue()
        traceback_output = traceback.format_exc()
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
            success_video_path=None,
            failure_video_path=None,
        )
        result_queue.put(
            WorkerTaskResult(
                summary=summary,
                output=f"{output}{stderr_output}{traceback_output}",
            )
        )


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


def run_task_scripts_sequential(
    *,
    task_scripts: list[Path],
    args: argparse.Namespace,
    record_output_dir: Path,
) -> list[TaskRunSummary]:
    summaries: list[TaskRunSummary] = []
    for task_script in task_scripts:
        summary = run_task_script(
            task_script=task_script,
            args=args,
            record_output_dir=record_output_dir,
        )
        summaries.append(summary)
    return summaries


def run_task_scripts_parallel(
    *,
    task_scripts: list[Path],
    args: argparse.Namespace,
    record_output_dir: Path,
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
            args=(task_script, args, record_output_dir, result_queue),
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
                    output = (
                        "[libero trials] ===== task =====\n"
                        f"[libero trials] task: {display_task_name(task_script)}\n"
                        "[libero trials] worker terminated abruptly"
                        f" with exit code {exitcode}.\n"
                        "[libero trials] This usually means the child process was "
                        "killed by the OS or a native backend crash. Try reducing "
                        "--workers if this is caused by memory or GPU pressure.\n"
                        "[libero trials] ===================\n"
                    )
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
                            success_video_path=None,
                            failure_video_path=None,
                        ),
                        output=output,
                    )

                if worker_result.output:
                    print(worker_result.output, end="")
                summaries.append(worker_result.summary)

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
    if args.record_fps is not None and args.record_fps <= 0.0:
        raise ValueError("--record-fps must be positive.")
    if args.workers <= 0:
        raise ValueError("--workers must be positive.")

    task_scripts = args.task_scripts or [DEFAULT_TASK_SCRIPT]
    resolved_task_scripts = [
        resolve_repo_path(task_script) for task_script in task_scripts
    ]
    record_output_dir = resolve_repo_path(args.record_output_dir)

    if args.workers == 1 or len(resolved_task_scripts) == 1:
        summaries = run_task_scripts_sequential(
            task_scripts=resolved_task_scripts,
            args=args,
            record_output_dir=record_output_dir,
        )
    else:
        summaries = run_task_scripts_parallel(
            task_scripts=resolved_task_scripts,
            args=args,
            record_output_dir=record_output_dir,
        )
    print_overall_summary(summaries, total_task_count=len(resolved_task_scripts))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("[libero trials] interrupted")
        raise SystemExit(130) from None
