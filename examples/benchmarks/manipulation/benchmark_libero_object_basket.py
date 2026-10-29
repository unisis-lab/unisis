from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DEMO_SCRIPT = REPO_ROOT / "examples/synthesis/demo/franka_libero_object_basket_demo.py"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "output/perf/franka_libero_object_basket_demo"


@dataclass
class Worker:
    index: int
    port: int
    process: subprocess.Popen[str]
    log_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run franka_libero_object_basket_demo.py in parallel and sample "
            "aggregate CPU/RSS for the worker process trees."
        )
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument(
        "--scene-yaml",
        default="franka_alphabet_soup_basket.yaml",
        help="Passed through to the demo.",
    )
    parser.add_argument(
        "--base-port",
        type=int,
        default=8888,
        help="Worker i uses base-port+i for Unity sync and base-port+i+200 for mesh HTTP.",
    )
    parser.add_argument("--sample-interval", type=float, default=1.0)
    parser.add_argument(
        "--timeout-s",
        type=float,
        default=None,
        help="Terminate all still-running workers after this many seconds.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for per-worker logs and JSON summary.",
    )
    parser.add_argument(
        "-v",
        "--vis",
        action="store_true",
        help="Pass --vis to each demo worker. Not recommended for parallel runs.",
    )
    return parser.parse_args()


def _read_process_table() -> dict[int, tuple[int, float, int]]:
    result = subprocess.run(
        ["ps", "-axo", "pid=,ppid=,pcpu=,rss="],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    rows: dict[int, tuple[int, float, int]] = {}
    for line in result.stdout.splitlines():
        parts = line.split()
        if len(parts) != 4:
            continue
        try:
            pid = int(parts[0])
            ppid = int(parts[1])
            cpu_percent = float(parts[2])
            rss_kib = int(parts[3])
        except ValueError:
            continue
        rows[pid] = (ppid, cpu_percent, rss_kib)
    return rows


def _descendants_by_root(
    process_table: dict[int, tuple[int, float, int]],
    root_pids: set[int],
) -> dict[int, set[int]]:
    children_by_parent: dict[int, list[int]] = {}
    for pid, (ppid, _cpu_percent, _rss_kib) in process_table.items():
        children_by_parent.setdefault(ppid, []).append(pid)

    descendants: dict[int, set[int]] = {}
    for root_pid in root_pids:
        seen: set[int] = set()
        stack = [root_pid]
        while stack:
            pid = stack.pop()
            if pid in seen:
                continue
            seen.add(pid)
            stack.extend(children_by_parent.get(pid, []))
        descendants[root_pid] = seen
    return descendants


def sample_workers(workers: list[Worker]) -> dict[str, float | int]:
    process_table = _read_process_table()
    root_pids = {
        worker.process.pid for worker in workers if worker.process.poll() is None
    }
    descendants = _descendants_by_root(process_table, root_pids)
    sampled_pids = set().union(*descendants.values()) if descendants else set()

    total_cpu_percent = 0.0
    total_rss_kib = 0
    for pid in sampled_pids:
        row = process_table.get(pid)
        if row is None:
            continue
        _ppid, cpu_percent, rss_kib = row
        total_cpu_percent += cpu_percent
        total_rss_kib += rss_kib

    return {
        "running_workers": len(root_pids),
        "processes": len(sampled_pids),
        "cpu_percent": total_cpu_percent,
        "rss_mb": total_rss_kib / 1024.0,
    }


def terminate_worker(worker: Worker) -> None:
    if worker.process.poll() is not None:
        return
    try:
        os.killpg(worker.process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        worker.process.wait(timeout=10.0)
    except subprocess.TimeoutExpired:
        os.killpg(worker.process.pid, signal.SIGKILL)
        worker.process.wait()


def launch_workers(args: argparse.Namespace) -> tuple[list[Worker], list[object]]:
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir = args.output_dir / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    workers: list[Worker] = []
    log_files: list[object] = []
    for index in range(args.workers):
        port = args.base_port + index
        log_path = run_dir / f"worker-{index:02d}.log"
        log_file = log_path.open("w", encoding="utf-8")
        log_files.append(log_file)
        cmd = [
            sys.executable,
            str(DEMO_SCRIPT),
            "--scene-yaml",
            args.scene_yaml,
            "--episodes",
            str(args.episodes),
            "--port",
            str(port),
        ]
        if args.vis:
            cmd.append("--vis")
        process = subprocess.Popen(
            cmd,
            cwd=REPO_ROOT,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        workers.append(
            Worker(index=index, port=port, process=process, log_path=log_path)
        )
    return workers, log_files


def main() -> None:
    args = parse_args()
    if args.workers <= 0:
        raise ValueError("--workers must be positive.")
    if args.episodes < 0:
        raise ValueError("--episodes must be non-negative.")
    if args.sample_interval <= 0:
        raise ValueError("--sample-interval must be positive.")

    workers, log_files = launch_workers(args)
    start_time = time.perf_counter()
    samples: list[dict[str, float | int]] = []

    try:
        while True:
            elapsed_s = time.perf_counter() - start_time
            sample = {"elapsed_s": elapsed_s, **sample_workers(workers)}
            samples.append(sample)
            print(
                "t={elapsed_s:7.1f}s running={running_workers} "
                "procs={processes} cpu={cpu_percent:7.1f}% rss={rss_mb:8.1f}MB".format(
                    **sample
                ),
                flush=True,
            )

            if all(worker.process.poll() is not None for worker in workers):
                break
            if args.timeout_s is not None and elapsed_s >= args.timeout_s:
                print(f"timeout reached ({args.timeout_s:.1f}s); terminating workers")
                for worker in workers:
                    terminate_worker(worker)
                break
            time.sleep(args.sample_interval)
    finally:
        for worker in workers:
            terminate_worker(worker)
        for log_file in log_files:
            log_file.close()

    duration_s = time.perf_counter() - start_time
    summary = {
        "duration_s": duration_s,
        "workers": args.workers,
        "episodes": args.episodes,
        "scene_yaml": args.scene_yaml,
        "base_port": args.base_port,
        "sample_interval": args.sample_interval,
        "peak_cpu_percent": max(
            (float(sample["cpu_percent"]) for sample in samples),
            default=0.0,
        ),
        "peak_rss_mb": max(
            (float(sample["rss_mb"]) for sample in samples),
            default=0.0,
        ),
        "mean_cpu_percent": (
            sum(float(sample["cpu_percent"]) for sample in samples) / len(samples)
            if samples
            else 0.0
        ),
        "mean_rss_mb": (
            sum(float(sample["rss_mb"]) for sample in samples) / len(samples)
            if samples
            else 0.0
        ),
        "returncodes": [worker.process.returncode for worker in workers],
        "worker_logs": [str(worker.log_path) for worker in workers],
        "samples": samples,
    }

    summary_path = workers[0].log_path.parent / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        "summary: "
        f"duration={duration_s:.1f}s "
        f"peak_cpu={summary['peak_cpu_percent']:.1f}% "
        f"peak_rss={summary['peak_rss_mb']:.1f}MB "
        f"mean_cpu={summary['mean_cpu_percent']:.1f}% "
        f"mean_rss={summary['mean_rss_mb']:.1f}MB "
        f"summary_json={summary_path}"
    )

    failed_returncodes = [
        returncode
        for returncode in summary["returncodes"]
        if returncode not in (0, None)
    ]
    if failed_returncodes:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
