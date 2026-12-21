"""Run paired remote decision backends on bounded Genesis control tasks."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import statistics
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from examples.teleop.agentic.task_suite import TASKS, evaluate_trace

ROOT = Path(__file__).resolve().parents[3]
MODES = ("llm", "decision", "combined")


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _config_fingerprint(llm, decision) -> str:
    data = json.dumps([asdict(llm), asdict(decision)], sort_keys=True).encode()
    return hashlib.sha256(data).hexdigest()


def _public_url(value: str) -> str:
    url = urlsplit(value)
    return urlunsplit((url.scheme, url.netloc.rsplit("@", 1)[-1], url.path, "", ""))


def _write(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def _timings(steps: list[dict]) -> dict:
    result = {}
    for key in ("inference_ms", "control_ms", "simulation_ms", "step_wall_ms"):
        values = [float(row[key]) for row in steps if key in row]
        if any(not math.isfinite(value) or value < 0 for value in values):
            raise ValueError("Trace contains invalid timing values")
        if values:
            result[key] = {
                "count": len(values),
                "mean": statistics.mean(values),
                "median": statistics.median(values),
                "p95_nearest_rank": sorted(values)[math.ceil(len(values) * 0.95) - 1],
                "total": sum(values),
            }
    return result


def aggregate(runs: list[dict]) -> dict:
    result = {}
    for mode in MODES:
        selected = [run for run in runs if run["mode"] == mode]
        timing = {}
        for key in ("inference_ms", "control_ms", "simulation_ms", "step_wall_ms"):
            parts = [run["timings"][key] for run in selected if key in run["timings"]]
            count = sum(part["count"] for part in parts)
            total = sum(part["total"] for part in parts)
            if count:
                timing[key] = {"count": count, "total": total, "mean": total / count}
        result[mode] = {
            "runs": len(selected),
            "passed": sum(run["evaluation"]["pass"] for run in selected),
            "process_errors": sum(run["process_exit_code"] != 0 for run in selected),
            "inference_failures_reported": sum(
                run.get("inference_failures") or 0 for run in selected
            ),
            "incomplete_runs": sum(
                not run["evaluation"]["trace_complete"] for run in selected
            ),
            "timings": timing,
            "per_task": {
                task: {
                    "runs": sum(run["task"] == task for run in selected),
                    "passed": sum(
                        run["task"] == task and run["evaluation"]["pass"]
                        for run in selected
                    ),
                }
                for task in dict.fromkeys(run["task"] for run in selected)
            },
        }
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="New output directory"
    )
    parser.add_argument("--profile", default="qwen-http")
    parser.add_argument("--decision-endpoint")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--plan-interval", type=int, default=4)
    parser.add_argument("--episode-timeout-s", type=float, default=180)
    parser.add_argument("--tasks", nargs="+", choices=[task.name for task in TASKS])
    args = parser.parse_args(argv)
    if args.repeats < 1 or args.plan_interval < 1:
        parser.error("repeats and plan-interval must be positive")
    if not math.isfinite(args.episode_timeout_s) or args.episode_timeout_s <= 0:
        parser.error("episode-timeout-s must be finite and positive")
    output = args.output.expanduser().resolve()
    if output.exists():
        parser.error("output must be a fresh directory")

    from examples.teleop.agentic.ai.decision_http_backend import DecisionHTTPConfig
    from unisis.utils.llm_config import LLMConfig

    llm = LLMConfig.from_env(profile=args.profile)
    decision = DecisionHTTPConfig.from_env(endpoint=args.decision_endpoint)
    if llm.max_retries != 0:
        parser.error("the selected profile must explicitly set max_retries: 0")
    config_fingerprint = _config_fingerprint(llm, decision)
    tasks = [task for task in TASKS if not args.tasks or task.name in args.tasks]
    source_paths = [
        *Path(__file__).parent.glob("ai/*.py"),
        Path(__file__),
        Path(__file__).with_name("task_suite.py"),
        Path(__file__).with_name("run_ai_teleop.py"),
        Path(__file__).with_name("scene_loader.py"),
        Path(__file__).with_name("teleop.py"),
        ROOT / "unisis/utils/llm_config.py",
        ROOT / "unisis/utils/llm_client.py",
        Path(__file__).parent / "scenes/franka_block.yaml",
    ]
    source_hashes = {str(path.relative_to(ROOT)): _hash(path) for path in source_paths}
    jobs = []
    for repeat in range(args.repeats):
        for index, task in enumerate(tasks):
            offset = (repeat + index) % len(MODES)
            for mode in MODES[offset:] + MODES[:offset]:
                jobs.append((repeat, task, mode))
    output.mkdir(parents=True)
    manifest = {
        "scope": "Complete backend implementations on aerial control tasks, not a manipulation benchmark",
        "simulation": {
            "backend": "genesis",
            "device": "cpu",
            "headless": True,
            "step_ms": 100,
        },
        "profile": args.profile,
        "config_fingerprint": config_fingerprint,
        "chat": {
            "model": llm.model,
            "base_url": _public_url(llm.base_url),
            "max_tokens": llm.max_tokens,
            "max_retries": llm.max_retries,
        },
        "decision": {
            "model": decision.model,
            "endpoint": _public_url(decision.endpoint),
        },
        "plan_interval": args.plan_interval,
        "repeats": args.repeats,
        "episode_timeout_s": args.episode_timeout_s,
        "tasks": [asdict(task) for task in tasks],
        "jobs": [
            {"repeat": repeat, "task": task.name, "mode": mode}
            for repeat, task, mode in jobs
        ],
        "history_contract": {
            "llm": "Up to four preceding conversation turns plus current state and feedback",
            "decision": "Current state and previous execution feedback",
            "combined": "Retained current subtask; each planner call reads current state and previous feedback",
        },
        "sources": source_hashes,
        "lock_sha256": _hash(ROOT / "uv.lock"),
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("genesis-world", "openai", "numpy", "torch")
        },
    }
    _write(output / "manifest.json", manifest)
    runs = []
    initial_states = {}
    for job_number, (repeat, task, mode) in enumerate(jobs, 1):
        if any(
            _hash(ROOT / path) != expected for path, expected in source_hashes.items()
        ):
            raise RuntimeError(
                "Evaluation sources changed during the matrix; retain results and start a fresh matrix"
            )
        if (
            _config_fingerprint(
                LLMConfig.from_env(profile=args.profile),
                DecisionHTTPConfig.from_env(endpoint=args.decision_endpoint),
            )
            != config_fingerprint
        ):
            raise RuntimeError("Model configuration changed during the matrix")
        stem = f"{task.name}-r{repeat}-{mode}"
        trace = output / f"{stem}.jsonl"
        log = output / f"{stem}.log"
        command = [
            sys.executable,
            "-m",
            "examples.teleop.agentic.run_ai_teleop",
            "--backend",
            mode,
            "--headless",
            "--max-decisions",
            str(task.max_decisions),
            "--task",
            task.prompt,
            "--trace",
            str(trace),
        ]
        if mode in ("llm", "combined"):
            command += ["--profile", args.profile]
        if mode in ("decision", "combined"):
            command += ["--decision-endpoint", decision.endpoint]
        if mode == "combined":
            command += ["--plan-interval", str(args.plan_interval)]
        started = time.monotonic()
        with log.open("w") as stream:
            try:
                completed = subprocess.run(
                    command,
                    cwd=ROOT,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    timeout=args.episode_timeout_s,
                    check=False,
                )
                code = completed.returncode
            except subprocess.TimeoutExpired:
                code = 124
        elapsed = time.monotonic() - started
        records = []
        trace_error = False
        if trace.exists():
            for line in trace.read_text().splitlines():
                try:
                    record = json.loads(line)
                    if not isinstance(record, dict):
                        raise ValueError("Trace record must be an object")
                    records.append(record)
                except ValueError:
                    trace_error = True
                    break
        evaluation = evaluate_trace(task, records)
        steps = [row for row in records if "decision_index" in row]
        try:
            timings = _timings(steps)
        except (ValueError, TypeError):
            timings = {}
            evaluation["pass"] = False
            evaluation["violations"].append("trace: invalid timing values")
        if trace_error:
            evaluation["pass"] = False
            evaluation["violations"].append("trace: malformed JSON line")
        if code != 0:
            evaluation["pass"] = False
            evaluation["violations"].append(f"process: exit code {code}")
        if steps:
            pair = (task.name, repeat)
            first_request = steps[0].get("request")
            initial = (
                first_request.get("observation")
                if isinstance(first_request, dict)
                else None
            )
            if not isinstance(initial, dict) or not evaluation["initial_state_valid"]:
                evaluation["pass"] = False
                evaluation["paired_initial_state_identical"] = False
                evaluation["violations"].append(
                    "initial: missing or invalid state for pairing"
                )
            else:
                reference = initial_states.setdefault(pair, initial)
                evaluation["paired_initial_state_identical"] = initial == reference
                if initial != reference:
                    evaluation["pass"] = False
                    evaluation["violations"].append("initial: paired state mismatch")
        try:
            inputs_unchanged = (
                all(
                    _hash(ROOT / path) == expected
                    for path, expected in source_hashes.items()
                )
                and _config_fingerprint(
                    LLMConfig.from_env(profile=args.profile),
                    DecisionHTTPConfig.from_env(endpoint=args.decision_endpoint),
                )
                == config_fingerprint
            )
        except (OSError, ValueError):
            inputs_unchanged = False
        if not inputs_unchanged:
            evaluation["pass"] = False
            evaluation["violations"].append(
                "inputs: source or configuration changed during episode"
            )
        ends = [row for row in records if row.get("event") == "run_end"]
        end_result = ends[-1].get("result") if ends else None
        inference_failures = (
            end_result.get("inference_failures")
            if isinstance(end_result, dict)
            else None
        )
        if type(inference_failures) is not int or inference_failures < 0:
            inference_failures = None
        run = {
            "task": task.name,
            "repeat": repeat,
            "mode": mode,
            "process_exit_code": code,
            "process_wall_s": elapsed,
            "inference_failures": inference_failures,
            "trace": trace.name,
            "trace_sha256": _hash(trace) if trace.exists() else None,
            "log": log.name,
            "evaluation": evaluation,
            "timings": timings,
        }
        runs.append(run)
        _write(
            output / "results.json",
            {
                "status": "invalidated"
                if not inputs_unchanged
                else "running"
                if job_number < len(jobs)
                else "complete",
                "runs": runs,
                "summary": aggregate(runs),
            },
        )
        print(
            f"[{job_number}/{len(jobs)}] {task.name} repeat={repeat} mode={mode} pass={evaluation['pass']} exit={code} wall={elapsed:.1f}s",
            flush=True,
        )
        if not inputs_unchanged:
            return 2
    return 0 if all(run["evaluation"]["pass"] for run in runs) else 2


if __name__ == "__main__":
    raise SystemExit(main())
