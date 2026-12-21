"""Opt-in software control-chain timing using the host monotonic clock."""

from __future__ import annotations

import csv
import json
import os
import platform
import time
from pathlib import Path


class TeleopPerformanceProfile:
    """Record per-command latency and simulation step timing into CSV/JSON."""

    def __init__(
        self,
        directory: str | Path,
        duration_s: float = 180.0,
        warmup_s: float = 10.0,
    ) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.duration_s = float(duration_s)
        self.warmup_s = float(warmup_s)
        self.started: float | None = None
        self.closed = False
        self.rows: list[dict[str, object]] = []
        self.steps: list[tuple[int, float]] = []
        self.last_notice = 0.0
        self.file = (self.directory / "commands.csv").open("w", newline="", encoding="utf-8")
        self.fields = [
            "frame_ready_ns",
            "tracker_done_ns",
            "publish_ns",
            "received_ns",
            "command_submitted_ns",
            "tracker_processing_ms",
            "transfer_age_ms",
            "mapping_ms",
            "ik_ms",
            "software_control_latency_ms",
        ]
        self.writer = csv.DictWriter(self.file, fieldnames=self.fields)
        self.writer.writeheader()
        print(
            f"[performance] waiting for hand input; warmup {warmup_s:g}s, "
            f"measurement {duration_s:g}s; output={self.directory}",
            flush=True,
        )

    @classmethod
    def from_environment(cls) -> "TeleopPerformanceProfile | None":
        directory = (
            os.environ.get("UNISIS_TELEOP_PERFORMANCE_DIR")
            or os.environ.get("SWIFT_PERFORMANCE_DIR")
        )
        if not directory:
            return None
        seconds_raw = (
            os.environ.get("UNISIS_TELEOP_PERFORMANCE_SECONDS")
            or os.environ.get("SWIFT_PERFORMANCE_SECONDS")
            or "180"
        )
        return cls(directory, float(seconds_raw))

    def finished(self) -> bool:
        return (
            self.started is not None
            and time.monotonic() - self.started >= self.warmup_s + self.duration_s
        )

    def step(self, elapsed_ms: float) -> None:
        if (
            self.started is not None
            and self.warmup_s <= time.monotonic() - self.started < self.warmup_s + self.duration_s
        ):
            self.steps.append((time.monotonic_ns(), float(elapsed_ms)))

    def command(self, frame: dict[str, object], ik_ms: float | None, submitted_ns: int) -> None:
        keys = ("frame_ready_ns", "tracker_done_ns", "publish_ns", "received_ns")
        if not all(isinstance(frame.get(k), int) for k in keys):
            return
        if not (
            0
            < int(frame["frame_ready_ns"])
            <= int(frame["tracker_done_ns"])
            <= int(frame["publish_ns"])
            <= int(frame["received_ns"])
            <= submitted_ns
        ):
            return
        if self.started is None:
            self.started = time.monotonic()
        elapsed = time.monotonic() - self.started
        if elapsed - self.last_notice >= 10:
            self.last_notice = elapsed
            print(
                f"[performance] {max(0, elapsed - self.warmup_s):.0f}/{self.duration_s:g}s "
                f"measured; samples={len(self.rows)}",
                flush=True,
            )
            self.file.flush()
        if elapsed < self.warmup_s or elapsed >= self.warmup_s + self.duration_s:
            return
        row: dict[str, object] = {k: frame[k] for k in keys}
        row.update(
            command_submitted_ns=submitted_ns,
            tracker_processing_ms=(int(frame["tracker_done_ns"]) - int(frame["frame_ready_ns"])) / 1e6,
            transfer_age_ms=(int(frame["received_ns"]) - int(frame["publish_ns"])) / 1e6,
            mapping_ms=frame.get("mapping_ms"),
            ik_ms=ik_ms,
            software_control_latency_ms=(submitted_ns - int(frame["frame_ready_ns"])) / 1e6,
        )
        self.rows.append(row)
        self.writer.writerow(row)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.file.close()
        import numpy as np

        elapsed = (
            max(0.0, min(self.duration_s, time.monotonic() - self.started - self.warmup_s))
            if self.started
            else 0.0
        )
        summary: dict[str, object] = {
            "measurement_duration_s": elapsed,
            "requested_duration_s": self.duration_s,
            "warmup_s": self.warmup_s,
            "unique_command_frames": len(self.rows),
            "unique_command_frame_hz": len(self.rows) / elapsed if elapsed else None,
            "host": platform.platform(),
            "processor": platform.machine(),
            "measurement_boundary": (
                "Host aligned RGB-D frame ready to joint command submission; "
                "excludes camera exposure/USB acquisition and physical actuator response."
            ),
            "metrics": {},
        }
        metrics: dict[str, object] = summary["metrics"]  # type: ignore[assignment]
        for field in self.fields[5:]:
            values = [r[field] for r in self.rows if r[field] is not None]
            if values:
                metrics[field] = {
                    "median": float(np.median(values)),
                    "p95": float(np.percentile(values, 95)),
                    "n": len(values),
                }
        if self.steps:
            values = [v for _, v in self.steps]
            metrics["simulation_step_with_viewer_ms"] = {
                "median": float(np.median(values)),
                "p95": float(np.percentile(values, 95)),
                "n": len(values),
            }
            summary["simulation_step_hz"] = len(values) / elapsed if elapsed else None
        with (self.directory / "simulation_steps.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["timestamp_ns", "step_with_viewer_ms"])
            w.writerows(self.steps)
        (self.directory / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(
            "[performance] saved summary: " + str(self.directory / "summary.json"),
            flush=True,
        )
        print(json.dumps(summary, indent=2), flush=True)
