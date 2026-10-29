"""Paper Exp4 SO101 real-robot trial logger (manual S/F, 120s, no rollback)."""

from __future__ import annotations

import csv
import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_TIMEOUT_S = 120.0
TASKS = ("T1", "T2", "T3")
INTERFACES = ("body", "leader", "anyteleop")

_CSV_FIELDS = (
    "run_id",
    "timestamp_utc",
    "task",
    "interface",
    "operator",
    "result",
    "elapsed_s",
    "operate_s",
    "reset_s",
    "timeout_s",
    "run_dir",
)


def default_exp4_root(project_root: Path) -> Path:
    return project_root / "Paper" / "exp4_so101"


def resolve_timeout_s(explicit: float | None = None) -> float:
    if explicit is not None and explicit > 0:
        return float(explicit)
    env = os.environ.get("UNISIS_PAPER_TIMEOUT_S", "").strip()
    if env:
        try:
            value = float(env)
            if value > 0:
                return value
        except ValueError:
            pass
    return DEFAULT_TIMEOUT_S


@dataclass
class PaperExp4Trial:
    root: Path
    task: str
    interface: str
    operator: str = ""
    timeout_s: float = DEFAULT_TIMEOUT_S
    run_id: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )
    t0: float = field(default_factory=time.monotonic)
    result: str | None = None
    operate_s: float = 0.0
    reset_s: float = 0.0
    _timer_armed: bool = False
    _reset_mark: float | None = None

    def __post_init__(self) -> None:
        self.task = str(self.task).upper()
        if self.task not in TASKS:
            raise ValueError(f"task must be one of {TASKS}, got {self.task}")
        self.interface = str(self.interface).lower()
        if self.interface not in INTERFACES:
            raise ValueError(
                f"interface must be one of {INTERFACES}, got {self.interface}"
            )
        self.root = Path(self.root)
        self.run_dir = self.root / "runs" / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.root.mkdir(parents=True, exist_ok=True)
        meta = {
            "run_id": self.run_id,
            "task": self.task,
            "interface": self.interface,
            "operator": self.operator,
            "timeout_s": self.timeout_s,
            "note": "Real-robot: manual S=success F=fail; Z marks reset time; no undo.",
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        (self.run_dir / "meta.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"[paper-exp4] PREPARE task={self.task} interface={self.interface} "
            f"timeout={self.timeout_s:.0f}s → {self.run_dir}",
            flush=True,
        )
        print(
            "[paper-exp4] KEYS: S=success  F=fail  Z=reset(计重置时间)  "
            "(真机禁止回滚/undo)",
            flush=True,
        )

    def arm_timer(self) -> None:
        if self._timer_armed:
            return
        self.t0 = time.monotonic()
        self._timer_armed = True
        print(
            f"[paper-exp4] TIMER ARMED {self.timeout_s:.0f}s (scene load not counted)",
            flush=True,
        )

    @property
    def elapsed_s(self) -> float:
        if not self._timer_armed:
            return 0.0
        return float(time.monotonic() - self.t0)

    def timed_out(self) -> bool:
        return self.result is None and self.elapsed_s >= self.timeout_s

    def mark_success(self) -> None:
        if self.result is None:
            self.result = "success"
            self._close_operate()

    def mark_fail(self) -> None:
        if self.result is None:
            self.result = "fail"
            self._close_operate()

    def mark_timeout_fail(self) -> None:
        if self.result is None:
            self.result = "timeout_fail"
            self._close_operate()

    def mark_reset(self) -> None:
        """Call when operator hits Z (scene/object reset). Accumulates reset_s."""
        if self.result is not None or not self._timer_armed:
            return
        now = time.monotonic()
        if self._reset_mark is None:
            # Count a short reset pulse; next teleop continues operate clock.
            self._reset_mark = now
            self.reset_s += 0.0
        # Attribute time until next non-reset activity as reset; simple: +1s floor per Z
        self.reset_s += 1.0
        print(
            f"[paper-exp4] RESET marked (reset_s≈{self.reset_s:.1f}s)",
            flush=True,
        )

    def _close_operate(self) -> None:
        self.operate_s = max(0.0, self.elapsed_s - self.reset_s)

    def finalize(self) -> Path:
        if self.result is None:
            self.result = "timeout_fail"
            self._close_operate()
        elapsed = self.elapsed_s
        summary = {
            "run_id": self.run_id,
            "task": self.task,
            "interface": self.interface,
            "operator": self.operator,
            "result": self.result,
            "elapsed_s": round(elapsed, 3),
            "operate_s": round(self.operate_s, 3),
            "reset_s": round(self.reset_s, 3),
            "timeout_s": self.timeout_s,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
        }
        (self.run_dir / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        csv_path = self.root / "trials.csv"
        new_file = not csv_path.is_file()
        with csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=_CSV_FIELDS)
            if new_file:
                writer.writeheader()
            writer.writerow(
                {
                    "run_id": self.run_id,
                    "timestamp_utc": summary["finished_utc"],
                    "task": self.task,
                    "interface": self.interface,
                    "operator": self.operator,
                    "result": self.result,
                    "elapsed_s": f"{elapsed:.3f}",
                    "operate_s": f"{self.operate_s:.3f}",
                    "reset_s": f"{self.reset_s:.3f}",
                    "timeout_s": f"{self.timeout_s:.3f}",
                    "run_dir": str(self.run_dir),
                }
            )
        print(
            f"[paper-exp4] DONE result={self.result} elapsed={elapsed:.1f}s "
            f"operate={self.operate_s:.1f}s reset={self.reset_s:.1f}s csv={csv_path}",
            flush=True,
        )
        return csv_path


def make_exp4_trial(
    *,
    project_root: Path,
    task: str,
    interface: str,
    operator: str = "",
    timeout_s: float | None = None,
) -> PaperExp4Trial:
    return PaperExp4Trial(
        root=default_exp4_root(project_root),
        task=task,
        interface=interface,
        operator=operator,
        timeout_s=resolve_timeout_s(timeout_s),
    )
