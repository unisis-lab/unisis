#!/usr/bin/env python3
"""
Offline demo for README §5.1 temporal semantics (no simulation).

Shows:
  - N=1: a one-frame height spike can satisfy stage + success (with success_hold_steps=1).
  - Stage when with for 5 steps: same spike never holds 5 consecutive frames → stage not reached.
  - success_hold_steps=5: success predicate may be true for one frame, but streak never reaches 5.

Run (offline, no sim / no viewer):
  uv run python benchmarks/tactile_benchmark_mini/runners/demo_temporal_semantics.py
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore

from unisis.validation.evaluator import evaluate_trajectory
from unisis.validation.spec import task_from_dict


def _spike_trajectory(num_steps: int = 30, spike_at: int = 10) -> list[dict]:
    """Flat object height except one frame spike (z=0.5)."""
    low = [0.0, 0.0, 0.01]
    high = [0.0, 0.0, 0.5]
    tid = "demo_spike_object"
    out: list[dict] = []
    for i in range(num_steps):
        out.append(
            {
                "object_pos": high if i == spike_at else low,
                "tracked_entity_id": tid,
            }
        )
    return out


def _load_base_doc() -> dict:
    task_path = (
        Path(__file__).resolve().parent.parent / "bundles" / "demo_temporal_spike.yaml"
    )
    if yaml is None:
        raise RuntimeError("PyYAML required: pip install pyyaml")
    with open(task_path, encoding="utf-8") as f:
        doc = yaml.safe_load(f)
    if not isinstance(doc, dict):
        raise ValueError("demo_temporal_spike.yaml must be a mapping")
    return doc


def main() -> None:
    traj = _spike_trajectory()
    base = _load_base_doc()

    # A: default YAML — for 1 step, success_hold 1 → episode success at spike frame.
    t_a = task_from_dict(copy.deepcopy(base))
    r_a = evaluate_trajectory(t_a, traj)
    print("=== A: stage when 'h > 0.02 for 1 steps', success_hold_steps=1 ===")
    print(
        f"    success={r_a.success} reason={r_a.termination_reason} step={r_a.termination_step}"
    )
    print(f"    reached_stages={r_a.reached_stages}\n")

    # B: require 5 consecutive frames for stage — spike is only 1 frame → no stage.
    b = copy.deepcopy(base)
    b["stages"][0]["when"]["all"][0] = "h: > 0.02 for 5 steps"
    t_b = task_from_dict(b)
    r_b = evaluate_trajectory(t_b, traj)
    print("=== B: stage when 'h > 0.02 for 5 steps' (same one-frame spike) ===")
    print(
        f"    success={r_b.success} reason={r_b.termination_reason} step={r_b.termination_step}"
    )
    print(f"    reached_stages={r_b.reached_stages}\n")

    # C: stage/success for 1 step, but need 5 consecutive success frames — streak resets each gap.
    c = copy.deepcopy(base)
    c.setdefault("termination", {})["success_hold_steps"] = 5
    t_c = task_from_dict(c)
    r_c = evaluate_trajectory(t_c, traj)
    print("=== C: same as A but termination.success_hold_steps=5 ===")
    print(
        f"    success={r_c.success} reason={r_c.termination_reason} step={r_c.termination_step}"
    )
    print(f"    reached_stages={r_c.reached_stages}\n")

    print(
        "Takeaway: N is configurable; N=1 is the 'instant' (single-frame) case. "
        "Weak spot is 'ever true in a window', not one-frame checks."
    )


if __name__ == "__main__":
    main()
