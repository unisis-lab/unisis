"""Declarative soft-body simulation via MuJoCo <flexcomp> in Unisis.

Loads `jelly_flex.yaml` (`type: flex`), steps MuJoCo physics, measures
deformable vertex compression and lateral spread through `MuJoCoMeshCollector`,
and optionally streams live deformable vertices to UnisisRender (`--client`).

Usage:
    uv run python -m examples.basic.soft_body_flex --steps 180
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from unisis import Unisis
from unisis.engine.config import Device, load_default
from unisis.engine.data.collectors.mujoco_mesh import MuJoCoMeshCollector
from unisis.validation.scene import materialize_scene
from unisis.validation.spec import load_scene_yaml

DEFAULT_SCENE = Path("examples/synthesis/scene_yaml/soft/jelly_flex.yaml")
DEFAULT_OUTPUT = Path("outputs/soft-body/report.json")


def _measure_flex(verts: np.ndarray) -> dict[str, Any]:
    com = np.mean(verts, axis=0)
    mins = np.min(verts, axis=0)
    maxs = np.max(verts, axis=0)
    spans = maxs - mins
    return {
        "com": [float(v) for v in com],
        "thickness_z": float(spans[2]),
        "span_xy": float(max(spans[0], spans[1])),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    scene_yaml = Path(args.scene_yaml).expanduser().resolve()
    spec = load_scene_yaml(scene_yaml)
    sim = Unisis(
        backend="mujoco",
        device=Device.CPU,
        service=load_default()["service"] if args.client else None,
    )
    try:
        sim.initialize()
        entities, _ = materialize_scene(
            sim,
            spec,
            bundle_path=scene_yaml,
            show_viewer=bool(args.vis),
            enable_unity_sync=bool(args.client),
        )
        jelly = entities["jelly"]
        collector = MuJoCoMeshCollector()
        scene_wrapper = sim.get_scene()

        state0 = collector.collect_flex_vertex_state(scene_wrapper, jelly)
        if state0 is None or not state0.get("vertices"):
            raise RuntimeError("No deformable flex vertices returned by MuJoCoMeshCollector")
        verts0 = np.asarray(state0["vertices"], dtype=float).reshape(-1, 3)
        if not np.isfinite(verts0).all():
            raise RuntimeError("Initial flex vertices contain non-finite values")
        init_metrics = _measure_flex(verts0)

        min_thickness_z = init_metrics["thickness_z"]
        max_span_xy = init_metrics["span_xy"]
        last_verts = verts0
        for _ in range(args.steps):
            sim.step()
            st = collector.collect_flex_vertex_state(scene_wrapper, jelly)
            if st is None or not st.get("vertices"):
                raise RuntimeError("Missing flex vertices during stepping")
            verts = np.asarray(st["vertices"], dtype=float).reshape(-1, 3)
            if not np.isfinite(verts).all():
                raise RuntimeError("Non-finite flex vertices during stepping")
            m = _measure_flex(verts)
            min_thickness_z = min(min_thickness_z, m["thickness_z"])
            max_span_xy = max(max_span_xy, m["span_xy"])
            last_verts = verts

        final_metrics = _measure_flex(last_verts)
        compression_ratio = min_thickness_z / max(init_metrics["thickness_z"], 1e-9)
        spread_ratio = max_span_xy / max(init_metrics["span_xy"], 1e-9)
        fell = final_metrics["com"][2] < init_metrics["com"][2] - 0.15
        deformed = compression_ratio < 0.98 or spread_ratio > 1.01
        passed = bool(fell and deformed)
        return {
            "passed": passed,
            "scene_yaml": str(scene_yaml),
            "steps": args.steps,
            "vertex_count": int(verts0.shape[0]),
            "initial_com": [round(v, 5) for v in init_metrics["com"]],
            "final_com": [round(v, 5) for v in final_metrics["com"]],
            "initial_thickness_z_m": round(init_metrics["thickness_z"], 5),
            "min_thickness_z_m": round(min_thickness_z, 5),
            "initial_span_xy_m": round(init_metrics["span_xy"], 5),
            "max_span_xy_m": round(max_span_xy, 5),
            "compression_ratio": round(compression_ratio, 5),
            "spread_ratio": round(spread_ratio, 5),
        }
    finally:
        sim.stop_sync()
        sim.close_scene()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-yaml", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("-v", "--vis", action="store_true", help="Show the native viewer")
    parser.add_argument("--client", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.steps < 10:
        raise ValueError("--steps must be >= 10")
    report = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
