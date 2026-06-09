"""
Measure scene/bundle YAML parse time (green stderr logs).

Default: parse file into SceneSpec / TaskSpec in Python only (<=5s acceptance metric).
Does NOT run Genesis, materialize_scene, or build_scene unless --include-engine-build.

Default YAML: lab3/scene.yaml (~103 entities — largest scene in bundles/).

From repo root:
  uv run python benchmarks/tactile_benchmark_mini/scripts/measure_scene_load_time.py

Full bundle with task DSL:
  uv run python benchmarks/tactile_benchmark_mini/scripts/measure_scene_load_time.py \\
    --yaml benchmarks/tactile_benchmark_mini/bundles/franka_egg_bundle.yaml

Optional: also time engine materialize (not part of parse-only acceptance):
  uv run python benchmarks/tactile_benchmark_mini/scripts/measure_scene_load_time.py \\
    --include-engine-build -c
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

_DEFAULT_YAML = (
    _PROJECT_ROOT
    / "benchmarks/tactile_benchmark_mini/bundles/lab3/scene.yaml"
)


def _resolve_yaml(path: Path) -> Path:
    if path.is_file():
        return path.resolve()
    for cand in (
        Path(__file__).resolve().parent.parent / path,
        _PROJECT_ROOT / path,
    ):
        if cand.is_file():
            return cand.resolve()
    raise FileNotFoundError(f"Scene YAML not found: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure YAML parse-to-spec time (no engine build by default)."
    )
    parser.add_argument(
        "--yaml",
        type=Path,
        default=_DEFAULT_YAML,
        help=f"Scene/bundle YAML (default: {_DEFAULT_YAML.relative_to(_PROJECT_ROOT)})",
    )
    parser.add_argument(
        "--include-engine-build",
        action="store_true",
        help="After parse, also run initialize + materialize_scene (separate timings)",
    )
    parser.add_argument(
        "-c",
        "--cpu",
        action="store_true",
        help="CPU backend when --include-engine-build is set",
    )
    parser.add_argument(
        "--gpu",
        action="store_true",
        help="GPU backend when --include-engine-build is set",
    )
    parser.add_argument(
        "--backend",
        default="genesis",
        help="Unisis backend for --include-engine-build (default: genesis)",
    )
    args = parser.parse_args()

    yaml_path = _resolve_yaml(args.yaml)
    from unisis.validation.load_timing import log_scene_load
    from unisis.validation.spec import load_bundle

    log_scene_load("[scene-load] === measure_scene_load_time (parse-only) ===")
    load_bundle(yaml_path, log_timing=True)

    if not args.include_engine_build:
        return

    from unisis import Unisis
    from unisis.engine.config import Device
    from unisis.validation.scene import materialize_scene

    scene_spec, _task = load_bundle(yaml_path, log_timing=False)
    if scene_spec is None:
        log_scene_load("[scene-load] no scene: block — skip engine build")
        return

    device = Device.CPU if (args.cpu or not args.gpu) else Device.GPU
    sim = Unisis(backend=str(args.backend), service=None, device=device)
    t0 = time.perf_counter()
    sim.initialize()
    log_scene_load(
        f"[scene-load]   engine initialize : {time.perf_counter() - t0:.3f} s"
    )
    materialize_scene(
        sim,
        scene_spec,
        project_root=str(_PROJECT_ROOT),
        bundle_path=yaml_path,
        show_viewer=False,
        enable_unity_sync=False,
        tactile_fallback=True,
        log_timing=True,
    )


if __name__ == "__main__":
    main()
