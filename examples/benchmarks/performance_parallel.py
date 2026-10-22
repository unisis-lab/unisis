"""Headless Franka throughput benchmark using Unisis with the Genesis backend."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-B", "--n-envs", type=int, default=1024)
    parser.add_argument("--warmup", type=float, default=45.0, help="Warmup seconds.")
    parser.add_argument(
        "--duration", type=float, default=15.0, help="Recording seconds."
    )
    parser.add_argument("--cpu", action="store_true", help="Use CPU instead of GPU.")
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "output/benchmarks"
    )
    args = parser.parse_args()
    if args.n_envs < 1:
        parser.error("--n-envs must be positive")
    if not math.isfinite(args.warmup) or args.warmup < 0:
        parser.error("--warmup must be finite and nonnegative")
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration must be finite and positive")

    import genesis as gs
    import numpy as np

    from unisis import Unisis
    from unisis.engine.config import Device, SimOptionsConfig

    # Genesis 1.4 uses Quadrants; older Genesis releases use Taichi.
    try:
        import quadrants as runtime
    except ImportError:
        import taichi as runtime

    sim = Unisis(
        backend="genesis", device=Device.CPU if args.cpu else Device.GPU, service=None
    )
    sim.initialize(performance_mode=True, precision="32", logging_level="warning")
    try:
        sim.add_entity({"id": "ground", "type": "plane"})
        franka = sim.add_entity(
            {"id": "franka", "type": "mjcf", "file": "xml/franka_emika_panda/panda.xml"}
        )
        sim.create_scene(
            auto_build=False,
            sim_options=SimOptionsConfig(dt=0.01),
            show_viewer=False,
            show_FPS=False,
            enable_unity_sync=False,
        )
        started = time.perf_counter()
        sim.build_scene(
            sync_entity_pose=False, n_envs=args.n_envs, env_spacing=(1.0, 1.0)
        )
        runtime.sync()
        build_seconds = time.perf_counter() - started
        # Same fixed position target as Genesis examples/speed_benchmark/franka.py.
        franka.backend_entity.control_dofs_position(
            np.tile([0, 0, 0, -1.0, 0, 1.0, 0, 0.02, 0.02], (args.n_envs, 1))
        )
        # Always compile the step path before the warmup/recording windows.
        sim.step()
        runtime.sync()
        started = time.perf_counter()
        while time.perf_counter() - started < args.warmup:
            sim.step()
        runtime.sync()
        steps = 0
        started = time.perf_counter()
        while time.perf_counter() - started < args.duration:
            sim.step()
            steps += 1
        runtime.sync()
        elapsed = time.perf_counter() - started
        per_env_fps = steps / elapsed
        result = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "backend": "genesis",
            "genesis_version": gs.__version__,
            "device": str(gs.device),
            "n_envs": args.n_envs,
            "dt": 0.01,
            "performance_mode": True,
            "build_seconds": build_seconds,
            "warmup_seconds": args.warmup,
            "requested_record_seconds": args.duration,
            "elapsed_seconds": elapsed,
            "steps": steps,
            "per_env_fps": per_env_fps,
            "per_env_realtime_factor": per_env_fps * 0.01,
            "total_fps": per_env_fps * args.n_envs,
        }
        args.output_dir.mkdir(parents=True, exist_ok=True)
        output = args.output_dir / f"franka_{time.time_ns()}.json"
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
        print(f"Results: {output}")
    finally:
        sim.close_scene(sync_state=False)


if __name__ == "__main__":
    main()
