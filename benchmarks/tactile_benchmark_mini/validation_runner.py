"""
Generic loader/runner for tactile_benchmark_mini YAML bundles.

Goal: load any task bundle YAML, materialize its scene, optionally record a trajectory,
and run the standard validation/evaluation pipeline.

This runner intentionally does NOT implement teleop/IK control logic.

Quick test (CPU + viewer; run from repo root; --yaml resolves under benchmarks/tactile_benchmark_mini/):
  uv run python benchmarks/tactile_benchmark_mini/validation_runner.py --yaml bundles/franka_blocks_bundle.yaml -c -v

Same idea with another bundle, e.g. scissors:
  uv run python benchmarks/tactile_benchmark_mini/validation_runner.py --yaml bundles/franka_tray_scissors_bundle.yaml -c -v
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from unisis import Unisis
from unisis.engine.config import Device, ServiceConfig, load_default
from unisis.engine.trajectory import TrajectoryConfig, TrajectoryEntityBinding
from unisis.validation import ValidationEngine
from unisis.validation.scene import materialize_scene
from unisis.validation.spec import load_scene_yaml


def _maybe_extra_gripper_width(entities: dict) -> callable:
    franka = entities.get("robot_franka")
    if franka is None or not hasattr(franka, "get_joint_count"):
        return lambda _s: {}
    try:
        n_dofs = int(franka.get_joint_count())
    except Exception:
        return lambda _s: {}
    if n_dofs < 2:
        return lambda _s: {}
    fingers_dof_idx = list(range(n_dofs - 2, n_dofs))

    def extra(_s: Unisis):
        try:
            q = franka.get_dof_positions(fingers_dof_idx)
            q = np.asarray(q).flatten()
            w = float(np.mean(q)) if len(q) else 0.0
            return {
                "gripper_width": w,
                # Keep legacy reference values for downstream normalization signals.
                "gripper_width_open": 0.04,
                "gripper_width_closed": -0.03,
            }
        except Exception:
            return {}

    return extra


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generic YAML runner: load scene, step, record, evaluate."
    )
    parser.add_argument(
        "--yaml",
        required=True,
        help="Path to a tactile_benchmark_mini bundle YAML (e.g. bundles/franka_blocks_bundle.yaml)",
    )
    parser.add_argument(
        "--backend",
        default="genesis",
        help="Unisis backend (default: genesis).",
    )
    parser.add_argument(
        "-c", "--cpu", action="store_true", help="CPU device (recommended)"
    )
    parser.add_argument(
        "--gpu", action="store_true", help="GPU device (explicit opt-in)"
    )
    parser.add_argument(
        "-v", "--vis", action="store_true", help="Show viewer (if supported by backend)"
    )
    parser.add_argument(
        "--client",
        dest="client",
        action="store_true",
        default=True,
        help="Enable Unity sync (default: enabled)",
    )
    parser.add_argument(
        "--no-client", dest="client", action="store_false", help="Disable Unity sync"
    )
    # Default to Unity sync enabled; use --no-client to opt out.
    parser.set_defaults(client=True)
    parser.add_argument(
        "--unity-port",
        type=int,
        default=None,
        help="Unity sync TCP port to listen on (overrides config.yaml service.port).",
    )
    parser.add_argument(
        "--mesh-port",
        type=int,
        default=None,
        help="Mesh HTTP port for unity_mesh_data (overrides config). If omitted but --unity-port is set, defaults to unity_port+200 so multiple runners do not fight for 8080.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Max sim steps to run (default: task termination.max_steps from YAML)",
    )
    parser.add_argument(
        "--scene-only",
        action="store_true",
        help="Load only scene: from YAML and just run simulation steps (no evaluation).",
    )
    parser.add_argument(
        "--no-record",
        action="store_true",
        help="Run but skip trajectory recording (still evaluates whatever was recorded)",
    )
    parser.add_argument(
        "--strict-tactile",
        action="store_true",
        help="Fail if tactile sensors cannot be created",
    )
    parser.add_argument(
        "--scene-load-timing",
        action="store_true",
        help="Green stderr logs for YAML parse to SceneSpec/TaskSpec only (no engine build)",
    )
    parser.add_argument(
        "--scene-load-include-build",
        action="store_true",
        help="With --scene-load-timing, also log materialize_scene / build_scene phases",
    )
    args = parser.parse_args()

    # Resolve YAML path: allow relative to this directory or repo root.
    yaml_path = Path(args.yaml)
    if not yaml_path.is_file():
        cand = Path(__file__).resolve().parent / yaml_path
        if cand.is_file():
            yaml_path = cand
        else:
            cand2 = _PROJECT_ROOT / yaml_path
            if cand2.is_file():
                yaml_path = cand2

    engine = None
    scene_only_spec = None
    if args.scene_only:
        scene_only_spec = load_scene_yaml(
            str(yaml_path), log_timing=bool(args.scene_load_timing)
        )
        # Scene-only runs are for debugging scene materialization, not task evaluation.
        sim_step_limit = int(args.steps) if args.steps is not None else 100000
    else:
        if args.scene_load_timing:
            from unisis.validation.spec import load_bundle

            scene_spec, task_spec = load_bundle(yaml_path, log_timing=True)
            engine = ValidationEngine(task=task_spec, scene=scene_spec, source_path=yaml_path)
        else:
            engine = ValidationEngine.from_yaml(str(yaml_path))
        sim_step_limit = (
            int(args.steps)
            if args.steps is not None
            else int(engine.task.termination.max_steps)
        )

    cfg = load_default()
    if args.client:
        base = cfg.get("service")
        if base is None:
            base = ServiceConfig()
        tcp_port = (
            int(args.unity_port)
            if args.unity_port is not None
            else int(getattr(base, "port", 8888))
        )
        if args.mesh_port is not None:
            mesh_http = int(args.mesh_port)
        elif args.unity_port is not None:
            mesh_http = int(args.unity_port) + 200
        else:
            mesh_http = getattr(base, "mesh_http_port", 8080)
        service = ServiceConfig(
            host=str(getattr(base, "host", "127.0.0.1")),
            port=tcp_port,
            mesh_http_port=mesh_http,
            mesh_url_host=getattr(base, "mesh_url_host", None),
        )
    else:
        service = None
    device = Device.CPU if (args.cpu or not args.gpu) else Device.GPU

    sim = Unisis(
        backend=str(args.backend),
        service=service,
        device=device,
    )
    sim.initialize()
    if args.client and service:
        sim.start_sync()

    if args.scene_only:
        if args.no_record is False:
            print("[validation_runner] --scene-only: forcing --no-record (no task).")
        args.no_record = True

        entities, tactile_aliases = materialize_scene(
            sim,
            scene_only_spec,
            project_root=str(_PROJECT_ROOT),
            bundle_path=yaml_path,
            show_viewer=bool(args.vis),
            enable_unity_sync=bool(args.client),
            tactile_fallback=not bool(args.strict_tactile),
            log_timing=bool(
                args.scene_load_timing and args.scene_load_include_build
            ),
        )
        if tactile_aliases:
            print(
                "[validation_runner] tactile sensors created:",
                sorted(tactile_aliases.keys()),
            )
        else:
            print("[validation_runner] tactile sensors not created (left/right missing).")
    else:
        # For visual debugging: enable tactile debug drawing for Genesis scenes when -v is on.
        if args.vis and engine.scene is not None:
            for sensor in engine.scene.raw.get("sensors", []):
                tactile_cfg = sensor.get("config", {})
                if (
                    isinstance(tactile_cfg, dict)
                    and tactile_cfg.get("type") == "tactile"
                ):
                    tactile_cfg["draw_debug"] = True

        entities, tactile_aliases = engine.materialize_scene(
            sim,
            project_root=str(_PROJECT_ROOT),
            show_viewer=bool(args.vis),
            enable_unity_sync=bool(args.client),
            tactile_fallback=not bool(args.strict_tactile),
            log_timing=bool(
                args.scene_load_timing and args.scene_load_include_build
            ),
        )
        if tactile_aliases:
            print(
                "[validation_runner] tactile sensors created:",
                sorted(tactile_aliases.keys()),
            )
        else:
            print("[validation_runner] tactile sensors not created (left/right missing).")

    # Optional quit key (ESC) if viewer exists.
    scene = sim.get_scene()
    is_running = True

    def stop():
        nonlocal is_running
        is_running = False

    if (
        args.vis
        and scene is not None
        and hasattr(scene, "viewer")
        and scene.viewer is not None
    ):
        try:
            from genesis.vis.keybindings import Key, KeyAction, Keybind

            scene.viewer.register_keybinds(
                Keybind("quit", Key.ESCAPE, KeyAction.PRESS, callback=stop),
            )
            print("[validation_runner] Press ESC to quit early.")
        except Exception:
            # Non-Genesis backends may not expose Genesis keybindings.
            pass

    output_root = _PROJECT_ROOT / "output"
    traj_dir = output_root / "trajectories"
    eval_dir = output_root / "validation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    tracked_id = None
    extra_fields_fn = _maybe_extra_gripper_width(entities)
    if not args.scene_only:
        tracked_id = getattr(engine.task, "tracked_entity_id", None) or None

        if not args.no_record:
            bindings = []
            if tracked_id is not None:
                bindings = [
                    TrajectoryEntityBinding(entity_id=str(tracked_id), key="object_pos")
                ]

            sim.enable_trajectory_recording(
                TrajectoryConfig(
                    entities=bindings,
                    tactile={
                        k: tactile_aliases[k]
                        for k in ("left", "right")
                        if k in tactile_aliases
                    },
                    output_dir=str(traj_dir),
                    filename_prefix=f"runner_{Path(yaml_path).stem}",
                    every_n_steps=1,
                    include_raw_tactile=bool(tactile_aliases),
                    clear_on_reset=True,
                    extra_fields_fn=extra_fields_fn,
                    tracked_entity_id=str(tracked_id)
                    if tracked_id is not None
                    else None,
                )
            )

    steps_done = 0
    try:
        while is_running and steps_done < sim_step_limit:
            sim.step()
            steps_done += 1
    except KeyboardInterrupt:
        pass
    finally:
        if args.scene_only:
            payload = {
                "yaml": str(yaml_path),
                "backend": str(args.backend),
                "device": str(device),
                "steps_ran": int(steps_done),
                "scene_only": True,
            }
            ts = int(time.time())
            eval_path = eval_dir / f"runner_{Path(yaml_path).stem}_scene_{ts}.json"
            with open(eval_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)
            print("[validation_runner] scene-only run saved:", str(eval_path))
        else:
            steps = (
                sim.get_trajectory_steps()
                if not args.no_record
                else sim.get_trajectory_steps()
            )
            result = engine.evaluate_trajectory(steps)
            ts = int(time.time())
            eval_path = eval_dir / f"runner_{Path(yaml_path).stem}_eval_{ts}.json"

            meta_path = None
            if steps and not args.no_record:
                try:
                    meta_path = sim.save_trajectory()
                except Exception:
                    meta_path = None

            payload = {
                "task": engine.task.name,
                "yaml": str(yaml_path),
                "backend": str(args.backend),
                "device": str(device),
                "steps_ran": int(steps_done),
                "steps_recorded": int(len(steps) if steps else 0),
                "success": bool(result.success),
                "safe": bool(not result.unsafe),
                "warnings": result.warnings,
                "termination_reason": result.termination_reason,
                "termination_step": result.termination_step,
                "reached_stages": result.reached_stages,
                "trajectory_meta_path": meta_path,
            }
            with open(eval_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)
            print("[validation_runner] eval saved:", str(eval_path))
            if meta_path:
                print("[validation_runner] trajectory saved:", meta_path)

            if not args.no_record:
                sim.disable_trajectory_recording()
        sim.close_scene()
        if args.client:
            sim.stop_sync()


if __name__ == "__main__":
    main()
