"""Standalone debug script for agent multi-view capture MVP."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import yaml

from unisis.engine.config import Device
from unisis.synthesis.agent.vision import (
    VisionCaptureRequest,
    build_hybrid_view_specs,
    capture_views,
    write_manifest_json,
)
from unisis.synthesis.utils import BaseEnvConfig, UnisisBaseEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Debug multi-view image capture without running the Agent loop."
    )
    parser.add_argument("--scene-yaml", required=True, help="Scene YAML path.")
    parser.add_argument(
        "--task",
        default="",
        help="Optional task text for manifest metadata.",
    )
    parser.add_argument(
        "--source-object",
        default="",
        help="Optional source object id for relative views.",
    )
    parser.add_argument(
        "--target-object",
        default="",
        help="Optional target object/container id for relative views.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/agent_vision_debug"),
        help="Output root directory for images and manifest.",
    )
    parser.add_argument("--cpu", action="store_true", help="Use CPU backend.")
    parser.add_argument("-v", "--vis", action="store_true", help="Show Genesis viewer.")
    parser.add_argument("--seed", type=int, default=None, help="Genesis random seed.")
    return parser.parse_args()


def resolve_scene_yaml_path(scene_yaml: str) -> Path:
    path = Path(scene_yaml).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Scene YAML not found: {scene_yaml}")
    return path


def resolve_task_text(task: str | None, scene_yaml_path: Path) -> str:
    if task is not None and task.strip():
        return task
    with open(scene_yaml_path, "r", encoding="utf-8") as f:
        scene_doc = yaml.safe_load(f) or {}
    candidates = [
        scene_doc.get("task"),
        scene_doc.get("task_text"),
        scene_doc.get("language"),
    ]
    metadata = scene_doc.get("metadata")
    if isinstance(metadata, dict):
        candidates.extend(
            [metadata.get("task"), metadata.get("task_text"), metadata.get("language")]
        )
    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip():
            return candidate
    return ""


def main() -> None:
    args = parse_args()
    scene_path = resolve_scene_yaml_path(args.scene_yaml)
    task_text = resolve_task_text(args.task, scene_path)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    env = UnisisBaseEnv(
        BaseEnvConfig(
            device=Device.CPU if args.cpu else Device.GPU,
            genesis_precision="32",
            genesis_init_kwargs={"seed": args.seed} if args.seed is not None else {},
            show_viewer=args.vis,
            enable_unity_sync=False,
            target_update_hz=50.0,
            reset_settle_steps=120,
            run_start_settle_steps=80,
            post_perturb_settle_steps=40,
        )
    )
    try:
        print(f"Scene: {scene_path}")
        print(f"Task:  {task_text or '(empty)'}")
        print(f"Seed:  {args.seed if args.seed is not None else '(default)'}")

        env.load_scene_from_yaml(scene_path)
        env.hard_reset_for_run()
        env.step(20)

        include_relative = bool(args.source_object or args.target_object)
        views = build_hybrid_view_specs(
            env,
            fixed_view_ids=["front", "top", "left", "right"],
            include_relative=include_relative,
            source_object=str(args.source_object or ""),
            target_object=str(args.target_object or ""),
            res=(640, 480),
        )
        fixed_views = [v for v in views if v.view_kind == "fixed"]
        if fixed_views:
            ctx = fixed_views[0].context
            print(
                "Fixed view center:",
                ctx.get("fixed_center_xyz"),
                "mode=",
                ctx.get("fixed_center_mode"),
            )
            print("Fixed view radius_m:", ctx.get("fixed_radius_m"))
        req = VisionCaptureRequest(
            run_id=run_id,
            phase="debug",
            output_dir=(args.output_dir / run_id / "debug").resolve(),
            task_text=task_text,
            scene_yaml=str(scene_path),
            source_object=str(args.source_object or ""),
            target_object=str(args.target_object or ""),
            views=views,
        )
        manifest = capture_views(env, req)
        manifest_path = write_manifest_json(manifest, req.output_dir / "manifest.json")
        ok_count = sum(1 for item in manifest.captures if item.ok)
        print(
            f"Capture done: {ok_count}/{len(manifest.captures)} ok, manifest={manifest_path}"
        )
        if manifest.errors:
            print(f"Capture errors: {manifest.errors}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
