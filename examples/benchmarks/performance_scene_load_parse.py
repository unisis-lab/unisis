"""Time one scene YAML read, configuration parse, or both, before Genesis creation."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_scene(text: str, path: Path, env) -> dict:
    """Prepare configurations using the same helpers as UnisisBaseEnv's YAML loader.

    No entities are registered and no Genesis initialization, creation or build
    occurs here. MJCF/mesh file contents remain for the backend to load later.
    """
    import yaml

    doc = yaml.safe_load(text)
    if not isinstance(doc, dict):
        raise ValueError("YAML root must be a mapping.")
    scene = doc.get("scene", doc)
    if not isinstance(scene, dict):
        raise ValueError("scene must be a mapping.")
    raw = dict(scene)
    for key in ("offset", "sim_options", "rigid_options"):
        if raw.get(key) is None and doc.get(key) is not None:
            raw[key] = doc[key]
    entities = raw.get("entities", [])
    if not isinstance(entities, list):
        raise ValueError("entities must be a list.")
    configs = []
    for entity in entities:
        if not isinstance(entity, dict):
            raise ValueError("Each entity must be a mapping.")
        resolved = env._resolve_scene_entity_config(
            entity, bundle_dir=path.parent, project_root=raw.get("project_root")
        )
        config = env._strip_yaml_only_entity_fields(resolved)
        if resolved.get("robot", False):
            config.setdefault("fixed", True)
        configs.append(config)
    raw["entities"] = configs
    raw["sim_options"] = env._sim_options_config_from_yaml(raw)
    raw["rigid_options"] = env._rigid_options_config_from_yaml(raw)
    raw["camera"] = env._camera_config_from_yaml(raw)
    create_kwargs = dict(raw.get("create_scene") or {})
    create_kwargs.pop("auto_build", None)
    create_kwargs.pop("show_viewer", None)
    raw["create_scene"] = env._merge_genesis_scene_option_kwargs(create_kwargs)
    return raw


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    for mode in ("load", "parse", "load_and_parse"):
        modes.add_argument(f"--{mode}", dest="mode", action="store_const", const=mode)
    parser.set_defaults(mode="load_and_parse")
    parser.add_argument(
        "--scene-yaml",
        type=Path,
        default=Path(__file__).with_name("performance_scene_franka_cube.yaml"),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "output/benchmarks"
    )
    args = parser.parse_args()
    path = args.scene_yaml.expanduser().resolve()
    if not path.is_file():
        parser.error(f"Scene YAML does not exist: {path}")

    # Imports and the configuration-only environment are outside the timed span.
    # Do not call env.initialize() or env.load_scene_from_yaml(): they start Genesis.
    env = None
    if args.mode != "load":
        from unisis.synthesis.utils import BaseEnvConfig, UnisisBaseEnv

        env = UnisisBaseEnv(BaseEnvConfig(enable_unity_sync=False))
    if args.mode == "parse":
        text = path.read_text(encoding="utf-8")

    result = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode,
        "scene_yaml": str(path),
        "runs": 1,
    }
    started = time.perf_counter()
    if args.mode != "parse":
        text = path.read_text(encoding="utf-8")
        loaded = time.perf_counter()
    else:
        loaded = started
    if args.mode != "load":
        scene = parse_scene(text, path, env)
        finished = time.perf_counter()
    else:
        finished = loaded
    elapsed = finished - started
    if args.mode != "load":
        result["entity_count"] = len(scene["entities"])
    result["limit_seconds"] = 5.0
    result["passed_5_seconds"] = elapsed <= 5.0
    if args.mode != "parse":
        result["load_time"] = loaded - started
    if args.mode != "load":
        result["parse_time"] = finished - loaded
    if args.mode == "load_and_parse":
        result["load_and_parse_time"] = elapsed
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"scene_{args.mode}_{time.time_ns()}.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Results: {output}")


if __name__ == "__main__":
    main()
