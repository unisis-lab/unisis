"""Export a native LIBERO task's reset poses using its matching scene template.

Run with profiles/libero. Upstream may download scene assets on first use.
This exports initial conditions only; it does not generate robot actions.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import yaml

from unisis.workflows.tasks.libero import LiberoTask

DEFAULT_OUTPUT = Path(__file__).resolve().parent / "scenes/libero_object_0.yaml"
DEFAULT_REFERENCE_OUTPUT = Path("outputs/pi05-libero-reference")
TEMPLATES_ROOT = Path(__file__).resolve().parents[1] / "synthesis/scene_yaml/libero"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", default="libero_object")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--initial-state-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Exported scene YAML")
    parser.add_argument(
        "--reference-output", type=Path, default=DEFAULT_REFERENCE_OUTPUT,
        help="Directory for the native reset descriptor (metadata.json)",
    )
    args = parser.parse_args(argv)
    if (args.suite, args.task_id) != ("libero_object", 0) and (
        args.output == DEFAULT_OUTPUT or args.reference_output == DEFAULT_REFERENCE_OUTPUT
    ):
        parser.error("Non-default tasks require explicit --output and --reference-output to preserve object-0 evidence")
    return args


def scene_template(suite, task_name):
    """Use the actual native task name, never assume numeric ordering is stable."""
    if not all(isinstance(value, str) and value and Path(value).name == value for value in (suite, task_name)):
        raise ValueError("Native suite/task names must be plain path components")
    template = TEMPLATES_ROOT / suite / f"{task_name}.yaml"
    if not template.is_file():
        raise FileNotFoundError(f"No simulation scene template for native task {suite}/{task_name}: {template}")
    return template


def main(argv=None):
    args = parse_args(argv)
    output = args.output.expanduser().resolve()
    reference = args.reference_output.expanduser().resolve()
    task = LiberoTask(suite=args.suite, task_id=args.task_id)
    try:
        from examples.policies.convert_libero_assets import validate_visual_asset
        from unisis.workflows.tasks.libero_bddl import load_bddl_problem

        template = scene_template(args.suite, task.env.task)
        scene = yaml.safe_load(template.read_text())
        # LiberoTask validates the index against the native suite's real states.
        task.reset(seed=args.seed, initial_state_index=args.initial_state_index)
        native = task.env._env
        sim = native.sim
        descriptor = task.descriptor()
        native_bddl = Path(task.env._task_bddl_file).resolve()
        bddl_bytes = native_bddl.read_bytes()
        bddl_hash = hashlib.sha256(bddl_bytes).hexdigest()
        if bddl_hash != descriptor["assets"]["bddl_sha256"]:
            raise ValueError("Native BDDL changed since the task descriptor was created")
        problem = load_bddl_problem(native_bddl)
        object_ids = set(problem.objects)
        if object_ids != set(scene["metadata"]["object_ids"]):
            raise ValueError("Scene template object IDs differ from the actual native BDDL")
        if set(problem.fixtures) != set(scene["metadata"]["fixture_ids"]):
            raise ValueError("Scene template fixture IDs differ from the actual native BDDL")
        entity_ids = {entity["id"] for entity in scene["entities"]}
        if not object_ids.issubset(entity_ids):
            raise ValueError("Scene template is missing native objects")
        entity_xml, body_mapping = {}, {}
        for entity in scene["entities"]:
            if "file" in entity:
                asset = (template.parent / entity["file"]).resolve()
                validate_visual_asset(asset)
                entity["file"] = os.path.relpath(asset, output.parent)
                entity_xml[entity["id"]] = {
                    "path": str(asset), "sha256": hashlib.sha256(asset.read_bytes()).hexdigest(),
                }
            if entity["id"] in object_ids:
                body = native.env.objects_dict[entity["id"]].root_body
                body_mapping[entity["id"]] = body
                entity["position"] = sim.data.get_body_xpos(body).tolist()
                entity["rotation"] = sim.data.get_body_xquat(body).tolist()
            if entity.get("robot"):
                entity["robot_adapter_kwargs"]["default_qpos"] = [
                    *task.env._env.robots[0]._joint_positions.tolist(),
                    0.04,
                    0.04,
                ]
        scene.pop("sensors", None)
        exported_bddl = reference / native_bddl.name
        scene["metadata"]["source_bddl"] = os.path.relpath(exported_bddl, output.parent)
        scene["metadata"]["language"] = descriptor["language"]
        scene["metadata"]["goal"] = problem.goal
        scene["metadata"]["native_reference"] = descriptor
        scene["metadata"]["export_provenance"] = {
            "template": str(template),
            "template_sha256": hashlib.sha256(template.read_bytes()).hexdigest(),
            "native_bddl": str(native_bddl),
            "bddl_sha256": bddl_hash,
            "native_object_bodies": body_mapping,
            "entity_xml_scope": "explicit top-level entity XML only; excludes robot presets, includes, meshes and textures",
            "entity_xml": entity_xml,
        }
        reference.mkdir(parents=True, exist_ok=True)
        exported_bddl.write_bytes(bddl_bytes)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            "# Generated by examples.policies.export_libero_scene; "
            f"native seed {descriptor['seed']} / initial state {descriptor['initial_state_index']}; "
            f"{descriptor['suite']} task {descriptor['task_id']}.\n"
            + yaml.safe_dump(scene, sort_keys=False)
        )
        (reference / "metadata.json").write_text(
            json.dumps(descriptor, indent=2) + "\n"
        )
        print(f"Exported native reset poses: {output}")
    finally:
        task.close()


if __name__ == "__main__":
    main()
