"""Scene exports use actual native task identity, language, BDDL and reset state."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import yaml

from examples.policies import export_libero_scene as exporter
from unisis.workflows.tasks.libero_bddl import problem_from_scene_yaml

ROOT = Path(__file__).resolve().parents[1]
NAMES = {0: "alphabet_soup", 1: "cream_cheese", 4: "ketchup", 7: "milk"}
_HAS_LIBERO_BDDL = (
    ROOT / "assets/libero/bddl_files/libero_object/pick_up_the_alphabet_soup_and_place_it_in_the_basket.bddl"
).is_file()


def fake_task(task_id=0, seed=7, initial_state_index=2):
    name = f"pick_up_the_{NAMES[task_id]}_and_place_it_in_the_basket"
    template = exporter.scene_template("libero_object", name)
    bddl = ROOT / "assets/libero/bddl_files/libero_object" / f"{name}.bddl"
    objects = yaml.safe_load(template.read_text())["metadata"]["object_ids"]
    descriptor = {
        "provider": "libero", "suite": "libero_object", "task_id": task_id, "task": name,
        "language": f"pick up the {NAMES[task_id].replace('_', ' ')} and place it in the basket",
        "seed": seed, "initial_state_index": initial_state_index,
        "initial_state_sha256": "native-init-hash", "reset_state_sha256": "native-reset-hash",
        "versions": {"mujoco": "native-version"},
        "assets": {"bddl_sha256": hashlib.sha256(bddl.read_bytes()).hexdigest()},
        "initial_state_count": 50,
    }
    data = SimpleNamespace(
        get_body_xpos=lambda name: np.array([.1, .2, .3]),
        get_body_xquat=lambda name: np.array([1., 0., 0., 0.]),
    )
    task = Mock()
    task.env = SimpleNamespace(task=name, _task_bddl_file=str(bddl), _env=SimpleNamespace(
        sim=SimpleNamespace(data=data), robots=[SimpleNamespace(_joint_positions=np.arange(7) / 10)],
        env=SimpleNamespace(objects_dict={key: SimpleNamespace(root_body=f"native_body_{key}") for key in objects}),
    ))
    task.descriptor.return_value = descriptor
    return task, descriptor, template


class LiberoSceneExportTests(unittest.TestCase):
    def test_default_arguments_preserve_baseline_destinations(self):
        args = exporter.parse_args([])
        self.assertEqual((args.suite, args.task_id, args.seed, args.initial_state_index), ("libero_object", 0, 0, 0))
        self.assertEqual(args.output, exporter.DEFAULT_OUTPUT)
        self.assertEqual(args.reference_output, Path("outputs/pi05-libero-reference"))
        with self.assertRaises(SystemExit):
            exporter.parse_args(["--task-id", "4"])

    @unittest.skipUnless(_HAS_LIBERO_BDDL, "requires assets submodule LIBERO BDDL files")
    def test_relocated_scene_uses_complete_native_descriptor_and_resolvable_assets(self):
        task, descriptor, template = fake_task()
        expected_assets = {
            entity["id"]: (template.parent / entity["file"]).resolve()
            for entity in yaml.safe_load(template.read_text())["entities"] if "file" in entity
        }
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "nested/scenes/state-2.yaml"
            reference = Path(directory) / "references/state-2"
            with patch.object(exporter, "LiberoTask", return_value=task) as factory:
                exporter.main([
                    "--seed", "7", "--initial-state-index", "2",
                    "--output", str(output), "--reference-output", str(reference),
                ])
            factory.assert_called_once_with(suite="libero_object", task_id=0)
            task.reset.assert_called_once_with(seed=7, initial_state_index=2)
            task.close.assert_called_once()
            scene = yaml.safe_load(output.read_text())
            self.assertIn("native seed 7 / initial state 2", output.read_text().splitlines()[0])
            self.assertEqual(scene["metadata"]["native_reference"], descriptor)
            self.assertEqual(scene["metadata"]["language"], descriptor["language"])
            self.assertEqual(json.loads((reference / "metadata.json").read_text()), descriptor)
            copied = (output.parent / scene["metadata"]["source_bddl"]).resolve()
            self.assertEqual(copied.read_bytes(), Path(task.env._task_bddl_file).read_bytes())
            self.assertEqual(hashlib.sha256(copied.read_bytes()).hexdigest(), descriptor["assets"]["bddl_sha256"])
            self.assertEqual(problem_from_scene_yaml(output).goal, scene["metadata"]["goal"])
            objects = set(scene["metadata"]["object_ids"])
            for entity in scene["entities"]:
                if "file" in entity:
                    self.assertFalse(Path(entity["file"]).is_absolute())
                    self.assertEqual((output.parent / entity["file"]).resolve(), expected_assets[entity["id"]])
                if entity["id"] in objects:
                    self.assertEqual(entity["position"], [.1, .2, .3])
                    self.assertEqual(entity["rotation"], [1., 0., 0., 0.])
                    self.assertEqual(scene["metadata"]["export_provenance"]["native_object_bodies"][entity["id"]], f"native_body_{entity['id']}")
                if entity.get("robot"):
                    self.assertEqual(entity["robot_adapter_kwargs"]["default_qpos"], [*list(np.arange(7) / 10), .04, .04])
            self.assertNotIn("sensors", scene)

    @unittest.skipUnless(_HAS_LIBERO_BDDL, "requires assets submodule LIBERO BDDL files")
    def test_selected_task_uses_native_name_language_and_goal_over_stale_template(self):
        task, descriptor, template = fake_task(task_id=4, seed=0, initial_state_index=0)
        with tempfile.TemporaryDirectory() as directory:
            template_root = Path(directory) / "templates"
            selected = template_root / "libero_object" / template.name
            selected.parent.mkdir(parents=True)
            scene = yaml.safe_load(template.read_text())
            scene["metadata"]["language"] = "stale template language"
            scene["metadata"]["goal"] = "(And (In alphabet_soup_1 basket_1_contain_region))"
            for entity in scene["entities"]:
                if "file" in entity:
                    entity["file"] = str((template.parent / entity["file"]).resolve())
            selected.write_text(yaml.safe_dump(scene))
            output, reference = Path(directory) / "ketchup.yaml", Path(directory) / "reference"
            with patch.object(exporter, "TEMPLATES_ROOT", template_root), patch.object(exporter, "LiberoTask", return_value=task) as factory:
                exporter.main(["--suite", "libero_object", "--task-id", "4", "--output", str(output), "--reference-output", str(reference)])
            factory.assert_called_once_with(suite="libero_object", task_id=4)
            actual = yaml.safe_load(output.read_text())["metadata"]
            self.assertEqual(actual["native_reference"], descriptor)
            self.assertEqual(actual["language"], descriptor["language"])
            self.assertEqual(problem_from_scene_yaml(output).goal_state[0].args, ("ketchup_1", "basket_1_contain_region"))
            self.assertIn("ketchup_1", actual["goal"])

    @unittest.skipUnless(_HAS_LIBERO_BDDL, "requires assets submodule LIBERO BDDL files")
    def test_native_index_failure_missing_template_and_bddl_change_write_nothing(self):
        for failure in ("index", "template", "bddl"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory:
                task, descriptor, _ = fake_task()
                if failure == "index":
                    task.reset.side_effect = ValueError("native initial-state index out of range")
                elif failure == "template":
                    task.env.task = "missing_native_task"
                else:
                    descriptor["assets"]["bddl_sha256"] = "changed"
                output, reference = Path(directory) / "scene.yaml", Path(directory) / "reference"
                with patch.object(exporter, "LiberoTask", return_value=task):
                    with self.assertRaises((ValueError, FileNotFoundError)):
                        exporter.main(["--initial-state-index", "9999", "--output", str(output), "--reference-output", str(reference)])
                task.close.assert_called_once()
                self.assertFalse(output.exists())
                self.assertFalse(reference.exists())


if __name__ == "__main__":
    unittest.main()
