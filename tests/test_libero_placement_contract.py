"""Cross-task placement validation shares one parser without simulator imports."""

import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

import yaml

from examples.policies.libero_contract import validate_scene_contract
from unisis.workflows.tasks.libero_bddl import parse_bddl_text

ROOT = Path(__file__).resolve().parents[1]


def write_scene(directory, *, target="milk_1", receiver="basket_1_inner"):
    """A real BDDL/rigid-MJCF scene, with deliberately overlapping entity names."""
    goal = f"(In {target} {receiver}_contain_region)"
    bddl = directory / "task.bddl"
    bddl.write_text(f"""(define (problem test_placement)
  (:domain robosuite)
  (:language place the object in the receiver)
  (:regions
    (contain_region
      (:target {receiver})
    )
  )
  (:fixtures
    floor - floor
  )
  (:objects
    {target} - milk
    {receiver} basket_1 - basket
  )
  (:obj_of_interest
    {target}
  )
  (:goal
    {goal}
  )
)
""")
    object_file = directory / "object.xml"
    object_file.write_text(
        '<mujoco><worldbody><body name="object"><freejoint/>'
        '<geom type="box" size=".02 .02 .04"/></body></worldbody></mujoco>'
    )
    receiver_file = directory / "receiver.xml"
    receiver_file.write_text(
        '<mujoco><worldbody><body name="root"><freejoint/>'
        '<body name="object" pos=".01 .02 .03" quat=".9238795 0 0 .3826834">'
        '<geom type="box" size=".1 .1 .05"/>'
        '<site name="contain_region" type="box" size=".08 .08 .04"/>'
        '</body></body></worldbody></mujoco>'
    )
    scene = directory / "scene.yaml"
    scene.write_text(yaml.safe_dump({
        "metadata": {
            "language": "place the object in the receiver", "goal": goal,
            "source_bddl": str(bddl),
            "native_reference": {"suite": "libero_object", "task_id": 7, "seed": 0, "initial_state_index": 2},
        },
        "entities": [
            {"id": target, "type": "mjcf", "file": str(object_file)},
            {"id": receiver, "type": "mjcf", "file": str(receiver_file)},
        ],
    }))
    return scene


class LiberoPlacementContractTests(unittest.TestCase):
    def test_targets_and_receivers_come_from_declared_bddl_regions(self):
        for target, receiver in (("milk_1", "basket_1_inner"), ("cream_cheese_1", "tray_4")):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as tmp:
                scene = write_scene(Path(tmp), target=target, receiver=receiver)
                placement = validate_scene_contract(scene)
                self.assertEqual(placement.target_object, target)
                self.assertEqual(placement.receiver, receiver)
                self.assertEqual(placement.site, "contain_region")
                self.assertEqual(placement.region, f"{receiver}_contain_region")
                self.assertEqual(placement.native_reference["task_id"], 7)
                self.assertEqual(placement.bddl_path, str((Path(tmp) / "task.bddl").resolve()))

    def test_only_one_positive_in_goal_is_accepted(self):
        atom = "(In milk_1 basket_1_inner_contain_region)"
        for goal in (
            f"(Not {atom})", f"(Or {atom})", f"(And {atom} {atom})",
            "(On milk_1 basket_1_inner_contain_region)",
        ):
            with self.subTest(goal=goal), tempfile.TemporaryDirectory() as tmp:
                scene = write_scene(Path(tmp))
                bddl = Path(tmp) / "task.bddl"
                bddl.write_text(bddl.read_text().replace(atom, goal))
                with self.assertRaises(ValueError):
                    validate_scene_contract(scene)

    def test_absent_region_cannot_be_guessed_from_entity_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene = write_scene(Path(tmp))
            bddl = Path(tmp) / "task.bddl"
            bddl.write_text(bddl.read_text().replace("(contain_region\n", "(different_region\n"))
            with self.assertRaisesRegex(ValueError, "explicitly name"):
                validate_scene_contract(scene)

    def test_declared_metadata_goal_must_match_authoritative_goal(self):
        for goal in (None, "", "(In basket_1 milk_1_contain_region)"):
            with self.subTest(goal=goal), tempfile.TemporaryDirectory() as tmp:
                scene = write_scene(Path(tmp))
                data = yaml.safe_load(scene.read_text())
                data["metadata"]["goal"] = goal
                scene.write_text(yaml.safe_dump(data))
                with self.assertRaisesRegex(ValueError, "metadata.goal"):
                    validate_scene_contract(scene)

    def test_articulated_and_deformable_assets_are_rejected(self):
        for file_name, tag in (
            ("object.xml", '<joint type="hinge"/>'),
            ("receiver.xml", '<joint type="slide"/>'),
            ("object.xml", '<flexcomp name="cloth"/>'),
        ):
            with self.subTest(file_name=file_name, tag=tag), tempfile.TemporaryDirectory() as tmp:
                scene = write_scene(Path(tmp))
                asset = Path(tmp) / file_name
                asset.write_text(asset.read_text().replace("</body>", f"<body>{tag}</body></body>", 1))
                with self.assertRaisesRegex(ValueError, "articulated|supported rigid"):
                    validate_scene_contract(scene)

    def test_fixed_target_and_missing_or_nonbox_receiver_site_are_rejected(self):
        for case in ("fixed", "missing", "sphere"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                scene = write_scene(Path(tmp))
                if case == "fixed":
                    data = yaml.safe_load(scene.read_text())
                    data["entities"][0]["fixed"] = True
                    scene.write_text(yaml.safe_dump(data))
                else:
                    asset = Path(tmp) / "receiver.xml"
                    tree = ET.parse(asset)
                    site = tree.find(".//site")
                    site.set("name" if case == "missing" else "type", "other" if case == "missing" else "sphere")
                    tree.write(asset)
                with self.assertRaises(ValueError):
                    validate_scene_contract(scene)

    def test_old_and_new_parser_paths_share_the_same_implementation(self):
        from unisis.synthesis.libero_goal_checker import bddl as old_bddl
        from unisis.synthesis.libero_goal_checker import goal as old_goal
        from unisis.workflows.tasks.libero_bddl import bddl, goal

        self.assertIs(old_bddl.parse_bddl_text, bddl.parse_bddl_text)
        self.assertIs(old_bddl.LiberoBddlProblem, bddl.LiberoBddlProblem)
        self.assertIs(old_goal.parse_goal_expression, goal.parse_goal_expression)
        self.assertIs(old_goal.GoalPredicate, goal.GoalPredicate)
        with tempfile.TemporaryDirectory() as tmp:
            write_scene(Path(tmp))
            source = (Path(tmp) / "task.bddl").read_text()
            self.assertEqual(old_bddl.parse_bddl_text(source), parse_bddl_text(source))

    def test_native_runner_and_contract_import_without_simulation_dependencies(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene = write_scene(Path(tmp))
            script = textwrap.dedent("""
                import importlib.abc
                import sys
                class NoSimulation(importlib.abc.MetaPathFinder):
                    def find_spec(self, fullname, path=None, target=None):
                        if fullname.split('.')[0] in {'genesis', 'newton'} or fullname.startswith(('unisis.synthesis', 'unisis.engine', 'unisis.simulator')):
                            raise AssertionError('Simulation dependency imported: ' + fullname)
                sys.meta_path.insert(0, NoSimulation())
                from examples.policies import pi05_libero_batch
                from examples.policies.libero_contract import validate_scene_contract
                from unisis.workflows.tasks.libero_bddl import parse_bddl_text
                assert validate_scene_contract(sys.argv[1]).target_object == 'milk_1'
                assert callable(pi05_libero_batch.parse_args)
            """)
            result = subprocess.run(
                [sys.executable, "-c", script, str(scene)], cwd=ROOT,
                capture_output=True, text=True, timeout=30,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
