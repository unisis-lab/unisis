"""Batch evaluation preserves failures, output isolation, and worker ownership."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import yaml

from examples.policies import pi05_batch
from examples.policies.pi05_genesis import (
    SCENE,
    PolicyEpisodeIncomplete,
    parse_args,
    run_episode,
    validate_scene_contract,
)

_HAS_LIBERO_BDDL = (
    Path(__file__).resolve().parents[1]
    / "assets/libero/bddl_files/libero_object/pick_up_the_alphabet_soup_and_place_it_in_the_basket.bddl"
).is_file()


@unittest.skipUnless(_HAS_LIBERO_BDDL, "requires assets submodule LIBERO BDDL files")
class PI05BatchTests(unittest.TestCase):
    def batch_args(self, output, *extra):
        return pi05_batch.parse_args([
            "--scenes", str(SCENE), "--output", str(output), *extra,
        ])

    def test_simulation_seed_is_forwarded_independently_of_policy_seed(self):
        for simulation_seed in (None, 0, 2**32 - 1):
            with self.subTest(simulation_seed=simulation_seed), tempfile.TemporaryDirectory() as tmp:
                extra = [] if simulation_seed is None else ["--simulation-seed", str(simulation_seed)]
                args = self.batch_args(tmp, *extra)
                with (
                    patch("unisis.workflows.policies.load_policy", return_value=Mock()),
                    patch.object(pi05_batch, "run_episode", return_value={"success": True, "steps": 1}) as episode,
                ):
                    outcomes = pi05_batch.run_batch(args)
                self.assertEqual([call.args[0].seed for call in episode.call_args_list], [0, 1, 2])
                self.assertEqual([call.args[0].simulation_seed for call in episode.call_args_list], [simulation_seed] * 3)
                expected = [0, 1, 2] if simulation_seed is None else [simulation_seed] * 3
                self.assertEqual([item["simulation_seed"] for item in outcomes], expected)
                self.assertEqual([item["policy_seed"] for item in outcomes], [0, 1, 2])

    def test_simulation_seed_requires_uint32(self):
        for value in (-1, 2**32):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as tmp:
                with patch("sys.stderr", new=io.StringIO()), self.assertRaises(SystemExit):
                    parse_args(["--simulation-seed", str(value)])
                with patch("sys.stderr", new=io.StringIO()), self.assertRaises(SystemExit):
                    self.batch_args(tmp, "--simulation-seed", str(value))

    def test_environment_seed_defaults_to_policy_seed_but_explicit_zero_is_preserved(self):
        for override, expected in ((None, 2), (0, 0)):
            with self.subTest(override=override), tempfile.TemporaryDirectory() as tmp:
                argv = ["--check-scene", "--output", tmp, "--seed", "2"]
                if override is not None:
                    argv += ["--simulation-seed", str(override)]
                with (
                    patch("examples.synthesis.eval.eval_common.build_policy_eval_env", side_effect=RuntimeError("boundary")) as build,
                    self.assertRaisesRegex(RuntimeError, "boundary"),
                ):
                    run_episode(parse_args(argv, backend="newton"))
                self.assertEqual(build.call_args.kwargs["seed"], expected)

    def test_newton_lighting_is_forwarded_to_every_batch_episode(self):
        for option in (None, "directional", "ambient"):
            with self.subTest(option=option), tempfile.TemporaryDirectory() as tmp:
                extra = [] if option is None else ["--newton-lighting", option]
                args = self.batch_args(tmp, *extra)
                report = {"success": True, "steps": 1}
                with (
                    patch("unisis.workflows.policies.load_policy", return_value=Mock()),
                    patch.object(pi05_batch, "run_episode", return_value=report) as episode,
                ):
                    pi05_batch.run_batch(args)
                self.assertEqual(len(episode.call_args_list), 3)
                for call in episode.call_args_list:
                    self.assertEqual(call.args[0].backend, "newton")
                    self.assertEqual(call.args[0].newton_lighting, option or "ambient")

    def test_genesis_rejects_newton_lighting_options(self):
        for option in ("directional", "ambient"):
            with self.subTest(option=option), tempfile.TemporaryDirectory() as tmp:
                with patch("sys.stderr", new=io.StringIO()), self.assertRaises(SystemExit):
                    parse_args(["--newton-lighting", option], backend="genesis")
                with patch("sys.stderr", new=io.StringIO()), self.assertRaises(SystemExit):
                    self.batch_args(tmp, "--backend", "genesis", "--newton-lighting", option)

    def test_episode_lighting_override_reaches_environment_before_model_loading(self):
        for backend, option, expected in (
            ("newton", None, None),
            ("newton", "directional", {"light_direction": (0.0, -0.15, -1.0)}),
            ("newton", "ambient", None),
            ("genesis", None, None),
        ):
            with self.subTest(backend=backend, option=option), tempfile.TemporaryDirectory() as tmp:
                argv = ["--check-scene", "--output", tmp]
                if option is not None:
                    argv += ["--newton-lighting", option]
                args = parse_args(argv, backend=backend)
                # Stop at the physics construction boundary; exercise the real
                # episode/parser routing without allocating a simulator or model.
                failure = RuntimeError("stop before physics construction")
                with (
                    patch("unisis.workflows.policies.load_policy") as load,
                    patch("examples.synthesis.eval.eval_common.build_policy_eval_env", side_effect=failure) as build,
                    self.assertRaises(RuntimeError) as caught,
                ):
                    run_episode(args)
                self.assertIs(caught.exception, failure)
                self.assertEqual(build.call_args.kwargs["backend"], backend)
                self.assertEqual(build.call_args.kwargs["camera_options"], expected)
                load.assert_not_called()

    def test_timeout_is_retained_and_worker_is_reused_then_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy = Mock()
            args = self.batch_args(tmp)
            seen = []

            def episode(config, *, policy):
                seen.append((config.seed, config.output, policy))
                report = {"backend": "newton", "success": config.seed != 1,
                          "steps": 280 if config.seed == 1 else 123,
                          "native_reference": {"suite": "libero_object", "task_id": 4, "initial_state_index": 7}}
                if not report["success"]:
                    raise PolicyEpisodeIncomplete(report)
                return report

            with (
                patch("unisis.workflows.policies.load_policy", return_value=policy) as load,
                patch.object(pi05_batch, "run_episode", side_effect=episode),
            ):
                results = pi05_batch.run_batch(args)
            load.assert_called_once()
            policy.close.assert_called_once()
            self.assertEqual([r["success"] for r in results], [True, False, True])
            self.assertEqual([r["seed"] for r in results], [0, 1, 2])
            self.assertEqual([r["initial_state_index"] for r in results], [7] * 3)
            self.assertEqual([r["suite"] for r in results], ["libero_object"] * 3)
            self.assertEqual([r["task_id"] for r in results], [4] * 3)
            self.assertEqual(len({output for _, output, _ in seen}), 3)
            self.assertTrue(all(worker is policy for _, _, worker in seen))

    def test_runtime_error_stops_without_replaying_and_closes_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy = Mock()
            with (
                patch("unisis.workflows.policies.load_policy", return_value=policy),
                patch.object(pi05_batch, "run_episode", side_effect=RuntimeError("capacity exceeded")) as episode,
                self.assertRaisesRegex(RuntimeError, "capacity exceeded"),
            ):
                pi05_batch.run_batch(self.batch_args(tmp))
            episode.assert_called_once()
            policy.close.assert_called_once()

    def test_existing_episode_artifacts_are_rejected_before_model_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            old = output / SCENE.stem / "seed-2" / "report.json"
            old.parent.mkdir(parents=True)
            old.write_text('{"success":true}')
            with (
                patch("unisis.workflows.policies.load_policy") as load,
                patch.object(pi05_batch, "run_episode") as episode,
                self.assertRaises(FileExistsError),
            ):
                pi05_batch.run_batch(self.batch_args(output))
            load.assert_not_called()
            episode.assert_not_called()
            self.assertEqual(json.loads(old.read_text()), {"success": True})
            with (
                patch("unisis.workflows.policies.load_policy") as load,
                self.assertRaises(FileExistsError),
            ):
                run_episode(parse_args(["--output", str(old.parent)]))
            load.assert_not_called()
            self.assertEqual(json.loads(old.read_text()), {"success": True})

    def test_genesis_batch_does_not_destroy_a_foreign_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            genesis = SimpleNamespace(_initialized=True, destroy=Mock())
            with (
                patch.dict("sys.modules", {"genesis": genesis}),
                patch("unisis.workflows.policies.load_policy") as load,
                self.assertRaisesRegex(RuntimeError, "fresh process"),
            ):
                pi05_batch.run_batch(self.batch_args(tmp, "--backend", "genesis"))
            load.assert_not_called()
            genesis.destroy.assert_not_called()

    def test_other_goal_with_the_same_distractors_is_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            scene = yaml.safe_load(SCENE.read_text())
            scene["metadata"]["goal"] = "(And (In cream_cheese_1 basket_1_contain_region))"
            path = Path(tmp) / "wrong-goal.yaml"
            path.write_text(yaml.safe_dump(scene))
            args = pi05_batch.parse_args([
                "--scenes", str(path), "--output", str(Path(tmp) / "episodes"),
            ])
            with (
                patch("unisis.workflows.policies.load_policy") as load,
                self.assertRaisesRegex(ValueError, "metadata.goal differs"),
            ):
                pi05_batch.run_batch(args)
            load.assert_not_called()

    def test_full_metadata_goal_rejects_hidden_operators_and_extra_predicates(self):
        atom = "(In alphabet_soup_1 basket_1_contain_region)"
        for goal in (
            f"(Not {atom})",
            f"(Or {atom})",
            f"(And {atom} (Unsupported alphabet_soup_1))",
            f"(And {atom}) trailing",
        ):
            with self.subTest(goal=goal), tempfile.TemporaryDirectory() as tmp:
                scene = yaml.safe_load(SCENE.read_text())
                scene["metadata"]["goal"] = goal
                path = Path(tmp) / "invalid-goal.yaml"
                path.write_text(yaml.safe_dump(scene))
                args = pi05_batch.parse_args([
                    "--scenes", str(path), "--output", str(Path(tmp) / "episodes"),
                ])
                with (
                    patch("unisis.workflows.policies.load_policy") as load,
                    self.assertRaisesRegex(ValueError, "metadata.goal"),
                ):
                    pi05_batch.run_batch(args)
                load.assert_not_called()

    def test_authoritative_bddl_is_checked_even_when_metadata_claims_expected_goal(self):
        from unisis.synthesis.libero_goal_checker import problem_from_scene_yaml

        source = problem_from_scene_yaml(SCENE).path.read_text()
        original = "(And (In alphabet_soup_1 basket_1_contain_region))"
        self.assertIn(original, source)
        for actual in (
            "(And (In cream_cheese_1 basket_1_contain_region))",
            "(Not (In alphabet_soup_1 basket_1_contain_region))",
            "(And (In alphabet_soup_1 basket_1_contain_region) (Unsupported basket_1))",
        ):
            with self.subTest(goal=actual), tempfile.TemporaryDirectory() as tmp:
                bddl = Path(tmp) / "different.bddl"
                bddl.write_text(source.replace(original, actual))
                scene = yaml.safe_load(SCENE.read_text())
                scene["metadata"]["source_bddl"] = str(bddl)
                path = Path(tmp) / "mismatched-goal.yaml"
                path.write_text(yaml.safe_dump(scene))
                args = pi05_batch.parse_args([
                    "--scenes", str(path), "--output", str(Path(tmp) / "episodes"),
                ])
                with (
                    patch("unisis.workflows.policies.load_policy") as load,
                    self.assertRaises(ValueError),
                ):
                    pi05_batch.run_batch(args)
                load.assert_not_called()

    def test_optional_metadata_goal_accepts_only_native_positive_goal(self):
        from examples.synthesis.libero.libero_common import load_libero_scene_spec

        for goal in (None, "(In alphabet_soup_1 basket_1_contain_region)"):
            with self.subTest(goal=goal), tempfile.TemporaryDirectory() as tmp:
                scene = yaml.safe_load(SCENE.read_text())
                for entity in scene["entities"]:
                    if "file" in entity:
                        entity["file"] = str((SCENE.parent / entity["file"]).resolve())
                if goal is None:
                    del scene["metadata"]["goal"]
                else:
                    scene["metadata"]["goal"] = goal
                path = Path(tmp) / "valid-goal.yaml"
                path.write_text(yaml.safe_dump(scene))
                validate_scene_contract(load_libero_scene_spec(path))


if __name__ == "__main__":
    unittest.main()
