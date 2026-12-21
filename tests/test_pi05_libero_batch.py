"""Native placement continuation, independent seeds, and worker ownership."""

import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from examples.policies import pi05_libero_batch as runner

SCENE = Path(__file__).resolve().parents[1] / "examples/policies/scenes/libero_object_0.yaml"
_HAS_LIBERO_BDDL = (
    Path(__file__).resolve().parents[1]
    / "assets/libero/bddl_files/libero_object/pick_up_the_alphabet_soup_and_place_it_in_the_basket.bddl"
).is_file()


class NativePlacementBatchTests(unittest.TestCase):
    def args(self, output, *extra):
        return runner.parse_args(["--scenes", str(SCENE), "--output", str(output), *extra])

    def fake_env(self, spec):
        env = Mock()
        env.task.contract = spec.contract
        env.descriptor = {"seed": 0, "initial_state_index": 0}
        env.native.robots = [SimpleNamespace(controller=object())]
        env.domain.model_timestep = .002
        env.domain.horizon = 1000
        env.domain.ignore_done = False
        env.observation = {"observation.state": np.zeros(8, dtype=np.float32)}
        env.object_position.return_value = np.array([0., 0., .1])

        def step(action):
            return {
                "benchmark_goal": True, "native_terminated": True,
                "native_truncated": False, "native_done": True,
                "object_position": [0, 0, .1], "gripper_opening_m": .08,
                "action": np.asarray(action).tolist(), "applied_action": np.asarray(action).tolist(),
            }

        env.step.side_effect = step
        return env

    @unittest.skipUnless(_HAS_LIBERO_BDDL, "requires assets submodule LIBERO BDDL files")
    def test_plan_separates_source_reset_seed_from_policy_noise_and_keeps_native_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.args(directory, "--seeds", "1", "2")
            plans = runner.plan_episodes(args)
            self.assertEqual([plan.policy_seed for plan in plans], [1, 2])
            self.assertEqual([plan.simulator_seed for plan in plans], [0, 0])
            self.assertEqual([plan.initial_state_index for plan in plans], [0, 0])
            self.assertEqual(plans[0].target.target_object, "alphabet_soup_1")
            spec = runner.native_policy_spec(args)
            self.assertEqual(spec.contract.control_mode, "osc_pose_delta")
            self.assertEqual(spec.runtime, "pi05")
            self.assertEqual(spec.execution_horizon, 10)
            self.assertEqual(spec.options["noise_device"], "cpu")

    def test_existing_outputs_and_incompatible_comparison_settings_fail_before_model_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "old_report.json").write_text("{}")
            with patch("unisis.workflows.policies.load_policy") as load, self.assertRaises(FileExistsError):
                runner.run_batch(self.args(directory))
            load.assert_not_called()
            for extra in (("--steps", "281"), ("--noise-device", "policy"), ("--execution-horizon", "50")):
                with self.subTest(extra=extra), patch("sys.stderr", new=io.StringIO()), self.assertRaises(SystemExit):
                    self.args(directory, *extra)

    @unittest.skipUnless(_HAS_LIBERO_BDDL, "requires assets submodule LIBERO BDDL files")
    def test_goal_termination_does_not_finish_before_model_release_and_twenty_stable_ticks(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.args(directory, "--seeds", "2")
            plan = runner.plan_episodes(args)[0]
            spec = runner.native_policy_spec(args)
            env = self.fake_env(spec)
            policy = Mock()
            policy.metadata.return_value = {"noise": {"seed": 2}}
            policy.act.side_effect = [np.array([0, 0, 0, 0, 0, 0, 1])] * 3 + [
                np.array([0, 0, 0, 0, 0, 0, -1])
            ] * 20
            with (
                patch.object(runner, "NativePlacementEnv", return_value=env),
                patch.object(runner, "native_provenance", return_value={}),
                patch.object(runner, "save_observation"),
                patch("sys.stdout", new=io.StringIO()),
            ):
                report = runner.run_episode(plan, args, spec, policy=policy)
            self.assertTrue(report["success"])
            self.assertEqual(report["steps"], 23)
            self.assertEqual(report["first_benchmark_goal_step"], 1)
            self.assertEqual(report["native_terminated_steps"], list(range(1, 24)))
            self.assertEqual(report["released_stable_steps"], 20)
            policy.reset.assert_called_once_with(seed=2)
            self.assertEqual(policy.act.call_count, 23)
            policy.close.assert_not_called()  # caller owns the shared worker
            env.close.assert_called_once()
            self.assertEqual(np.load(plan.output / "actions.npy").shape, (23, 7))
            saved = json.loads((plan.output / "report.json").read_text())
            self.assertEqual(saved["policy"], policy.metadata.return_value)
            rows = [json.loads(line) for line in (plan.output / "trace.jsonl").read_text().splitlines()]
            self.assertEqual(rows[2]["released_stable_steps"], 0)
            self.assertFalse(rows[-2]["success"])
            self.assertTrue(rows[-1]["success"])

    @unittest.skipUnless(_HAS_LIBERO_BDDL, "requires assets submodule LIBERO BDDL files")
    def test_step_error_retains_failure_and_closes_owned_env_and_worker_without_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.args(directory, "--seeds", "0")
            plan = runner.plan_episodes(args)[0]
            spec = runner.native_policy_spec(args)
            env = self.fake_env(spec)
            env.step.side_effect = RuntimeError("native physics failed")
            policy = Mock()
            policy.act.return_value = np.zeros(7)
            policy.metadata.return_value = {"source": "fake_for_unit_test"}
            with (
                patch.object(runner, "NativePlacementEnv", return_value=env),
                patch.object(runner, "native_provenance", return_value={}),
                patch.object(runner, "save_observation"),
                patch("unisis.workflows.policies.load_policy", return_value=policy),
                self.assertRaisesRegex(RuntimeError, "native physics failed"),
            ):
                runner.run_episode(plan, args, spec)
            policy.act.assert_called_once()
            policy.close.assert_called_once()
            env.close.assert_called_once()
            report = json.loads((plan.output / "report.json").read_text())
            self.assertEqual(report["status"], "runtime_error")
            self.assertEqual(report["error"]["message"], "native physics failed")
            self.assertEqual(np.load(plan.output / "actions.npy").shape, (0, 7))

    @unittest.skipUnless(_HAS_LIBERO_BDDL, "requires assets submodule LIBERO BDDL files")
    def test_batch_retains_timeouts_reuses_worker_and_aborts_on_runtime_error(self):
        for fail in (False, True):
            with self.subTest(fail=fail), tempfile.TemporaryDirectory() as directory:
                args = self.args(directory)
                policy = Mock()
                report = {"status": "timeout", "success": False, "steps": 280, "first_benchmark_goal_step": None}
                results = [report, RuntimeError("worker failed")] if fail else [report] * 3
                with (
                    patch("unisis.workflows.policies.load_policy", return_value=policy) as load,
                    patch.object(runner, "run_episode", side_effect=results) as episode,
                    patch("sys.stdout", new=io.StringIO()),
                ):
                    if fail:
                        with self.assertRaisesRegex(RuntimeError, "worker failed"):
                            runner.run_batch(args)
                    else:
                        self.assertEqual(len(runner.run_batch(args)), 3)
                load.assert_called_once()
                policy.close.assert_called_once()
                self.assertEqual(episode.call_count, 2 if fail else 3)
                self.assertTrue(all(call.kwargs["policy"] is policy for call in episode.call_args_list))
                batch = json.loads(Path(directory, "batch.json").read_text())
                self.assertEqual(batch["status"], "runtime_error" if fail else "completed")
                self.assertEqual(len(batch["outcomes"]), 1 if fail else 3)


@unittest.skipUnless(importlib.util.find_spec("libero"), "requires profiles/libero and native rendering")
class NativePlacementPhysicsTests(unittest.TestCase):
    def test_real_native_goal_can_continue_without_reset_or_horizon_modification(self):
        # Teleportation is solely a regression fixture for the termination API.
        # It is never used by the runner and is not policy success evidence.
        with tempfile.TemporaryDirectory() as directory:
            import yaml

            # The old checked-in scene shortened the native instruction. Build
            # a temporary fixture using the actual native language, retaining
            # absolute asset/BDDL paths rather than weakening runtime validation.
            task = runner.LiberoTask(suite="libero_object", task_id=0)
            try:
                language = task.descriptor()["language"]
            finally:
                task.close()
            document = yaml.safe_load(SCENE.read_text())
            document["metadata"]["language"] = language
            document["metadata"]["source_bddl"] = runner.validate_scene_contract(SCENE).bddl_path
            for entity in document["entities"]:
                if "file" in entity:
                    entity["file"] = str((SCENE.parent / entity["file"]).resolve())
            scene = Path(directory) / "native-fixture.yaml"
            scene.write_text(yaml.safe_dump(document))
            args = runner.parse_args([
                "--scenes", str(scene), "--output", str(Path(directory) / "result"),
                "--seeds", "2", "--check-scene",
            ])
            plan = runner.plan_episodes(args)[0]
            env = runner.NativePlacementEnv(plan, max_steps=280)
            try:
                env.reset()
                initial_state = env.task.snapshot()["sim_state"].copy()
                self.assertEqual(env.descriptor["seed"], 0)
                self.assertEqual(env.domain.horizon, 1000)
                self.assertFalse(env.domain.ignore_done)
                native = env.native
                obj = env.domain.objects_dict[plan.target.target_object]
                joint = obj.joints[0]
                qpos = native.sim.data.get_joint_qpos(joint).copy()
                qpos[:3] = native.sim.data.get_site_xpos(plan.target.region)
                native.sim.data.set_joint_qpos(joint, qpos)
                native.sim.data.set_joint_qvel(joint, np.zeros(6))
                native.sim.forward()
                self.assertTrue(native.check_success())
                before = float(native.sim.data.time)
                first = env.step([0, 0, 0, 0, 0, 0, -1])
                self.assertTrue(first["benchmark_goal"])
                self.assertTrue(first["native_terminated"])
                self.assertFalse(env.domain.done)
                second = env.step([0, 0, 0, 0, 0, 0, -1])
                self.assertTrue(second["native_terminated"])
                self.assertIs(env.env._env, native)
                self.assertAlmostEqual(float(native.sim.data.time) - before, .1, places=9)
                self.assertEqual(env.domain.timestep, 12)  # ten reset wait steps plus two
                self.assertFalse(np.array_equal(env.task.snapshot()["sim_state"], initial_state))
                env.reset()
                self.assertFalse(env.native.check_success())
                np.testing.assert_array_equal(env.task.snapshot()["sim_state"], initial_state)
            finally:
                env.close()


if __name__ == "__main__":
    unittest.main()
