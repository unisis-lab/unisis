"""Controller selection preserves policy inputs and records actual control semantics."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import yaml

from examples.policies import pi05_batch
from examples.policies.pi05_genesis import (
    CONFIG,
    SCENE,
    PolicyEpisodeIncomplete,
    parse_args,
    policy_spec,
    run_episode,
)


class PI05ArmControllerTests(unittest.TestCase):
    _HAS_LIBERO_BDDL = (
        Path(__file__).resolve().parents[1]
        / "assets/libero/bddl_files/libero_object/pick_up_the_alphabet_soup_and_place_it_in_the_basket.bddl"
    ).is_file()

    def test_backend_defaults_and_genesis_osc_rejection(self):
        for backend, expected in (("genesis", "ik"), ("newton", "osc")):
            self.assertEqual(parse_args([], backend=backend).arm_controller, expected)
        with patch("sys.stderr", new=io.StringIO()), self.assertRaises(SystemExit):
            parse_args(["--arm-controller", "osc"], backend="genesis")
        with tempfile.TemporaryDirectory() as tmp:
            with patch("sys.stderr", new=io.StringIO()), self.assertRaises(SystemExit):
                pi05_batch.parse_args(
                    [
                        "--backend",
                        "genesis",
                        "--scenes",
                        str(SCENE),
                        "--output",
                        tmp,
                        "--arm-controller",
                        "osc",
                    ]
                )

    def test_controller_selection_only_changes_policy_control_mode(self):
        ik = policy_spec(
            parse_args(["--arm-controller", "ik"], backend="newton")
        ).model_dump(mode="json")
        osc = policy_spec(
            parse_args(["--arm-controller", "osc"], backend="newton")
        ).model_dump(mode="json")
        self.assertEqual(ik["contract"]["control_mode"], "ik_pose_delta")
        self.assertEqual(
            osc["contract"]["control_mode"], "newton_official_osc_pose_delta"
        )
        osc["contract"]["control_mode"] = ik["contract"]["control_mode"]
        self.assertEqual(osc, ik)
        self.assertEqual(
            json.loads(CONFIG.read_text())["policy"]["contract"]["control_mode"],
            "osc_pose_delta",
        )

    @unittest.skipUnless(_HAS_LIBERO_BDDL, "requires assets submodule LIBERO BDDL files")
    def test_batch_forwards_controller_and_loads_matching_worker_contract(self):
        for backend, controller, expected, mode in (
            ("newton", None, "osc", "newton_official_osc_pose_delta"),
            ("newton", "ik", "ik", "ik_pose_delta"),
            ("newton", "osc", "osc", "newton_official_osc_pose_delta"),
            ("genesis", None, "ik", "ik_pose_delta"),
            ("genesis", "ik", "ik", "ik_pose_delta"),
        ):
            with (
                self.subTest(backend=backend, controller=controller),
                tempfile.TemporaryDirectory() as tmp,
            ):
                argv = ["--backend", backend, "--scenes", str(SCENE), "--output", tmp]
                if controller is not None:
                    argv += ["--arm-controller", controller]
                args = pi05_batch.parse_args(argv)
                with (
                    patch.dict(
                        "sys.modules", {"genesis": SimpleNamespace(_initialized=False)}
                    ),
                    patch(
                        "unisis.workflows.policies.load_policy", return_value=Mock()
                    ) as load,
                    patch.object(
                        pi05_batch,
                        "run_episode",
                        return_value={"success": True, "steps": 1},
                    ) as episode,
                ):
                    pi05_batch.run_batch(args)
                self.assertEqual(load.call_args.args[0].contract.control_mode, mode)
                self.assertEqual(load.call_args.args[1].control_mode, mode)
                self.assertEqual(
                    [call.args[0].arm_controller for call in episode.call_args_list],
                    [expected] * 3,
                )

    @unittest.skipUnless(_HAS_LIBERO_BDDL, "requires assets submodule LIBERO BDDL files")
    def test_report_uses_actual_env_controller_and_source_checkpoint_contract(self):
        from examples.policies.libero_gripper import LiberoPolicyEvalEnv
        from examples.policies.libero_osc import NewtonOSCPolicyEvalEnv

        class IKAdapter:
            pass

        pixels = np.zeros((256, 256, 3), dtype=np.uint8)
        raw = {
            "pixels": {"image": pixels, "image2": pixels},
            "robot_state": {"eef": {"quat": [0, 0, 0, 1]}},
        }
        observation = {
            "observation.state": np.zeros(8, dtype=np.float32),
            "observation.images.image": pixels,
            "observation.images.image2": pixels,
            "task": "pick the alphabet soup and place it in the basket",
        }
        official_metadata = {
            "public_class": "newton.controllers.OperationalSpaceController",
            "controller_gravity_compensation": False,
            "coriolis_compensation_added": False,
        }
        for controller, env_class, mode in (
            ("ik", LiberoPolicyEvalEnv, "ik_pose_delta"),
            ("osc", NewtonOSCPolicyEvalEnv, "newton_official_osc_pose_delta"),
        ):
            with (
                self.subTest(controller=controller),
                tempfile.TemporaryDirectory() as tmp,
            ):
                output = Path(tmp) / "episode"
                scene = SCENE
                target_object = "alphabet_soup_1"
                if controller == "osc":
                    from unisis.workflows.tasks.libero_bddl import (
                        problem_from_scene_yaml,
                    )

                    target_object = "cream_cheese_1"
                    original = problem_from_scene_yaml(SCENE)
                    bddl = Path(tmp) / "cream-cheese.bddl"
                    bddl.write_text(original.path.read_text().replace(
                        "(In alphabet_soup_1 basket_1_contain_region)",
                        "(In cream_cheese_1 basket_1_contain_region)",
                    ))
                    data = yaml.safe_load(SCENE.read_text())
                    data["metadata"]["source_bddl"] = str(bddl)
                    data["metadata"]["goal"] = "(In cream_cheese_1 basket_1_contain_region)"
                    data["metadata"]["language"] = "pick up the cream cheese and place it in the basket"
                    for entity in data["entities"]:
                        if "file" in entity:
                            entity["file"] = str((SCENE.parent / entity["file"]).resolve())
                    scene = Path(tmp) / "cream-cheese.yaml"
                    scene.write_text(yaml.safe_dump(data))
                args = parse_args(
                    ["--output", str(output), "--scene", str(scene), "--steps", "1", "--arm-controller", controller,
                     "--seed", "2", "--simulation-seed", "0"],
                    backend="newton",
                )
                env = Mock()
                env.sim.get_entity_manager.return_value.get_all_entities.return_value = []
                env.get_raw_observation.return_value = raw
                env.require_entity.return_value.get_pos.return_value = np.array(
                    [0, 0, 0.1]
                )
                env.require_robot_adapter.return_value = IKAdapter()
                env.libero_gripper.joint_frictionloss = 0.0
                env.policy_camera_lighting = {}
                env.controller_metadata.return_value = official_metadata
                env.step_action.return_value = {
                    "actual_ee_pos": np.zeros(3),
                    "target_ee_pos": np.zeros(3),
                    "actual_gripper_opening": 0.08,
                    "target_gripper_opening": 0.08,
                }
                policy = Mock()
                policy.act.return_value = np.zeros(7)
                policy.metadata.return_value = {"contract": {"control_mode": mode}}
                # Run the real report/error/cleanup path with one finite action;
                # replace model and simulator boundaries, not success criteria.
                with (
                    patch(
                        "examples.synthesis.eval.eval_common.build_policy_eval_env",
                        return_value=env,
                    ) as build,
                    patch(
                        "examples.policies.pi05_genesis.format_observation",
                        return_value=observation,
                    ),
                    patch(
                        "unisis.synthesis.libero_goal_checker.check_libero_success",
                        return_value=False,
                    ),
                    self.assertRaises(PolicyEpisodeIncomplete),
                ):
                    run_episode(args, policy=policy)
                self.assertIs(build.call_args.kwargs["env_class"], env_class)
                self.assertEqual(build.call_args.kwargs["seed"], 0)
                policy.reset.assert_called_once_with(seed=2)
                report = json.loads((output / "report.json").read_text())
                self.assertEqual(report["seed"], 2)
                self.assertEqual(report["policy_seed"], 2)
                self.assertEqual(report["simulation_seed"], 0)
                self.assertEqual(report["placement_target"]["target_object"], target_object)
                env.require_entity.assert_called_once_with(target_object)
                self.assertEqual(report["arm_controller"], controller)
                self.assertEqual(report["control_mode"], mode)
                self.assertEqual(report["source_checkpoint_control"], "osc_pose_delta")
                self.assertFalse(report["success"])
                if controller == "osc":
                    self.assertEqual(report["controller"], official_metadata)
                    env.controller_metadata.assert_called_once()
                else:
                    self.assertEqual(report["controller"]["kind"], "inverse_kinematics")
                    self.assertTrue(
                        report["controller"]["adapter_class"].endswith(".IKAdapter")
                    )
                    env.controller_metadata.assert_not_called()
                env.close.assert_called_once()
                policy.close.assert_not_called()


if __name__ == "__main__":
    unittest.main()
