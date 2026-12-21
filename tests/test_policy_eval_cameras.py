"""Policy camera attachment must match the shared camera resolver contract."""

import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from examples.policies.libero_gripper import LiberoPolicyEvalEnv
from examples.synthesis.eval.eval_common import build_policy_eval_env
from examples.synthesis.libero.record_libero_dataset import dataset_camera_configs
from unisis import Unisis
from unisis.synthesis.env.base_env import BaseEnvConfig


class PolicyEvalCameraTests(unittest.TestCase):
    def test_lighting_options_reach_real_newton_cameras_and_metadata(self):
        from unisis.engine.newton_engine import NewtonEngine

        scene_yaml = Path(__file__).resolve().parents[1] / "examples/policies/scenes/libero_object_0.yaml"

        def make_env(config, **kwargs):
            # Exercise the real policy-camera attachment, registry and Newton
            # camera constructor. Only physics loading/building are replaced.
            sim = Unisis(backend="newton", service=None)
            sim._scene_manager = Mock()
            sim._scene_manager.is_built.return_value = False
            sim._scene_manager.get_scene.return_value = SimpleNamespace(_scene_cameras=[])
            sim._backend = NewtonEngine()
            env = object.__new__(LiberoPolicyEvalEnv)
            env.config, env.sim = config, sim
            env._scene_created, env._scene_built = True, False
            env._policy_camera_handles = {}
            env._moving_policy_cameras = {}
            env.policy_camera_lighting = {}
            env.load_scene_from_yaml = Mock()
            env.build_for_policy_eval = Mock()
            return env

        for options, expected in (
            (None, None),
            ({"light_direction": None}, None),
            ({"light_direction": (0.0, -0.15, -1.0)}, [0.0, -0.15, -1.0]),
        ):
            with self.subTest(options=options):
                env = build_policy_eval_env(
                    scene_yaml=scene_yaml, show_viewer=False, camera_res=(256, 256),
                    libero_y_flip=False, replay_hz=20, backend="newton",
                    camera_options=options, env_class=make_env,
                )
                for key in ("front", "wrist"):
                    record = env.sim.get_sensor(env._policy_camera_handles[key])
                    camera = record.backend_obj
                    self.addCleanup(camera.close)
                    self.assertEqual(env.policy_camera_lighting[key], {"direction": expected, "shadows": False})
                    self.assertEqual(record.config["light_direction"], None if expected is None else tuple(expected))
                    self.assertFalse(camera.light_shadows)
                    if expected is None:
                        self.assertIsNone(camera.light_direction)
                    else:
                        np.testing.assert_allclose(camera.light_direction, expected / np.linalg.norm(expected))
                self.assertEqual(set(env._moving_policy_cameras), {"wrist"})

    def test_failed_environment_construction_releases_partial_resources(self):
        scene = Path(__file__).resolve().parents[1] / "examples/policies/scenes/libero_object_0.yaml"
        for stage in ("load_scene_from_yaml", "attach_policy_cameras", "build_for_policy_eval"):
            for cleanup_failure in (False, True):
                with self.subTest(stage=stage, cleanup_failure=cleanup_failure):
                    env = Mock()
                    failure = RuntimeError(f"failed in {stage}")
                    getattr(env, stage).side_effect = failure
                    if cleanup_failure:
                        env.close.side_effect = RuntimeError("cleanup failed")
                    with self.assertRaises(RuntimeError) as caught:
                        build_policy_eval_env(
                            scene_yaml=scene, show_viewer=False, camera_res=(256, 256),
                            libero_y_flip=False, replay_hz=20, env_class=Mock(return_value=env),
                        )
                    self.assertIs(caught.exception, failure)
                    env.close.assert_called_once()
                    if cleanup_failure:
                        self.assertIn("cleanup failed", failure.__notes__[0])

    def test_attach_registers_front_and_wrist_using_shared_resolver(self):
        cameras = dataset_camera_configs(
            scene_camera={},
            fixture_ids=("floor",),
            camera_keys="front,wrist",
            camera_res=(256, 256),
        )
        original_cameras = deepcopy(cameras)
        # Keep the real resolver and sensor registry; replace only the backend
        # so this boundary test never initializes physics or renders an image.
        sim = Unisis(backend="mujoco", service=None)
        sim._scene_manager = Mock()
        sim._scene_manager.is_built.return_value = False
        sim._backend = Mock()
        robot = Mock()
        robot.get_backend_index.return_value = 7
        robot.get_link.return_value = {"index_local": 2}
        adapter = Mock()
        adapter.get_ee_link_name.return_value = "hand"
        env = object.__new__(LiberoPolicyEvalEnv)
        env.config = BaseEnvConfig(backend="genesis", dataset_camera_configs=cameras)
        env.policy_camera_lighting = {}
        env.sim = sim
        env.robot = robot
        env.robot_adapter = adapter
        env._scene_created = True
        env._scene_built = False

        env.attach_policy_cameras()

        self.assertEqual(set(env._policy_camera_handles), {"front", "wrist"})
        self.assertEqual(env.policy_camera_lighting, {})
        front = sim.get_sensor(env._policy_camera_handles["front"])
        wrist = sim.get_sensor(env._policy_camera_handles["wrist"])
        self.assertEqual(front.kind, "scene_camera")
        self.assertEqual(wrist.kind, "entity_sensor")
        self.assertEqual((wrist.entity_idx, wrist.link_idx_local), (7, 2))
        self.assertEqual(wrist.config["link"], "hand")
        for record in (front, wrist):
            self.assertEqual(record.config["res"], (256, 256))
            self.assertEqual(record.config["output"], ("rgb",))
            self.assertNotIn("key", record.config)
            self.assertNotIn("kind", record.config)
            self.assertNotIn("light_direction", record.config)
            self.assertNotIn("light_shadows", record.config)
        self.assertEqual(cameras, original_cameras)


if __name__ == "__main__":
    unittest.main()
