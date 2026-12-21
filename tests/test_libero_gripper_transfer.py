"""Native-rate gripper targets must remain position commands during policy replay."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from examples.policies.libero_gripper import (
    LiberoGripperController,
    LiberoPolicyEvalEnv,
)
from unisis.synthesis.env.base_env import ReplayEnv

GENESIS_SPEC = importlib.util.find_spec("genesis")
PANDA_XML = (
    Path(GENESIS_SPEC.origin).parent / "assets/xml/franka_emika_panda/panda.xml"
    if GENESIS_SPEC is not None and GENESIS_SPEC.origin is not None
    else None
)


class LiberoGripperTransferTests(unittest.TestCase):
    def test_policy_asset_preflight_uses_resolved_paths_for_both_backends(self):
        source_xml = (
            '<mujoco><worldbody><body><freejoint/>'
            '<geom group="0" type="box" size=".01 .02 .03" density="100"/>'
            '<geom group="1" type="sphere" size=".04" density="100" '
            'contype="0" conaffinity="0"/>'
            '</body></worldbody></mujoco>'
        )
        old_xml = source_xml.replace('group="0"', 'group="3"')
        corrected_xml = old_xml.replace(
            '<mujoco>', '<mujoco><compiler inertiagrouprange="3 3"/>'
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "assets/stable_hope_objects/test/test.xml"
            source.parent.mkdir(parents=True)
            source.write_text(source_xml)
            converted = source.with_name("test_unisis_visual.xml")
            bundle = root / "scenes"
            bundle.mkdir()
            floor = bundle / "floor.xml"
            floor.write_text(
                '<mujoco><worldbody><geom name="floor" type="plane" '
                'size="1 1 .1" group="0"/></worldbody></mujoco>'
            )
            entity = {
                "id": "test_1", "type": "mjcf",
                "file": "../assets/stable_hope_objects/test/test_unisis_visual.xml",
            }
            for backend in ("newton", "genesis"):
                with self.subTest(backend=backend):
                    # Exercise the real resolver and XML preflight without creating
                    # an engine: validation must happen after YAML-relative resolution.
                    env = LiberoPolicyEvalEnv.__new__(LiberoPolicyEvalEnv)
                    env.config = SimpleNamespace(backend=backend)
                    converted.write_text(old_xml)
                    with self.assertRaisesRegex(ValueError, "native inertia-group"):
                        env._resolve_scene_entity_config(
                            entity, bundle_dir=bundle, project_root=None
                        )
                    converted.write_text(corrected_xml)
                    resolved = env._resolve_scene_entity_config(
                        entity, bundle_dir=bundle, project_root=None
                    )
                    self.assertEqual(Path(resolved["file"]), converted.resolve())
                    self.assertFalse(Path(entity["file"]).is_absolute())
                    resolved_floor = env._resolve_scene_entity_config(
                        {"id": "floor", "type": "mjcf", "file": "floor.xml"},
                        bundle_dir=bundle, project_root=None,
                    )
                    self.assertEqual(Path(resolved_floor["file"]), floor.resolve())
                    if backend == "newton":
                        self.assertEqual(resolved_floor["ignore_names"], [])
                        self.assertTrue(resolved_floor["preserve_mjcf_plane_textures"])
                    else:
                        self.assertNotIn("ignore_names", resolved_floor)
                        self.assertNotIn("preserve_mjcf_plane_textures", resolved_floor)

    def make_controller(self):
        self.backend = Mock()
        self.backend.control_dofs_force.side_effect = AssertionError(
            "force control would replace the position servo"
        )
        adapter = Mock()
        adapter.fingers_dof = [7, 8]
        adapter.get_backend_robot.return_value = self.backend
        controller = LiberoGripperController(adapter, physics_dt=0.002)
        return controller, adapter

    def test_native_open_close_speed_zero_hold_and_reset(self):
        controller, _ = self.make_controller()
        controller.set_command(-1)
        for _ in range(100):
            controller.advance()
        np.testing.assert_allclose(controller.finger_targets, [0.04, 0.04])

        controller.set_command(0.01)  # Native gripper uses the sign, not magnitude.
        controller.advance()
        np.testing.assert_allclose(controller.finger_targets, [0.0398, 0.0398])
        for _ in range(24):
            controller.advance()
        np.testing.assert_allclose(controller.finger_targets, [0.035, 0.035])
        controller.set_command(0)
        for _ in range(25):
            controller.advance()
        np.testing.assert_allclose(controller.finger_targets, [0.035, 0.035])

        controller.set_command(1)
        for _ in range(175):
            controller.advance()
        np.testing.assert_allclose(controller.finger_targets, [0, 0], atol=1e-12)
        controller.reset()
        np.testing.assert_array_equal(controller.current_action, [0, 0])
        self.assertEqual(controller.command, 0)
        np.testing.assert_allclose(controller.finger_targets, [0.02, 0.02])
        self.backend.control_dofs_force.assert_not_called()

    def test_native_actuator_and_passive_joint_parameters_are_distinct(self):
        self.make_controller()
        self.backend.set_dofs_kp.assert_called_once_with(
            [1000.0, 1000.0], dofs_idx_local=[7, 8]
        )
        self.backend.set_dofs_kv.assert_called_once_with(
            [0.0, 0.0], dofs_idx_local=[7, 8]
        )
        self.backend.set_dofs_damping.assert_called_once_with(
            [100.0, 100.0], dofs_idx_local=[7, 8]
        )
        self.backend.set_dofs_armature.assert_called_once_with(
            [1.0, 1.0], dofs_idx_local=[7, 8]
        )
        self.backend.set_dofs_frictionloss.assert_called_once_with(
            [1.0, 1.0], dofs_idx_local=[7, 8]
        )
        self.backend.set_dofs_force_range.assert_called_once_with(
            [-20.0, -20.0], [20.0, 20.0], dofs_idx_local=[7, 8]
        )

    def test_real_replay_loop_advances_before_every_physics_step(self):
        controller, adapter = self.make_controller()
        controller.set_command(-1)
        for _ in range(100):
            controller.advance()
        events = []
        self.backend.control_dofs_position.side_effect = (
            lambda target, **kwargs: events.append(("position", target.copy()))
        )
        adapter.get_ee_pose.return_value = ([0, 0, 0.3], [1, 0, 0, 0])
        adapter.get_current_qpos.return_value = np.zeros(9)
        adapter.get_default_open_width.return_value = 0.08
        adapter.get_gripper_opening.return_value = 0.08
        adapter.solve_ik_to_pose.return_value = np.zeros(9)
        env = object.__new__(LiberoPolicyEvalEnv)
        env.libero_gripper = controller
        env.require_robot_adapter = lambda: adapter
        env._action_reference_ee_pos = None
        env._action_reference_ee_quat = None
        env._action_reference_gripper_opening = None
        env.action_substeps = 25
        env.libero_y_flip = False
        env.step = lambda: events.append(("physics", None))

        state = env.step_action([0, 0, 0, 0, 0, 0, 1], sync_reference=True)

        self.assertEqual([kind for kind, _ in events], ["position", "physics"] * 25)
        np.testing.assert_allclose(events[0][1], [0.0398, 0.0398])
        np.testing.assert_allclose(events[-2][1], [0.035, 0.035])
        self.assertAlmostEqual(state["target_gripper_opening"], 0.07)
        adapter.close_gripper.assert_not_called()
        adapter.apply_grasp_force.assert_not_called()

    def test_generic_replay_retains_existing_gripper_behavior(self):
        adapter = Mock()
        replay = SimpleNamespace(gripper_force_threshold=0.012, hold_grasp_force=True)
        ReplayEnv._control_gripper(replay, adapter, 0.0, gripper_action=1)
        adapter.close_gripper.assert_called_once()
        adapter.apply_grasp_force.assert_called_once()
        self.assertIsNone(ReplayEnv._before_action_substep(replay, adapter))

    def test_wrong_timestep_fails_before_backend_changes(self):
        adapter = Mock()
        with self.assertRaisesRegex(ValueError, "0.002"):
            LiberoGripperController(adapter, physics_dt=0.004)
        adapter.get_backend_robot.assert_not_called()


@unittest.skipUnless(
    PANDA_XML is not None and PANDA_XML.is_file(),
    "requires Genesis and its bundled Panda assets",
)
class LiberoGripperGenesisTests(unittest.TestCase):
    def test_native_ramp_retains_position_mode_and_bounded_physical_closure(self):
        import genesis as gs
        from genesis.utils.misc import qd_to_numpy

        from unisis import Unisis
        from unisis.engine.config import Device, SimOptionsConfig
        from unisis.synthesis.adapters.franka_adapter import GenesisFrankaAdapter

        sim = Unisis(backend="genesis", device=Device.CPU, service=None)
        sim.initialize()
        self.addCleanup(sim.close_scene)
        robot = sim.add_entity(
            {"type": "mjcf", "file": str(PANDA_XML), "use_fixed_base": True}
        )
        sim.create_scene(
            auto_build=False,
            show_viewer=False,
            enable_unity_sync=False,
            sim_options=SimOptionsConfig(dt=0.002, gravity=(0, 0, 0)),
        )
        sim.build_scene()
        adapter = GenesisFrankaAdapter(
            robot, default_qpos=[0, -0.5, 0, -2, 0, 1.5, 0.8, 0.02, 0.02]
        )
        adapter.configure_robot()
        adapter.control_motion_qpos(adapter.get_default_qpos())
        controller = LiberoGripperController(adapter, physics_dt=0.002)
        backend = adapter.get_backend_robot()
        fingers = controller.fingers
        global_fingers = np.asarray(fingers) + backend.dof_start

        def advance(command, count):
            controller.set_command(command)
            openings = []
            for _ in range(count):
                controller.advance()
                sim.step()
                q = backend.get_dofs_position(fingers).cpu().numpy()
                velocity = backend.get_dofs_velocity(fingers).cpu().numpy()
                force = backend.get_dofs_control_force(fingers).cpu().numpy()
                self.assertTrue(np.isfinite(np.concatenate((q, velocity, force))).all())
                self.assertLessEqual(float(np.max(np.abs(force))), 20.0 + 1e-5)
                # Native target speed is 0.1 m/s per finger; allow transient margin.
                self.assertLess(float(np.max(np.abs(velocity))), 0.2)
                # Read the actual solver modes: a later force command would replace
                # POSITION, even if its stored position targets still looked correct.
                modes = qd_to_numpy(
                    backend._solver.dyn_state.dofs.ctrl_mode, transpose=True, copy=True
                )
                np.testing.assert_array_equal(
                    modes[0, global_fingers], [gs.CTRL_MODE.POSITION] * 2
                )
                openings.append(float(q.sum()))
            return np.asarray(openings)

        opened = advance(-1, 350)
        self.assertGreater(opened[-1], 0.074)
        self.assertLess(float(np.ptp(opened[-25:])), 0.0005)
        first_close_tick = advance(1, 25)
        # After one 20 Hz action the target is 70 mm, so the physical fingers
        # must remain mostly open, not snap to the closed target under constant force.
        self.assertAlmostEqual(float(controller.finger_targets.sum()), 0.07)
        self.assertGreater(first_close_tick[-1], 0.06)
        self.assertLessEqual(first_close_tick[-1], opened[-1] + 0.0005)
        closed = advance(1, 375)
        self.assertLess(closed[-1], 0.006)
        self.assertGreater(closed[-1], -0.001)
        self.assertLess(closed[-1], first_close_tick[-1] - 0.05)


if __name__ == "__main__":
    unittest.main()
