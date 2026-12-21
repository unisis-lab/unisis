"""Backend-agnostic LiberoGoalChecker joint state tests across MuJoCo, Genesis, and Newton."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

CABINET_MJCF = """<mujoco model="wooden_cabinet">
  <worldbody>
    <body name="cabinet_base" pos="0 0 0.2">
      <geom type="box" size="0.15 0.15 0.2" mass="5.0"/>
      <body name="drawer" pos="0 0 0.05">
        <joint name="drawer_joint" type="slide" axis="0 1 0" range="-0.25 0.0"/>
        <geom type="box" size="0.12 0.12 0.05" mass="0.5"/>
      </body>
    </body>
  </worldbody>
</mujoco>"""

BACKENDS = tuple(
    name
    for name, pkg in (("mujoco", "mujoco"), ("genesis", "genesis"), ("newton", "newton"))
    if importlib.util.find_spec(pkg) is not None
)


@unittest.skipUnless(BACKENDS, "requires at least one physics backend")
class LiberoGoalCheckerBackendTests(unittest.TestCase):
    def test_joint_state_and_open_close_across_backends(self):
        from unisis import Unisis
        from unisis.engine.config import Device, SimOptionsConfig
        from unisis.synthesis.libero_goal_checker.bddl import parse_bddl_text
        from unisis.synthesis.libero_goal_checker.object_states import LiberoObjectState

        bddl = """(define (problem libero_test)
  (:domain robosuite)
  (:objects
    wooden_cabinet_1 - wooden_cabinet
  )
  (:goal
    (and (Open wooden_cabinet_1))
  )
)"""
        problem = parse_bddl_text(bddl)

        with tempfile.TemporaryDirectory() as tmpdir:
            xml_path = Path(tmpdir) / "cabinet.xml"
            xml_path.write_text(CABINET_MJCF, encoding="utf-8")

            for backend in BACKENDS:
                with self.subTest(backend=backend):
                    sim = Unisis(backend=backend, device=Device.CPU, service=None)
                    sim.initialize()
                    self.addCleanup(sim.close_scene)
                    cab = sim.add_entity(
                        {
                            "type": "mjcf",
                            "id": "wooden_cabinet_1",
                            "file": str(xml_path),
                            "fixed": True,
                        }
                    )
                    scene_kwargs = dict(
                        auto_build=False,
                        show_viewer=False,
                        enable_unity_sync=False,
                        add_default_ground=False,
                        sim_options=SimOptionsConfig(
                            dt=0.002, substeps=1, gravity=(0.0, 0.0, 0.0)
                        ),
                    )
                    if backend == "newton":
                        scene_kwargs["add_ground_plane"] = False
                        scene_kwargs["newton_solver"] = "steel"
                        scene_kwargs["steel_options"] = {"drive_mode": "rows"}
                    sim.create_scene(**scene_kwargs)
                    sim.build_scene()

                    env = SimpleNamespace(entities_by_name={"wooden_cabinet_1": cab})
                    state = LiberoObjectState(env, "wooden_cabinet_1", problem)

                    jids = cab.get_joint_indices(["drawer_joint"])
                    self.assertEqual(len(jids), 1)
                    cab.set_dofs_position([0.0], jids)
                    self.assertAlmostEqual(
                        state.get_joint_state("drawer_joint")[0], 0.0, delta=1e-4
                    )
                    self.assertAlmostEqual(state.get_joint_state()[0], 0.0, delta=1e-4)
                    self.assertFalse(state.is_open("drawer_joint"))

                    cab.set_dofs_position([-0.18], jids)
                    self.assertAlmostEqual(
                        state.get_joint_state("drawer_joint")[0], -0.18, delta=1e-4
                    )
                    self.assertAlmostEqual(state.get_joint_state()[0], -0.18, delta=1e-4)
                    self.assertTrue(state.is_open("drawer_joint"))
                    self.assertFalse(state.is_close("drawer_joint"))


if __name__ == "__main__":
    unittest.main()
