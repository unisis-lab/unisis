"""Cross-backend parity tests for MJCF/URDF gravity_compensation and fixed handling."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

FREE_MJCF = """<mujoco><worldbody><body name="body">
  <freejoint/><geom type="box" size=".03 .03 .03" mass="1"/>
</body></worldbody></mujoco>"""

PENDULUM_URDF = """<robot name="gravity_probe">
  <link name="base"><inertial><mass value="1"/>
    <inertia ixx=".01" ixy="0" ixz="0" iyy=".01" iyz="0" izz=".01"/></inertial></link>
  <link name="arm"><inertial><origin xyz=".5 0 0"/><mass value="1"/>
    <inertia ixx=".01" ixy="0" ixz="0" iyy=".01" iyz="0" izz=".01"/></inertial></link>
  <joint name="hinge" type="revolute"><parent link="base"/><child link="arm"/>
    <axis xyz="0 1 0"/><limit lower="-3" upper="3" effort="50" velocity="20"/></joint>
</robot>"""

BACKENDS = tuple(
    name
    for name, pkg in (("mujoco", "mujoco"), ("genesis", "genesis"), ("newton", "newton"))
    if importlib.util.find_spec(pkg) is not None
)


def _init_sim(test_case: unittest.TestCase, backend: str):
    from unisis import Unisis
    from unisis.engine.config import Device

    sim = Unisis(backend=backend, device=Device.CPU, service=None)
    sim.initialize()
    test_case.addCleanup(sim.close_scene)
    return sim


def _build_sim(sim, backend: str) -> None:
    from unisis.engine.config import SimOptionsConfig

    scene_kwargs = dict(
        auto_build=False,
        show_viewer=False,
        enable_unity_sync=False,
        add_default_ground=False,
        sim_options=SimOptionsConfig(dt=0.002, substeps=1, gravity=(0.0, 0.0, -9.81)),
    )
    if backend == "newton":
        scene_kwargs["add_ground_plane"] = False
        scene_kwargs["newton_solver"] = "steel"
        scene_kwargs["steel_options"] = {"drive_mode": "rows"}
    sim.create_scene(**scene_kwargs)
    sim.build_scene()


@unittest.skipUnless(BACKENDS, "requires at least one physics backend")
class CrossBackendMjcfParityTests(unittest.TestCase):
    def test_mjcf_gravity_compensation_parity(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "free.xml"
            path.write_text(FREE_MJCF, encoding="utf-8")

            for backend in BACKENDS:
                with self.subTest(backend=backend):
                    sim = _init_sim(self, backend)
                    entities = [
                        sim.add_entity(
                            {
                                "type": "mjcf",
                                "id": f"box_{idx}",
                                "file": str(path),
                                "position": [float(idx), 0.0, 1.0],
                                "gravity_compensation": factor,
                            }
                        )
                        for idx, factor in enumerate((1.0, 0.5, 0.0))
                    ]
                    _build_sim(sim, backend)
                    initial_z = [float(np.asarray(e.get_pos())[2]) for e in entities]
                    for _ in range(40):
                        sim.step()
                    dz = [
                        float(np.asarray(e.get_pos())[2]) - z0
                        for e, z0 in zip(entities, initial_z)
                    ]
                    self.assertAlmostEqual(dz[0], 0.0, delta=1e-4)
                    self.assertLess(dz[2], -0.01)
                    np.testing.assert_allclose(dz[1], 0.5 * dz[2], rtol=0.15, atol=2e-3)

    def test_urdf_gravity_compensation_parity(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "arm.urdf"
            path.write_text(PENDULUM_URDF, encoding="utf-8")

            for backend in BACKENDS:
                angles = {}
                for factor in (1.0, 0.0):
                    with self.subTest(backend=backend, factor=factor):
                        sim = _init_sim(self, backend)
                        ent = sim.add_entity(
                            {
                                "type": "urdf",
                                "id": f"arm_{int(factor)}",
                                "file": str(path),
                                "position": [0.0, 0.0, 1.0],
                                "use_fixed_base": True,
                                "gravity_compensation": factor,
                            }
                        )
                        _build_sim(sim, backend)
                        ids = ent.get_joint_indices(["hinge"])
                        self.assertEqual(len(ids), 1)
                        ent.set_joint_gains(0.0, 0.0, ids)
                        ent.control_joint_forces([0.0], ids)
                        for _ in range(50):
                            sim.step()
                        angles[factor] = float(
                            ent.get_dof_positions(ent.get_joint_indices(["hinge"]))[0]
                        )
                self.assertLess(abs(angles[1.0]), 1e-3)
                self.assertGreater(abs(angles[0.0]), 0.03)

    def test_mjcf_fixed_strips_freejoint_across_backends(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "free.xml"
            path.write_text(FREE_MJCF, encoding="utf-8")

            for backend in BACKENDS:
                with self.subTest(backend=backend):
                    sim = _init_sim(self, backend)
                    pinned = sim.add_entity(
                        {
                            "type": "mjcf",
                            "id": "pinned",
                            "file": str(path),
                            "position": [0.0, 0.0, 1.0],
                            "fixed": True,
                        }
                    )
                    free = sim.add_entity(
                        {
                            "type": "mjcf",
                            "id": "free",
                            "file": str(path),
                            "position": [1.5, 0.0, 1.0],
                            "fixed": False,
                        }
                    )
                    _build_sim(sim, backend)
                    z0_pinned = float(np.asarray(pinned.get_pos())[2])
                    z0_free = float(np.asarray(free.get_pos())[2])
                    for _ in range(40):
                        sim.step()
                    dz_pinned = float(np.asarray(pinned.get_pos())[2]) - z0_pinned
                    dz_free = float(np.asarray(free.get_pos())[2]) - z0_free
                    self.assertAlmostEqual(dz_pinned, 0.0, delta=1e-4)
                    self.assertLess(dz_free, -0.01)

    def test_invalid_gravity_compensation_rejected(self):
        from unisis.engine.geometry import parse_entity_gravity_compensation

        for bad in (-0.1, 1.5, True, float("nan"), float("inf"), [1.0], "bad"):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                parse_entity_gravity_compensation({"gravity_compensation": bad})


if __name__ == "__main__":
    unittest.main()
