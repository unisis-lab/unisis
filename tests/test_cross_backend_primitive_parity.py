"""Cross-backend parity tests for primitive pose, fixed/kinematic, mass/rho, and friction."""

import importlib.util
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from unisis.engine.geometry import euler_degrees_to_quat_wxyz

TINY_URDF = """<robot name="tiny_box">
  <link name="base_link">
    <inertial>
      <origin xyz="0 0 0"/>
      <mass value="1.0"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/>
    </inertial>
    <visual>
      <geometry><box size="0.1 0.1 0.1"/></geometry>
    </visual>
    <collision>
      <geometry><box size="0.1 0.1 0.1"/></geometry>
    </collision>
  </link>
</robot>"""

BACKENDS = tuple(
    name
    for name, pkg in (("mujoco", "mujoco"), ("genesis", "genesis"), ("newton", "newton"))
    if importlib.util.find_spec(pkg) is not None
)


def _quat_close(q_a, q_b, atol: float = 1e-3) -> bool:
    qa = np.asarray(q_a, dtype=float)
    qb = np.asarray(q_b, dtype=float)
    qa = qa / np.linalg.norm(qa)
    qb = qb / np.linalg.norm(qb)
    return float(abs(np.dot(qa, qb))) >= 1.0 - atol


def _init_sim(test_case: unittest.TestCase, backend: str):
    from unisis import Unisis
    from unisis.engine.config import Device

    sim = Unisis(backend=backend, device=Device.CPU, service=None)
    sim.initialize()
    test_case.addCleanup(sim.close_scene)
    return sim


def _build_sim(sim, backend: str, *, substeps: int = 2) -> None:
    from unisis.engine.config import SimOptionsConfig

    scene_kwargs = dict(
        auto_build=False,
        show_viewer=False,
        enable_unity_sync=False,
        add_default_ground=False,
        sim_options=SimOptionsConfig(dt=0.002, substeps=substeps, gravity=(0.0, 0.0, -9.81)),
    )
    if backend == "newton":
        scene_kwargs["add_ground_plane"] = False
        scene_kwargs["newton_solver"] = "steel"
        scene_kwargs["steel_options"] = {"drive_mode": "rows"}
    sim.create_scene(**scene_kwargs)
    sim.build_scene()


@unittest.skipUnless(BACKENDS, "requires at least one physics backend")
class CrossBackendPrimitiveParityTests(unittest.TestCase):
    def test_fixed_and_kinematic_primitives_and_urdf_stay_pinned(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            urdf_path = Path(tmpdir) / "tiny.urdf"
            urdf_path.write_text(TINY_URDF, encoding="utf-8")

            for backend in BACKENDS:
                with self.subTest(backend=backend):
                    sim = _init_sim(self, backend)
                    fixed_box = sim.add_entity(
                        {
                            "type": "box",
                            "id": "fixed_box",
                            "size": [0.2, 0.2, 0.2],
                            "position": [0.0, 0.0, 1.0],
                            "fixed": True,
                        }
                    )
                    kin_sphere = sim.add_entity(
                        {
                            "type": "sphere",
                            "id": "kin_sphere",
                            "radius": 0.1,
                            "position": [0.6, 0.0, 1.0],
                            "kinematic": True,
                        }
                    )
                    fixed_urdf = sim.add_entity(
                        {
                            "type": "urdf",
                            "id": "fixed_urdf",
                            "file": str(urdf_path),
                            "position": [0.0, 0.8, 1.0],
                            "fixed": True,
                        }
                    )
                    _build_sim(sim, backend)
                    for _ in range(40):
                        sim.step()

                    np.testing.assert_allclose(fixed_box.get_pos(), [0.0, 0.0, 1.0], atol=2e-3)
                    np.testing.assert_allclose(kin_sphere.get_pos(), [0.6, 0.0, 1.0], atol=2e-3)
                    np.testing.assert_allclose(fixed_urdf.get_pos(), [0.0, 0.8, 1.0], atol=2e-3)
                    sim.close_scene()

    def test_euler_pose_parity_for_primitive_and_urdf(self):
        box_euler = [0.0, 25.0, 35.0]
        urdf_euler = [0.0, 0.0, 90.0]
        expected_box_q = euler_degrees_to_quat_wxyz(box_euler)
        expected_urdf_q = euler_degrees_to_quat_wxyz(urdf_euler)

        with tempfile.TemporaryDirectory() as tmpdir:
            urdf_path = Path(tmpdir) / "tiny.urdf"
            urdf_path.write_text(TINY_URDF, encoding="utf-8")

            for backend in BACKENDS:
                with self.subTest(backend=backend):
                    sim = _init_sim(self, backend)
                    box = sim.add_entity(
                        {
                            "type": "box",
                            "id": "tilted_box",
                            "size": [0.3, 0.2, 0.1],
                            "position": [0.1, -0.2, 0.8],
                            "euler": box_euler,
                            "fixed": True,
                        }
                    )
                    urdf = sim.add_entity(
                        {
                            "type": "urdf",
                            "id": "rotated_urdf",
                            "file": str(urdf_path),
                            "position": [-0.3, 0.4, 0.9],
                            "euler": urdf_euler,
                            "fixed": True,
                        }
                    )
                    _build_sim(sim, backend)
                    sim.step()
                    self.assertTrue(
                        _quat_close(box.get_quat(), expected_box_q),
                        f"{backend} box quat {box.get_quat()} != {expected_box_q}",
                    )
                    self.assertTrue(
                        _quat_close(urdf.get_quat(), expected_urdf_q),
                        f"{backend} urdf quat {urdf.get_quat()} != {expected_urdf_q}",
                    )
                    sim.close_scene()

    def test_friction_sliding_contrast_and_plane_material(self):
        slope_deg = 22.0
        slope_rad = math.radians(slope_deg)
        ramp_z = 0.5
        offset_normal = 0.055  # half ramp thickness (0.02) + half slider thickness (0.03) + 5mm
        slider_x = -0.35 * math.cos(slope_rad) + offset_normal * math.sin(slope_rad)
        slider_z = ramp_z + 0.35 * math.sin(slope_rad) + offset_normal * math.cos(slope_rad)

        for backend in BACKENDS:
            with self.subTest(backend=backend):
                sim = _init_sim(self, backend)
                sim.add_entity(
                    {
                        "type": "plane",
                        "id": "ground",
                        "position": [0.0, 0.0, 0.0],
                        "friction": 0.25,
                    }
                )
                sim.add_entity(
                    {
                        "type": "box",
                        "id": "ramp_low",
                        "size": [1.8, 0.4, 0.04],
                        "position": [0.0, -0.5, ramp_z],
                        "euler": [0.0, slope_deg, 0.0],
                        "fixed": True,
                        "friction": 0.0,
                    }
                )
                sim.add_entity(
                    {
                        "type": "box",
                        "id": "ramp_high",
                        "size": [1.8, 0.4, 0.04],
                        "position": [0.0, 0.5, ramp_z],
                        "euler": [0.0, slope_deg, 0.0],
                        "fixed": True,
                        "friction": 0.9,
                    }
                )
                slider_low = sim.add_entity(
                    {
                        "type": "box",
                        "id": "slider_low",
                        "size": [0.12, 0.12, 0.06],
                        "position": [slider_x, -0.5, slider_z],
                        "euler": [0.0, slope_deg, 0.0],
                        "mass": 1.0,
                        "friction": 0.0,
                    }
                )
                slider_high = sim.add_entity(
                    {
                        "type": "box",
                        "id": "slider_high",
                        "size": [0.12, 0.12, 0.06],
                        "position": [slider_x, 0.5, slider_z],
                        "euler": [0.0, slope_deg, 0.0],
                        "mass": 1.0,
                        "friction": 0.9,
                    }
                )
                _build_sim(sim, backend, substeps=4)
                for _ in range(180):
                    sim.step()

                dx_low = float(slider_low.get_pos()[0]) - slider_x
                dx_high = float(slider_high.get_pos()[0]) - slider_x
                self.assertGreater(dx_low, 0.12, f"{backend} low friction did not slide: {dx_low}")
                self.assertGreater(
                    dx_low - dx_high,
                    0.10,
                    f"{backend} friction contrast too small: low={dx_low}, high={dx_high}",
                )
                sim.close_scene()

    def test_mass_rho_restitution_and_invalid_friction_validation(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                sim = _init_sim(self, backend)
                box_rho = sim.add_entity(
                    {
                        "type": "box",
                        "id": "box_rho",
                        "size": [0.1, 0.1, 0.1],
                        "position": [0.0, 0.0, 0.5],
                        "rho": 1200.0,
                        "restitution": 0.6,
                    }
                )
                box_mat = sim.add_entity(
                    {
                        "type": "box",
                        "id": "box_mat",
                        "size": [0.1, 0.1, 0.1],
                        "position": [0.4, 0.0, 0.5],
                        "mass": 0.75,
                        "material": {"friction": 0.4, "density": 800.0},
                    }
                )
                _build_sim(sim, backend)
                if backend == "newton":
                    bi_rho = box_rho._backend_entity.body_start
                    bi_mat = box_mat._backend_entity.body_start
                    masses = sim.get_scene().model.body_mass.numpy()
                    self.assertAlmostEqual(float(masses[bi_rho]), 1.2, places=3)
                    self.assertAlmostEqual(float(masses[bi_mat]), 0.75, places=3)
                elif backend == "mujoco":
                    mj_m = sim.get_scene().model.body_mass
                    self.assertAlmostEqual(float(mj_m[box_rho._backend_entity._body_id]), 1.2, places=3)
                    self.assertAlmostEqual(float(mj_m[box_mat._backend_entity._body_id]), 0.75, places=3)
                elif hasattr(box_mat._backend_entity, "get_mass"):
                    self.assertAlmostEqual(float(box_rho._backend_entity.get_mass()), 1.2, places=3)
                    self.assertAlmostEqual(float(box_mat._backend_entity.get_mass()), 0.75, places=3)
                for _ in range(20):
                    sim.step()
                expected_z = 0.5 - 0.5 * 9.81 * (0.04**2)
                self.assertAlmostEqual(float(box_rho.get_pos()[2]), expected_z, delta=2e-3)
                self.assertAlmostEqual(float(box_mat.get_pos()[2]), expected_z, delta=2e-3)
                sim.close_scene()

                bad_sim = _init_sim(self, backend)
                try:
                    with self.assertRaises(ValueError):
                        bad_sim.add_entity(
                            {
                                "type": "box",
                                "id": "bad_friction",
                                "size": [0.1, 0.1, 0.1],
                                "position": [0.0, 0.0, 0.5],
                                "friction": -0.1,
                            }
                        )
                        _build_sim(bad_sim, backend)
                finally:
                    bad_sim.close_scene()


if __name__ == "__main__":
    unittest.main()
