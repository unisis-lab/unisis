"""SO101 placement must be grounded, finite and stable for a full second."""
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import numpy as np

from examples.robot.so101._collision_model import JAW_MESHES, collision_model
from examples.robot.so101.joint_control import MODEL
from examples.robot.so101.pick_place_cube import B, held_cube_stable, placement_ok


class SO101PlacementTests(unittest.TestCase):
    def test_stable_placement_at_b(self):
        self.assertTrue(placement_ok(B, np.tile(B, (50, 1))))

    def test_grip_hold_rejects_old_wobble_and_short_windows(self):
        positions = np.tile(B, (20, 1))
        self.assertTrue(held_cube_stable(positions))
        self.assertFalse(held_cube_stable(positions[:19]))
        positions[0, 1] += 0.0044
        self.assertFalse(held_cube_stable(positions))
        positions[0, 1] = np.nan
        self.assertFalse(held_cube_stable(positions))

    @unittest.skipUnless(MODEL.is_file(), "requires assets submodule SO101 URDF")
    def test_collision_variant_keeps_visuals_joints_and_inertia(self):
        vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]) * 0.001
        faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
        with tempfile.TemporaryDirectory() as tmp, patch(
            "coacd.run_coacd", return_value=[(vertices, faces), (vertices, faces)]
        ) as decompose:
            path = collision_model(Path(tmp))
            self.assertEqual(decompose.call_count, 2)
            self.assertEqual(collision_model(Path(tmp)), path)
            self.assertEqual(decompose.call_count, 2)
            original = ET.parse(MODEL).getroot()
            derived = ET.parse(path).getroot()
            self.assertEqual([ET.tostring(j) for j in original.findall("joint")],
                             [ET.tostring(j) for j in derived.findall("joint")])
            for before, after in zip(original.findall("link"), derived.findall("link")):
                self.assertEqual(ET.tostring(before.find("inertial")),
                                 ET.tostring(after.find("inertial")))
                for old, new in zip(before.findall("visual"), after.findall("visual")):
                    mesh = old.find("geometry/mesh")
                    if mesh is not None:
                        mesh.set("filename", str((MODEL.parent / mesh.get("filename")).resolve()))
                    self.assertEqual(ET.tostring(old), ET.tostring(new))
                for mesh in after.findall("collision/geometry/mesh"):
                    self.assertTrue(Path(mesh.get("filename")).is_file())
                    self.assertNotIn(Path(mesh.get("filename")).name, JAW_MESHES)

    def test_rejects_short_unstable_or_invalid_placement(self):
        self.assertFalse(placement_ok(B, np.tile(B, (49, 1))))
        for offset in ([0.02, 0, 0], [0, 0, 0.03], [np.nan, 0, 0]):
            p = B + offset
            self.assertFalse(placement_ok(p, np.tile(p, (50, 1))))
        recent = np.tile(B, (50, 1))
        recent[0, 0] += 0.005
        self.assertFalse(placement_ok(B, recent))


if __name__ == '__main__':
    unittest.main()
