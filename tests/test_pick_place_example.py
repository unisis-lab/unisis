"""Task criteria and independently checked SO101 target geometry (no engine required)."""
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from examples.robot.franka.pick_place_cube import B, placement_ok
from examples.robot.so101.joint_control import (
    JOINTS,
    MODEL,
    REACH_POS,
    REACH_Q,
    reach_target,
    target_at,
)


class TaskCriteriaTests(unittest.TestCase):
    def test_placement_requires_full_stable_grounded_window(self):
        recent = np.tile(B, (50, 1))
        self.assertTrue(placement_ok(B, recent))
        self.assertFalse(placement_ok(B, recent[:49]))
        for offset in ([0.03, 0, 0], [0, 0, 0.1], [np.nan, 0, 0]):
            point = B + offset
            self.assertFalse(placement_ok(point, np.tile(point, (50, 1))))
        recent[0, 0] += 0.01
        self.assertFalse(placement_ok(B, recent))

    def test_reach_trajectory_stops_at_b(self):
        np.testing.assert_allclose(reach_target(0), target_at(0))
        for t in (2, 3, 100):
            np.testing.assert_allclose(reach_target(t), REACH_Q)

    @unittest.skipUnless(MODEL.is_file(), "requires assets submodule SO101 URDF")
    def test_reach_point_matches_authored_urdf_fk(self):
        joints = {j.find("child").get("link"): j
                  for j in ET.parse(MODEL).getroot().findall("joint")}
        values = dict(zip(JOINTS, REACH_Q))

        def fk(link):
            if link not in joints:
                return np.eye(4)
            joint = joints[link]
            origin = joint.find("origin")
            frame = np.eye(4)
            frame[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
            frame[:3, :3] = Rotation.from_euler(
                "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
            ).as_matrix()
            motion = np.eye(4)
            if joint.get("type") == "revolute":
                axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
                motion[:3, :3] = Rotation.from_rotvec(
                    axis * values[joint.get("name")]
                ).as_matrix()
            return fk(joint.find("parent").get("link")) @ frame @ motion

        np.testing.assert_allclose(fk("gripper_link")[:3, 3], REACH_POS, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
