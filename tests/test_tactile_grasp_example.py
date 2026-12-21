"""Do not accept a colored heatmap as evidence of a physical sphere grasp."""

import copy
import unittest

from examples.sensors.tactile.grasp_sphere import verify_grasp


class TactileGraspTests(unittest.TestCase):
    def test_rejects_ground_contact_uniform_signals_wrong_geometry_and_failed_lift(
        self,
    ):
        valid = {
            "open_max_depth_m": 0,
            "approach_max_depth_m": 0,
            "gripped_active_probes": [56, 56],
            "probes_per_finger": 144,
            "gripped_depth_range_m": [[0, 0.0012], [0, 0.0012]],
            "geometry_max_depth_error_m": {"gripped": [1e-8, 1e-8]},
            "minimum_lift_hold_height_m": 0.29,
            "table_height_m": 0.15,
            "sphere_radius_m": 0.022,
        }
        self.assertTrue(verify_grasp(valid))
        for key, value in [
            ("approach_max_depth_m", 0.001),
            ("open_max_depth_m", 0.001),
            ("gripped_active_probes", [144, 144]),
            ("gripped_active_probes", [56, 0]),
            ("gripped_depth_range_m", [[0.002, 0.002], [0.002, 0.002]]),
            ("geometry_max_depth_error_m", {"gripped": [0.001, 0.001]}),
            ("minimum_lift_hold_height_m", 0.172),
        ]:
            with self.subTest(key=key, value=value):
                report = copy.deepcopy(valid)
                report[key] = value
                self.assertFalse(verify_grasp(report))


if __name__ == "__main__":
    unittest.main()
