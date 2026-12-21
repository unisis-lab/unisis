"""All retargeters share the same quaternion convention and interpolation."""

import unittest

import numpy as np

from unisis.teleop.retarget import _rotation, franka, g1_upper_body, shadow


class RetargetRotationTests(unittest.TestCase):
    def test_retargeters_use_one_implementation(self):
        for module in (franka, shadow, g1_upper_body):
            self.assertIs(module._quat_wxyz, _rotation._quat_wxyz)
            self.assertIs(module._slerp, _rotation._slerp)
        for module in (franka, shadow):
            self.assertIs(
                module._matrix_from_quat_wxyz, _rotation._matrix_from_quat_wxyz
            )

    def test_matrix_roundtrip_including_half_turns(self):
        rng = np.random.default_rng(42)
        quaternions = [*np.eye(4), *rng.normal(size=(200, 4))]
        for quat in quaternions:
            quat = quat / np.linalg.norm(quat)
            matrix = _rotation._matrix_from_quat_wxyz(quat)
            recovered = _rotation._quat_wxyz(matrix)
            self.assertAlmostEqual(abs(float(np.dot(quat, recovered))), 1, places=12)
            np.testing.assert_allclose(matrix.T @ matrix, np.eye(3), atol=1e-12)
            self.assertAlmostEqual(np.linalg.det(matrix), 1, places=12)

    def test_shortest_path_endpoints_and_identical_rotations(self):
        start = np.array([1.0, 0, 0, 0])
        end = np.array([0.0, 0, 0, 1.0])
        np.testing.assert_allclose(
            _rotation._slerp(start, end, 0.5), [2**-0.5, 0, 0, 2**-0.5]
        )
        np.testing.assert_allclose(_rotation._slerp(start, end, 0), start)
        np.testing.assert_allclose(_rotation._slerp(start, end, 1), end)
        for fraction in (0, 0.2, 0.82, 1):
            np.testing.assert_allclose(_rotation._slerp(start, -start, fraction), start)
            near = np.array([np.cos(0.001), np.sin(0.001), 0, 0])
            blended = _rotation._slerp(start, near, fraction)
            self.assertAlmostEqual(np.linalg.norm(blended), 1, places=12)
            np.testing.assert_allclose(
                _rotation._slerp(start, -near, fraction), blended
            )


if __name__ == "__main__":
    unittest.main()
