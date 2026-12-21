"""Unit tests for unisis.teleop.camera_calibration."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from unisis.teleop.camera_calibration import (
    board_points,
    board_pose,
    canonical_corners,
    external_camera_pose,
    genesis_camera_config,
    rectified_intrinsics,
    rectify_rgb,
    solve_hand_eye,
    urdf_fk,
    validate_stationary_capture,
)


def _se3(rot_vec: list[float], trans: list[float]) -> np.ndarray:
    mat = np.eye(4)
    mat[:3, :3] = Rotation.from_rotvec(rot_vec).as_matrix()
    mat[:3, 3] = np.asarray(trans, dtype=float)
    return mat


class CameraCalibrationTests(unittest.TestCase):
    def test_urdf_fk_chains_fixed_and_revolute_joints(self) -> None:
        urdf = """<robot name="arm">
          <link name="base_link"/>
          <link name="shoulder"/>
          <link name="camera_mount"/>
          <joint name="j1" type="revolute">
            <parent link="base_link"/>
            <child link="shoulder"/>
            <origin xyz="0 0 0.1" rpy="0 0 0"/>
            <axis xyz="0 0 1"/>
          </joint>
          <joint name="cam_fixed" type="fixed">
            <parent link="shoulder"/>
            <child link="camera_mount"/>
            <origin xyz="0.2 0 0" rpy="0 0 0"/>
          </joint>
        </robot>"""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "arm.urdf"
            path.write_text(urdf, encoding="utf-8")
            pose = urdf_fk(path, {"j1": np.pi / 2}, link="camera_mount")
            np.testing.assert_allclose(pose[:3, 3], [0.0, 0.2, 0.1], atol=1e-6)
            with self.assertRaises(ValueError):
                urdf_fk(path, {}, link="camera_mount")
            with self.assertRaises(ValueError):
                urdf_fk(path, {"j1": 0.0}, link="missing_link")

    def test_canonical_corners_and_board_pose_recover_extrinsic(self) -> None:
        cols, rows = 9, 6
        sq = 0.024
        width, height = 640, 480
        K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
        dist = np.zeros(5)

        # Render synthetic 10x7 checkerboard (top-left outer square black).
        img_board = np.full((350, 500), 220, dtype=np.uint8)
        for r in range(rows + 1):
            for c in range(cols + 1):
                if (r + c) % 2 == 0:
                    img_board[r * 50 : (r + 1) * 50, c * 50 : (c + 1) * 50] = 20

        # Warp board onto camera view via known homography.
        obj_px = np.array(
            [[(c + 1) * 50.0, (r + 1) * 50.0] for r in range(rows) for c in range(cols)],
            dtype=np.float32,
        )
        rvec_gt = np.array([0.1, -0.15, 0.2], dtype=float)
        tvec_gt = np.array([-0.10, -0.06, 0.55], dtype=float)
        pts_3d = board_points(sq, (cols, rows))
        projected, _ = cv2.projectPoints(pts_3d, rvec_gt, tvec_gt, K, dist)
        proj_2d = projected.reshape(-1, 2).astype(np.float32)

        H, _ = cv2.findHomography(obj_px, proj_2d)
        gray = cv2.warpPerspective(img_board, H, (width, height))

        # Pass reversed row/column ordering; canonical_corners must fix it.
        reversed_grid = proj_2d.reshape(rows, cols, 2)[::-1, ::-1].reshape(-1, 1, 2)
        ordered = canonical_corners(gray, reversed_grid, pattern=(cols, rows))
        np.testing.assert_allclose(ordered.reshape(-1, 2), proj_2d, atol=1.5)

        pose, reproj_err = board_pose(ordered, K, dist, square_m=sq)
        self.assertLess(reproj_err, 1.0)
        np.testing.assert_allclose(pose[:3, 3], tvec_gt, atol=1e-3)

        # Flat low-contrast image must be rejected.
        with self.assertRaises(ValueError):
            canonical_corners(np.full_like(gray, 128), proj_2d.reshape(-1, 1, 2))

    def test_solve_hand_eye_and_external_camera_pose(self) -> None:
        t_mount_cam_true = _se3([0.15, -0.2, 0.3], [0.04, -0.02, 0.08])
        t_base_board_true = _se3([-0.25, 0.1, 0.4], [0.45, 0.05, 0.12])

        # 12 nonparallel dual-axis mount motions (8 train, 4 held-out).
        mounts = [
            _se3([0.45 * np.sin(i * 0.6), 0.40 * np.cos(i * 0.7), 0.35 * np.sin(i * 0.5)],
                 [0.18 + 0.03 * np.cos(i), -0.08 + 0.03 * np.sin(i), 0.25 + 0.01 * i])
            for i in range(12)
        ]
        boards_in_cam = [
            np.linalg.inv(t_mount_cam_true) @ np.linalg.inv(g) @ t_base_board_true
            for g in mounts
        ]
        res = solve_hand_eye(mounts, boards_in_cam, train_count=8)
        self.assertTrue(res["geometry_gate_passed"])
        self.assertEqual(
            res["status"], "candidate_requires_independent_projection_validation"
        )
        np.testing.assert_allclose(res["T_mount_camera"], t_mount_cam_true, atol=1e-4)

        ext = external_camera_pose(res["T_base_board"], boards_in_cam[0])
        np.testing.assert_allclose(ext, mounts[0] @ t_mount_cam_true, atol=1e-4)
        cfg = genesis_camera_config(ext, fy=500.0, image_size=(640, 480))
        self.assertEqual(cfg["res"], [640, 480])
        self.assertGreater(cfg["fov"], 40.0)

        # Planar/single-axis motions should fail rank gate.
        planar = [_se3([0.0, 0.0, 0.2 * i], [0.0, 0.0, 0.1]) for i in range(12)]
        with self.assertRaises(ValueError):
            solve_hand_eye(planar, boards_in_cam, train_count=8)

    def test_stationary_capture_and_rectification(self) -> None:
        validate_stationary_capture([0.0, 10.0], [0.1, 10.2], 1.5, 1.0, 2.0)
        with self.assertRaises(ValueError):
            validate_stationary_capture([0.0], [0.0], 0.5, 1.0, 2.0)
        with self.assertRaises(ValueError):
            validate_stationary_capture([0.0], [0.5], 1.5, 1.0, 2.0)

        K = np.array([[520.0, 0.0, 315.0], [0.0, 500.0, 235.0], [0.0, 0.0, 1.0]])
        K_rect = rectified_intrinsics(K, (640, 480))
        self.assertAlmostEqual(K_rect[0, 0], 510.0)
        self.assertAlmostEqual(K_rect[0, 2], 320.0)
        self.assertAlmostEqual(K_rect[1, 2], 240.0)
        rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        out = rectify_rgb(rgb, K, np.zeros(5), K_rect)
        self.assertEqual(out.shape, rgb.shape)


if __name__ == "__main__":
    unittest.main()
