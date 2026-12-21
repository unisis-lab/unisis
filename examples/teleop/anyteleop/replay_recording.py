"""Offline baseline regression using saved RGB-D/hand states; no camera/viewer."""

import argparse
import json
from pathlib import Path

import numpy as np

from examples.teleop.anyteleop import (
    anyteleop_realsense_franka_genesis_pcb_cylinder as baseline,
)


def replay(folder):
    files = sorted(folder.glob("frame-*.npz"))
    # This regression runner targets the existing single-cylinder recordings.
    sim, robot, _, link, arm, fingers = baseline.build_baseline_scene(
        show_viewer=False, cylinder_count=1
    )
    reference = np.asarray(robot.get_dof_positions(arm).cpu()).reshape(-1)
    previous_time = None
    accepted = 0
    reasons = {}
    jumps = []
    angles = []
    first_last = []
    position_errors = []
    actual_jumps = []
    previous_actual = None
    position_map = None
    target_positions = []
    actual_positions = []
    for index, path in enumerate(files):
        with np.load(path, allow_pickle=False) as frame:
            timestamp = float(frame["timestamp_monotonic"])
            raw_rotation = frame["wrist_rotation_raw"]
            if (
                np.isfinite(raw_rotation).all()
                and np.isfinite(frame["target_xyz"]).all()
            ):
                if position_map is None:
                    width, height, fx, fy, ppx, ppy = frame["intrinsics"]
                    position_map = baseline.WristPositionMap(
                        frame["wrist_optical_m"],
                        baseline._vector3(robot.get_link(link).get_pos()),
                        width=int(width),
                        height=int(height),
                        fx=fx,
                        fy=fy,
                        ppx=ppx,
                        ppy=ppy,
                        lateral_span=baseline.DEFAULT_LATERAL_SPAN_M,
                        lateral_center=float(baseline.PANDA_BASE_POS[0]),
                    )
                target_position = position_map.target(
                    frame["wrist_optical_m"], raw_pixel=frame["raw_keypoints_xy"][0]
                )
                camera_rotation = baseline.camera_registered_wrist_rotation(
                    frame["hand_world_relative_points"],
                    frame["raw_keypoints_xy"],
                    raw_rotation,
                    frame["intrinsics"],
                    frame["distortion_coeffs"],
                )
                target_quaternion = baseline.ee_quaternion_from_hand_frame(
                    camera_rotation
                )
                diagnostics = {}
                command = baseline._ik_arm_target(
                    robot,
                    link,
                    target_position,
                    target_quaternion,
                    arm,
                    diagnostics=diagnostics,
                    reference_arm=reference,
                )
                if command is not None:
                    jumps.append(float(np.max(np.abs(command - reference))))
                    reference = command
                    accepted += 1
                    robot.control_joint_positions(command, joint_indices=arm)
                else:
                    reason = diagnostics.get("reason", "unknown").split()[0]
                    reasons[reason] = reasons.get(reason, 0) + 1
                robot.control_joint_positions(
                    frame["gripper_target_m"], joint_indices=fingers
                )
                goal_axis = baseline.quat_to_rotmat_wxyz(target_quaternion)[:, 2]
                if index < 50 or index >= len(files) - 50:
                    old_axis = baseline.quat_to_rotmat_wxyz(frame["target_quat_wxyz"])[
                        :, 2
                    ]
                    first_last.append(
                        {
                            "frame": index,
                            "old_axis": old_axis.tolist(),
                            "new_axis": goal_axis.tolist(),
                        }
                    )
            count = (
                10
                if previous_time is None
                else max(
                    1, min(25, round((timestamp - previous_time) / baseline.SIM_DT))
                )
            )
            baseline.step_physics_batch(sim, count)
            actual_q = np.asarray(robot.get_dof_positions(arm).cpu()).reshape(-1)
            if previous_actual is not None:
                actual_jumps.append(float(np.max(np.abs(actual_q - previous_actual))))
            previous_actual = actual_q
            previous_time = timestamp
            if (
                np.isfinite(raw_rotation).all()
                and np.isfinite(frame["target_xyz"]).all()
            ):
                actual_axis = baseline.quat_to_rotmat_wxyz(
                    baseline._vector4(robot.get_link(link).get_quat())
                )[:, 2]
                angles.append(
                    float(
                        np.rad2deg(np.arccos(np.clip(goal_axis @ actual_axis, -1, 1)))
                    )
                )
                actual_position = baseline._vector3(robot.get_link(link).get_pos())
                target_positions.append(target_position)
                actual_positions.append(actual_position)
                position_errors.append(
                    float(np.linalg.norm(target_position - actual_position) * 1000)
                )
                if index < 50 or index >= len(files) - 50:
                    first_last[-1]["actual_axis"] = actual_axis.tolist()
        if index % 200 == 0:
            print(f"REPLAY frame={index}/{len(files)} accepted={accepted}", flush=True)
    result = {
        "session": str(folder),
        "frames": len(files),
        "accepted": accepted,
        "max_command_jump_degrees": float(np.rad2deg(max(jumps, default=0.0))),
        "axis_error_deg_p50_p95": np.percentile(angles, [50, 95]).tolist(),
        "position_error_mm_p50_p95": np.percentile(position_errors, [50, 95]).tolist(),
        "max_actual_joint_step_degrees": float(
            np.rad2deg(max(actual_jumps, default=0.0))
        ),
        "target_xyz_min_max": [
            np.min(target_positions, axis=0).tolist(),
            np.max(target_positions, axis=0).tolist(),
        ],
        "actual_xyz_min_max": [
            np.min(actual_positions, axis=0).tolist(),
            np.max(actual_positions, axis=0).tolist(),
        ],
        "rejected": reasons,
        "endpoint_axes": first_last,
    }
    print("REPLAY_RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    replay(parser.parse_args().folder)
