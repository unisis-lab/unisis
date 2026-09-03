"""Measure real RGB-D hand-stream stability without running Genesis."""
from __future__ import annotations

import argparse
import json
import socket
import time

import numpy as np

from unisis.utils.realsense_shadow_retarget import RelativeShadowPose, ShadowHandCalibration, StableShadowPose, retarget_shadow_hand


BONES = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20))


def percentile(values: np.ndarray, value: float) -> float:
    return float(np.percentile(values, value)) if values.size else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--hand", choices=("left", "right"), default="left")
    parser.add_argument("--seconds", type=float, default=12.0)
    args = parser.parse_args()
    receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    receiver.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    receiver.bind(("127.0.0.1", args.port))
    receiver.settimeout(0.5)
    points_frames: list[np.ndarray] = []
    quaternions: list[np.ndarray] = []
    joints: list[np.ndarray] = []
    stable_positions: list[np.ndarray] = []
    stable_quaternions: list[np.ndarray] = []
    stable_joints: list[np.ndarray] = []
    calibrator = RelativeShadowPose()
    stabilizer = StableShadowPose()
    started = time.monotonic()
    while time.monotonic() - started < args.seconds:
        try:
            raw, _ = receiver.recvfrom(65535)
        except TimeoutError:
            continue
        packet = json.loads(raw)
        points = np.asarray(packet.get("hands", {}).get(args.hand), dtype=float)
        if packet.get("source") != "realsense-depth" or points.shape != (21, 3):
            continue
        target = retarget_shadow_hand(points, ShadowHandCalibration())
        if target is None:
            continue
        points_frames.append(points)
        quaternions.append(target.rotation_wxyz)
        joints.append(np.asarray(list(target.joints.values()), dtype=float))
        stable = stabilizer.update(calibrator.update(target))
        if stable is not None:
            stable_positions.append(stable.position)
            stable_quaternions.append(stable.rotation_wxyz)
            stable_joints.append(np.asarray(list(stable.joints.values()), dtype=float))
    receiver.close()
    if len(points_frames) < 2:
        print(f"valid_frames={len(points_frames)}; no stability measurement possible")
        return
    points_array = np.asarray(points_frames)
    wrist_steps = np.linalg.norm(np.diff(points_array[:, 0], axis=0), axis=1) * 1000.0
    q = np.asarray(quaternions)
    q_dots = np.clip(np.abs(np.sum(q[1:] * q[:-1], axis=1)), 0.0, 1.0)
    rotation_steps = np.degrees(2.0 * np.arccos(q_dots))
    joint_steps = np.max(np.abs(np.diff(np.asarray(joints), axis=0)), axis=1)
    bone_lengths = np.stack([np.linalg.norm(points_array[:, end] - points_array[:, start], axis=1) for start, end in BONES], axis=1)
    bone_medians = np.median(bone_lengths, axis=0)
    relative_bone_error = np.abs(bone_lengths - bone_medians) / np.maximum(bone_medians, 1e-6)
    print(f"valid_frames={len(points_frames)} duration_s={time.monotonic() - started:.1f}")
    print(f"wrist_step_mm median={percentile(wrist_steps, 50):.1f} p95={percentile(wrist_steps, 95):.1f} max={percentile(wrist_steps, 100):.1f}")
    print(f"rotation_step_deg median={percentile(rotation_steps, 50):.1f} p95={percentile(rotation_steps, 95):.1f} max={percentile(rotation_steps, 100):.1f}")
    print(f"joint_step_rad median={percentile(joint_steps, 50):.2f} p95={percentile(joint_steps, 95):.2f} max={percentile(joint_steps, 100):.2f}")
    print(f"bone_relative_error median={percentile(relative_bone_error, 50):.2f} p95={percentile(relative_bone_error, 95):.2f} max={percentile(relative_bone_error, 100):.2f}")
    print(f"outliers wrist_gt_30mm={int(np.sum(wrist_steps > 30.0))} rotation_gt_20deg={int(np.sum(rotation_steps > 20.0))} bone_gt_30pct={int(np.sum(relative_bone_error > 0.30))}")
    stable_position_steps = np.linalg.norm(np.diff(np.asarray(stable_positions), axis=0), axis=1) * 1000.0
    stable_q = np.asarray(stable_quaternions)
    stable_q_dots = np.clip(np.abs(np.sum(stable_q[1:] * stable_q[:-1], axis=1)), 0.0, 1.0)
    stable_rotation_steps = np.degrees(2.0 * np.arccos(stable_q_dots))
    stable_joint_steps = np.max(np.abs(np.diff(np.asarray(stable_joints), axis=0)), axis=1)
    print(f"STABLE position_step_mm median={percentile(stable_position_steps, 50):.1f} p95={percentile(stable_position_steps, 95):.1f} max={percentile(stable_position_steps, 100):.1f}")
    print(f"STABLE rotation_step_deg median={percentile(stable_rotation_steps, 50):.1f} p95={percentile(stable_rotation_steps, 95):.1f} max={percentile(stable_rotation_steps, 100):.1f}")
    print(f"STABLE joint_step_rad median={percentile(stable_joint_steps, 50):.2f} p95={percentile(stable_joint_steps, 95):.2f} max={percentile(stable_joint_steps, 100):.2f}")


if __name__ == "__main__":
    main()
