"""
Run H1 policy standalone: no simulation connection, only load motion.pt, construct 41-dim obs, forward N steps and print action.
Used to confirm if policy loads correctly and has non-zero output.
Usage: python -m examples.robot.check_h1_policy
"""

import argparse
import os
import sys

# Project root
_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _root not in sys.path:
    sys.path.insert(0, _root)

import numpy as np

from examples.robot.runners.h1_policy_runner import (
    ACTION_SCALE,
    CMD_SCALE,
    CONTROL_DT,
    DEFAULT_H1_LEG_10,
    OBS_SCALE_ANG_VEL,
    OBS_SCALE_DOF_POS,
    OBS_SCALE_DOF_VEL,
    PHASE_PERIOD,
    H1PolicyRunner,
)

POLICY_PATH = os.path.join(_root, "assets", "h1_policies", "motion.pt")


def main():
    parser = argparse.ArgumentParser(
        description="Check an H1 checkpoint on synthetic observations."
    )
    parser.add_argument("--policy-path", default=POLICY_PATH)
    args = parser.parse_args()
    policy_path = os.path.abspath(os.path.expanduser(args.policy_path))
    if not os.path.isfile(policy_path):
        parser.error(f"Checkpoint not found: {policy_path}; provide --policy-path")
    print(f"[INFO] Loading policy: {policy_path}")
    runner = H1PolicyRunner(policy_path, default_height=1.0)
    policy = runner._policy
    print(f"[INFO] Policy type: {type(policy).__name__}, callable: {callable(policy)}")
    if hasattr(policy, "reset_memory"):
        try:
            policy.reset_memory()
            print("[INFO] reset_memory() called")
        except Exception as e:
            print(f"[WARNING] reset_memory: {e}")

    # Construct 41-dim obs: standing pose + zero velocity command, consistent with _build_obs_41
    def build_obs(
        step: int, cmd_vx: float = 0.0, cmd_vy: float = 0.0, cmd_yaw: float = 0.0
    ):
        phase = (step * CONTROL_DT) % PHASE_PERIOD / PHASE_PERIOD
        ang_vel = np.zeros(3, dtype=np.float32)
        gravity = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        commands = np.array([cmd_vx, cmd_vy, cmd_yaw], dtype=np.float32)
        dof_pos_10 = DEFAULT_H1_LEG_10.copy()
        dof_vel_10 = np.zeros(10, dtype=np.float32)
        last_actions = np.zeros(
            10, dtype=np.float32
        )  # First step is 0, subsequent steps use previous action
        cmd_scaled = (commands[:3] * CMD_SCALE).astype(np.float32)
        ang_vel_scaled = (ang_vel * OBS_SCALE_ANG_VEL).astype(np.float32)
        dof_pos_rel = ((dof_pos_10 - DEFAULT_H1_LEG_10) * OBS_SCALE_DOF_POS).astype(
            np.float32
        )
        dof_vel_scaled = (dof_vel_10 * OBS_SCALE_DOF_VEL).astype(np.float32)
        sin_phase = np.array([np.sin(2 * np.pi * phase)], dtype=np.float32)
        cos_phase = np.array([np.cos(2 * np.pi * phase)], dtype=np.float32)
        obs = np.concatenate(
            [
                ang_vel_scaled[:3],
                gravity[:3],
                cmd_scaled[:3],
                dof_pos_rel,
                dof_vel_scaled,
                last_actions,
                sin_phase,
                cos_phase,
            ]
        )
        return np.resize(obs, 41).astype(np.float32)

    import torch

    n_steps = 30
    cmd_vx = 0.3  # Give a bit of forward command, policy more likely to move
    last_actions = np.zeros(10, dtype=np.float32)
    print(
        f"\n[INFO] Running {n_steps} steps (cmd_vx={cmd_vx}), obs=standing + cmd...\n"
    )
    for step in range(n_steps):
        # Use previous action as last_actions (consistent with runner)
        phase = (step * CONTROL_DT) % PHASE_PERIOD / PHASE_PERIOD
        ang_vel = np.zeros(3, dtype=np.float32)
        gravity = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        commands = np.array([cmd_vx, 0.0, 0.0], dtype=np.float32)
        dof_pos_10 = DEFAULT_H1_LEG_10.copy()
        dof_vel_10 = np.zeros(10, dtype=np.float32)
        cmd_scaled = (commands[:3] * CMD_SCALE).astype(np.float32)
        ang_vel_scaled = (ang_vel * OBS_SCALE_ANG_VEL).astype(np.float32)
        dof_pos_rel = ((dof_pos_10 - DEFAULT_H1_LEG_10) * OBS_SCALE_DOF_POS).astype(
            np.float32
        )
        dof_vel_scaled = (dof_vel_10 * OBS_SCALE_DOF_VEL).astype(np.float32)
        sin_phase = np.array([np.sin(2 * np.pi * phase)], dtype=np.float32)
        cos_phase = np.array([np.cos(2 * np.pi * phase)], dtype=np.float32)
        obs = np.concatenate(
            [
                ang_vel_scaled[:3],
                gravity[:3],
                cmd_scaled[:3],
                dof_pos_rel,
                dof_vel_scaled,
                last_actions,
                sin_phase,
                cos_phase,
            ]
        )
        obs = np.resize(obs, 41).astype(np.float32)
        obs_t = torch.from_numpy(obs).float().unsqueeze(0)
        with torch.no_grad():
            out = policy(obs_t)
        action = out[0] if isinstance(out, (tuple, list)) else out
        action = action.cpu().numpy().flatten()[:10]
        last_actions[:] = action
        target = DEFAULT_H1_LEG_10 + action * ACTION_SCALE
        if step < 5 or step % 10 == 0 or step == n_steps - 1:
            print(
                f"  step {step:2d}  action={action.round(4).tolist()}  target_leg(rad)={target.round(4).tolist()}"
            )
    print(
        "\n[INFO] If action is not all zeros, policy is producing output. Re-run demo with this .pt."
    )


if __name__ == "__main__":
    main()
