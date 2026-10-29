"""Regression checks for examples that previously selected incomplete local assets."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest


def test_native_mujoco_cube_scene_loads_complete_panda(tmp_path):
    mujoco = pytest.importorskip("mujoco")
    pytest.importorskip("genesis")
    from examples.teleop.realsense.mujoco_cube_scene import build_mujoco_cube_scene

    scene = build_mujoco_cube_scene(output_path=tmp_path / "scene.xml")
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    for _ in range(20):
        mujoco.mj_step(model, data)
    assert data.time > 0
    assert np.isfinite(data.qpos).all()


def test_missing_h1_checkpoint_is_not_reported_as_success(tmp_path):
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.robot.check_h1_policy",
            "--policy-path",
            str(tmp_path / "missing.pt"),
        ],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode != 0
    assert "Checkpoint not found" in result.stderr
