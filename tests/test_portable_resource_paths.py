import os
import subprocess
from pathlib import Path

import pytest

from unisis.synthesis.parse_robogen_generated_file import (
    resolve_robogen_path,
    rewrite_urdf_mesh_paths,
)


ROOT = Path(__file__).resolve().parents[1]


def test_robogen_assets_use_explicit_root(tmp_path):
    asset = tmp_path / "mobility_vhacd.urdf"
    asset.write_text("<robot/>")
    assert resolve_robogen_path("mobility.urdf", str(tmp_path)) == str(asset)
    assert resolve_robogen_path(str(asset), "") == str(asset)
    with pytest.raises(ValueError, match="ROBOGEN_ROOT"):
        resolve_robogen_path("mobility.urdf", "")


def test_robogen_mesh_rewrite_uses_explicit_root(tmp_path):
    mesh = tmp_path / "mesh.obj"
    mesh.touch()
    robot_dir = tmp_path / "robot"
    robot_dir.mkdir()
    urdf = robot_dir / "robot.urdf"
    urdf.write_text('<robot><mesh filename="mesh.obj"/></robot>')
    rewritten = rewrite_urdf_mesh_paths(str(urdf), str(tmp_path))
    assert 'filename="../mesh.obj"' in Path(rewritten).read_text()
    with pytest.raises(ValueError, match="ROBOGEN_ROOT"):
        rewrite_urdf_mesh_paths(str(urdf), "")


@pytest.mark.parametrize("external_tracker, expected_code", [("0", 1), ("1", 0)])
def test_tracker_without_personal_path(external_tracker, expected_code):
    env = dict(os.environ, MSTELEOP_TRACKER="", MSTELEOP_NO_TRACKER=external_tracker)
    result = subprocess.run(
        ["bash", "-c", 'source "$1"; msteleop_start_tracker_if_needed', "bash",
         str(ROOT / "examples/teleop/realsense/_msteleop_tracker.sh")],
        env=env, capture_output=True, text=True, timeout=5,
    )
    assert result.returncode == expected_code, result.stderr
    assert "MSTELEOP" in result.stderr
