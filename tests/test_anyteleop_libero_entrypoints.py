"""File-path launchers resolve the RealSense scene, not their same-named wrapper."""

import subprocess
import sys
from pathlib import Path

import pytest

ENTRYPOINTS = sorted(
    (Path(__file__).resolve().parents[1] / "examples/teleop/anyteleop/libero").glob(
        "libero_*/*.py"
    )
)
ENTRYPOINTS = [path for path in ENTRYPOINTS if path.name != "__init__.py"]


@pytest.mark.parametrize(
    "entrypoint", ENTRYPOINTS, ids=lambda path: f"{path.parent.name}/{path.stem}"
)
def test_help_from_outside_repository(entrypoint, tmp_path):
    result = subprocess.run(
        [sys.executable, str(entrypoint), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout
