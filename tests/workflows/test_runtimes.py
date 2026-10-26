import pytest

from unisis.workflows.errors import WorkflowError
from unisis.workflows.runtimes import discover_profiles, profile_path


def test_runtime_profiles_are_discovered_without_builtin_names(tmp_path, monkeypatch):
    monkeypatch.setenv("UNISIS_RUNTIME_ROOT", str(tmp_path))
    profile = tmp_path / "another-engine-v2"
    profile.mkdir()
    (profile / "pyproject.toml").write_text(
        '[tool.unisis.runtime]\ncapabilities = ["eval"]\n'
    )
    assert discover_profiles()[profile.name]["locked"] is False
    with pytest.raises(WorkflowError, match="uv.lock"):
        profile_path(profile.name)
    (profile / "uv.lock").write_text("version = 1\n")
    assert profile_path(profile.name, "eval") == profile
    with pytest.raises(WorkflowError, match="does not declare"):
        profile_path(profile.name, "policy")
    with pytest.raises(WorkflowError, match="directory"):
        profile_path("../outside")
