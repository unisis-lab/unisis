from types import SimpleNamespace

import pytest

from unisis.workflows.errors import WorkflowError
from unisis.workflows.storage import write_json
from unisis.workflows.visualization import visualize


def test_viewer_uses_recorded_dataset_identity(tmp_path, monkeypatch):
    write_json(tmp_path / "meta/info.json", {})
    write_json(
        tmp_path / "meta/harness.json", {"dataset": {"repo_id": "team/custom-task"}}
    )
    received = {}

    def dataset(repo_id, **options):
        received.update(repo_id=repo_id, **options)
        return SimpleNamespace(repo_id=repo_id)

    def view(data, **options):
        assert data.repo_id == "team/custom-task"
        assert options["episode_index"] == 2

    modules = {
        "rerun": object(),
        "lerobot.datasets.lerobot_dataset": SimpleNamespace(LeRobotDataset=dataset),
        "lerobot.scripts.lerobot_dataset_viz": SimpleNamespace(visualize_dataset=view),
    }
    monkeypatch.setattr(
        "unisis.workflows.visualization.require", lambda module, _: modules[module]
    )
    result = visualize(tmp_path, 2)
    assert result["repo_id"] == "team/custom-task"
    assert received["episodes"] == [2]
    assert received["root"] == tmp_path


def test_viewer_rejects_manifest_without_dataset_identity(tmp_path):
    write_json(tmp_path / "meta/info.json", {})
    write_json(tmp_path / "meta/harness.json", {"dataset": {}})
    with pytest.raises(WorkflowError, match="dataset.repo_id"):
        visualize(tmp_path, 0)
