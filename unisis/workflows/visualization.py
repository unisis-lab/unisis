from pathlib import Path

from .errors import WorkflowError, require
from .storage import dataset_manifest_path, read_json


def visualize(dataset_path: Path, episode: int, output: Path | None = None):
    """Reuse LeRobot's local Rerun viewer or export; never upload data."""
    if episode < 0:
        raise WorkflowError("invalid_input", "episode must be nonnegative")
    root = dataset_path.resolve()
    if not (root / "meta/info.json").is_file():
        raise WorkflowError(
            "invalid_dataset", "Expected a local LeRobot dataset directory"
        )
    manifest_path = dataset_manifest_path(root)
    repo_id = "local/unisis"
    if manifest_path.is_file():
        manifest = read_json(manifest_path)
        repo_id = manifest.get("dataset", {}).get("repo_id")
        if not isinstance(repo_id, str) or not repo_id.strip():
            raise WorkflowError(
                "invalid_dataset", "Dataset manifest needs dataset.repo_id"
            )
    require("rerun", "viz")
    datasets = require("lerobot.datasets.lerobot_dataset", "dataset")
    module = require("lerobot.scripts.lerobot_dataset_viz", "viz")
    dataset = datasets.LeRobotDataset(
        repo_id, root=root, episodes=[episode], video_backend="pyav"
    )
    if output:
        output = output.resolve()
        try:
            output.mkdir(parents=True, exist_ok=False)
        except FileExistsError as exc:
            raise WorkflowError(
                "output_exists", f"Output directory already exists: {output}"
            ) from exc
    path = module.visualize_dataset(
        dataset,
        episode_index=episode,
        mode="local",
        save=output is not None,
        output_dir=output,
    )
    if path:
        require("rerun", "viz").get_global_data_recording().flush()
        if not path.is_file() or not path.stat().st_size:
            raise WorkflowError(
                "visualization_failed", "LeRobot did not create a Rerun recording"
            )
    return {
        "dataset": str(root),
        "repo_id": repo_id,
        "episode": episode,
        "viewer": "lerobot/rerun",
        "recording": str(path) if path else None,
    }
