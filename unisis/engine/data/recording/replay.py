"""Shared replay access to official LeRobot datasets and episode metadata."""

from pathlib import Path


def load_dataset(repo_id: str, root: str | Path | None = None):
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as exc:
        raise RuntimeError(
            "LeRobot is required to replay this dataset. Install the project "
            "dependencies that provide lerobot, then rerun this script."
        ) from exc

    return LeRobotDataset(
        repo_id,
        root=Path(root).expanduser() if root is not None else None,
        download_videos=False,
        video_backend="pyav",
    )


def episode_bounds(dataset, episode_index: int) -> tuple[int, int]:
    """Return global frame bounds for an unfiltered dataset."""
    if dataset.episodes is not None:
        raise ValueError("Episode bounds require an unfiltered dataset")
    if (
        not isinstance(episode_index, int)
        or not 0 <= episode_index < dataset.meta.total_episodes
    ):
        raise ValueError(f"Episode index out of range: {episode_index}")
    try:
        row = dataset.meta.episodes[episode_index]
        start, end = int(row["dataset_from_index"]), int(row["dataset_to_index"])
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(
            "Could not resolve episode bounds from LeRobot metadata"
        ) from exc
    if int(row["episode_index"]) != episode_index or not 0 <= start < end <= len(
        dataset
    ):
        raise ValueError(
            f"Invalid frame range for episode {episode_index}: {start}..{end}"
        )
    return start, end


def matching_task_episode(dataset, *, task_text: str, task_episode_index: int) -> int:
    """Use LeRobot's metadata filter rather than guessing legacy metadata shapes."""
    if not isinstance(task_episode_index, int) or task_episode_index < 0:
        raise ValueError("task_episode_index must be a nonnegative integer")
    try:
        matches = dataset.meta.filter_episodes(
            lambda episode: task_text in episode["tasks"],
            candidates=dataset.episodes,
        )
    except (KeyError, TypeError) as exc:
        raise RuntimeError(
            "Invalid episode task metadata; use --episode-index instead"
        ) from exc
    if task_episode_index >= len(matches):
        raise ValueError(
            f"No matching task episode: task={task_text!r}, "
            f"index={task_episode_index}, matches={matches}"
        )
    return matches[task_episode_index]
