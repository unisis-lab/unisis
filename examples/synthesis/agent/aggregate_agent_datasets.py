"""Aggregate multiple local Agent recordings into one LeRobot dataset.

Example:
    uv run python examples/synthesis/agent/aggregate_agent_datasets.py \
        record_data/task_01 \
        record_data/task_02 \
        --output-repo-id record_data/agent_10_tasks \
        --dataset-root outputs/agent_datasets

The source datasets are left unchanged.  LeRobot rewrites episode, frame, task,
data, and video indices into a new dataset that can be passed directly to
``lerobot-train``.
"""

from __future__ import annotations

import argparse
import inspect
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASET_ROOT = Path("outputs") / "agent_datasets"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate local Agent LeRobot datasets into one dataset."
    )
    parser.add_argument(
        "source_repo_ids",
        nargs="+",
        help=(
            "Source repo ids under --dataset-root, for example "
            "record_data/task_01 record_data/task_02."
        ),
    )
    parser.add_argument(
        "--output-repo-id",
        required=True,
        help="Repo id for the aggregated dataset under --dataset-root.",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help=(
            "Common root containing source datasets and receiving the output "
            "dataset. Defaults to outputs/agent_datasets."
        ),
    )
    parser.add_argument(
        "--no-concatenate-videos",
        action="store_true",
        help="Copy source video files separately instead of concatenating them.",
    )
    parser.add_argument(
        "--no-concatenate-data",
        action="store_true",
        help="Copy source parquet files separately instead of concatenating them.",
    )
    return parser.parse_args()


def resolve_repo_path(path: str | Path) -> Path:
    resolved = Path(path).expanduser()
    if not resolved.is_absolute():
        resolved = REPO_ROOT / resolved
    return resolved.resolve()


def validate_repo_id(repo_id: str, *, argument: str) -> str:
    normalized = repo_id.strip().strip("/")
    path = Path(normalized)
    if not normalized or path.is_absolute() or ".." in path.parts:
        raise ValueError(
            f"{argument} must be a non-empty relative repo id without '..': {repo_id!r}"
        )
    return normalized


def load_aggregate_api():
    try:
        from lerobot.datasets.aggregate import aggregate_datasets
        from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    except ImportError as exc:
        raise ImportError(
            "Dataset aggregation requires LeRobot. Install the project train "
            "dependencies before running this command."
        ) from exc
    return aggregate_datasets, LeRobotDatasetMetadata


def supported_parameters(func: Any) -> set[str] | None:
    """Return accepted keyword names, or None when **kwargs accepts everything."""
    signature = inspect.signature(func)
    if any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    ):
        return None
    return set(signature.parameters)


def main() -> None:
    args = parse_args()
    dataset_root = resolve_repo_path(args.dataset_root)
    source_repo_ids = [
        validate_repo_id(repo_id, argument="source repo id")
        for repo_id in args.source_repo_ids
    ]
    output_repo_id = validate_repo_id(
        args.output_repo_id,
        argument="--output-repo-id",
    )

    if len(source_repo_ids) < 2:
        raise ValueError("At least two source repo ids are required.")
    if len(set(source_repo_ids)) != len(source_repo_ids):
        raise ValueError("Source repo ids must be unique.")
    if output_repo_id in source_repo_ids:
        raise ValueError("The output repo id cannot also be a source repo id.")

    source_roots = [(dataset_root / repo_id).resolve() for repo_id in source_repo_ids]
    missing_roots = [root for root in source_roots if not root.is_dir()]
    if missing_roots:
        formatted = "\n".join(f"  - {root}" for root in missing_roots)
        raise FileNotFoundError(f"Source dataset directories not found:\n{formatted}")

    output_root = (dataset_root / output_repo_id).resolve()
    if output_root.exists():
        raise FileExistsError(
            f"Output dataset already exists: {output_root}\n"
            "Choose a different --output-repo-id or remove the old output explicitly."
        )

    aggregate_datasets, metadata_cls = load_aggregate_api()
    print(f"[aggregate_agent_datasets] dataset_root={dataset_root}")
    for repo_id, root in zip(source_repo_ids, source_roots, strict=True):
        print(f"[aggregate_agent_datasets] source={repo_id} root={root}")
    print(
        f"[aggregate_agent_datasets] output={output_repo_id} root={output_root}",
        flush=True,
    )

    aggregate_kwargs = {
        "repo_ids": source_repo_ids,
        "roots": source_roots,
        "aggr_repo_id": output_repo_id,
        "aggr_root": output_root,
    }
    optional_kwargs = {
        "concatenate_videos": not args.no_concatenate_videos,
        "concatenate_data": not args.no_concatenate_data,
    }
    parameters = supported_parameters(aggregate_datasets)
    if parameters is None:
        aggregate_kwargs.update(optional_kwargs)
    else:
        unsupported_requested = [
            name
            for name, enabled in (
                ("concatenate_videos", args.no_concatenate_videos),
                ("concatenate_data", args.no_concatenate_data),
            )
            if enabled and name not in parameters
        ]
        if unsupported_requested:
            names = ", ".join(
                f"--no-{name.replace('_', '-')}" for name in unsupported_requested
            )
            raise ValueError(
                "The installed LeRobot version does not support: "
                f"{names}. Omit these options or upgrade LeRobot."
            )
        aggregate_kwargs.update(
            {key: value for key, value in optional_kwargs.items() if key in parameters}
        )

    aggregate_datasets(**aggregate_kwargs)

    metadata = metadata_cls(output_repo_id, root=output_root)
    print(
        "[aggregate_agent_datasets] completed "
        f"episodes={metadata.total_episodes} frames={metadata.total_frames} "
        f"tasks={len(metadata.tasks)}"
    )
    print("[aggregate_agent_datasets] train with:")
    print(
        "  lerobot-train "
        f"--dataset.repo_id={output_repo_id} "
        f"--dataset.root={output_root} ..."
    )


if __name__ == "__main__":
    main()
