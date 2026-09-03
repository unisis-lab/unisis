"""Summarize Agent evaluation success across all scenes of one checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SCENE_FAMILIES = ("living_room", "meeting_room", "office")


def load_result(path: Path) -> tuple[int, int]:
    payload = json.loads(path.read_text())
    overall = payload.get("overall")
    if not isinstance(overall, dict):
        raise ValueError("missing overall result")
    successes = overall.get("successes")
    checked_episodes = overall.get("checked_episodes")
    if not isinstance(successes, int) or not isinstance(checked_episodes, int):
        raise ValueError("success is unavailable (was --check-agent enabled?)")
    return successes, checked_episodes


def scene_family(label: Path) -> str | None:
    """Return the configured scene family occurring in a result path."""
    return next(
        (
            family
            for family in SCENE_FAMILIES
            if any(
                part == family or part.endswith(f"_{family}") for part in label.parts
            )
        ),
        None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute the episode-weighted success rate for one checkpoint."
    )
    parser.add_argument(
        "checkpoint_dir",
        type=Path,
        help="Checkpoint output directory, e.g. output/eval/<agent-run>/010000.",
    )
    args = parser.parse_args()

    checkpoint_dir = args.checkpoint_dir.expanduser().resolve()
    if not checkpoint_dir.is_dir():
        raise NotADirectoryError(f"Checkpoint directory not found: {checkpoint_dir}")
    result_paths = sorted(checkpoint_dir.rglob("eval_info.json"))
    if not result_paths:
        raise FileNotFoundError(f"No eval_info.json found under {checkpoint_dir}")

    total_successes = 0
    total_checked = 0
    family_totals = {family: [0, 0, 0] for family in SCENE_FAMILIES}
    unclassified = [0, 0, 0]
    for path in result_paths:
        label = path.parent.relative_to(checkpoint_dir)
        try:
            successes, checked = load_result(path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"{label}: skipped ({exc})")
            continue
        total_successes += successes
        total_checked += checked
        totals = family_totals.get(scene_family(label), unclassified)
        totals[0] += successes
        totals[1] += checked
        totals[2] += 1
        rate = successes / checked if checked else 0.0
        print(f"{label}: {rate:.1%} ({successes}/{checked})")

    if not total_checked:
        raise RuntimeError("No checked episodes found in the discovered results.")
    print(
        f"total: {total_successes / total_checked:.1%} "
        f"({total_successes}/{total_checked}, "
        f"scenes={len(result_paths)})"
    )
    for family, (successes, checked, scenes) in family_totals.items():
        if checked:
            print(
                f"{family}: {successes / checked:.1%} "
                f"({successes}/{checked}, scenes={scenes})"
            )
    if unclassified[1]:
        successes, checked, scenes = unclassified
        print(
            f"unclassified: {successes / checked:.1%} "
            f"({successes}/{checked}, scenes={scenes})"
        )


if __name__ == "__main__":
    main()
