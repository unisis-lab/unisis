#!/usr/bin/env bash

set -euo pipefail

# Default values. Pass a scene and time to override them when launching.
SCENE="${1:-011_meeting_room}"
TIME="${2:-2.5}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"

mkdir -p "${REPO_ROOT}/output/Paper/Figure5"

for camera in wrist front; do
    ffmpeg -hide_banner -loglevel error \
        -ss "${TIME}" \
        -i "${REPO_ROOT}/output/agent_datasets/paper_data/${SCENE}/videos/observation.images.${camera}/chunk-000/file-002.mp4" \
        -frames:v 1 \
        -n "${REPO_ROOT}/output/Paper/Figure5/${SCENE}_${TIME}_${camera}.png"
done
