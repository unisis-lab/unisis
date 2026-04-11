#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUNTIME_PATH_DEFAULT="${SCRIPT_DIR}/run.py"
RUNTIME_PATH="${RUNTIME_PATH:-${RUNTIME_PATH_DEFAULT}}"

cd "${REPO_ROOT}"
ARGS=(--runtime-path "${RUNTIME_PATH}")

python -m unisis.synthesis.generate "${ARGS[@]}" "$@"
