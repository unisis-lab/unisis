#!/usr/bin/env bash
set -euo pipefail

# Pass scene selection and checkpoint arguments to the batch evaluator.
# Set CUDA_VISIBLE_DEVICES explicitly when selecting a GPU.
exec uv run --with "lerobot[smolvla]>=0.6.1" python -m examples.synthesis.eval.eval_smolvla_agent_batch "$@"
