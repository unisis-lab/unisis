#!/usr/bin/env bash
# Mirror ego-human-demonstration/install_native_demo_nopasswd.sh for the
# Unisis AnyTeleop PCB baseline (passwordless sudo for RealSense USB power).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
PY="$ROOT/.venv/bin/python"
DEMO="$ROOT/examples/teleop/anyteleop/anyteleop_realsense_franka_genesis_pcb_cylinder.py"
USER_NAME="$(whoami)"
SUDOERS_FILE="/etc/sudoers.d/unisis-anyteleop-realsense"

RULE="$USER_NAME ALL=(ALL) NOPASSWD: $PY $DEMO"

echo "Allow passwordless sudo for AnyTeleop RealSense baseline only:"
echo "  $RULE"
echo "$RULE" | sudo tee "$SUDOERS_FILE" >/dev/null
sudo chmod 440 "$SUDOERS_FILE"
sudo visudo -cf "$SUDOERS_FILE"

echo "Done. Use: bash $ROOT/examples/teleop/anyteleop/run_anyteleop_realsense_franka_genesis_pcb_cylinder.sh"
