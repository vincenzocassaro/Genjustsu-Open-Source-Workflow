#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# == 1 ]] || { echo 'Usage: bash experiments/run-vace.sh runs/NEW_REVIEWED_JOB' >&2; exit 1; }
command -v sandbox-exec >/dev/null || { echo 'macOS sandbox-exec is required.' >&2; exit 1; }
export VACE_NETWORK_DENIED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONUNBUFFERED=1
exec sandbox-exec -p '(version 1)(allow default)(deny network*)' \
  "$PWD/.venv-vace/bin/python" "$PWD/experiments/vace_trial.py" infer "$1"
