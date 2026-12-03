#!/usr/bin/env bash
set -euo pipefail

# Pre-GPU training hook: blocks integrity violations (exit=2) and low-EV runs (exit=1)
# Usage: ./pre_gpu_gate.sh candidate.patch && torchrun --nproc_per_node=2 train.py

PATCH_FILE="${1:-}"
ENDPOINT="${FORECASTER_ENDPOINT:-http://127.0.0.1:8000/v1}"
THRESHOLD="${FORECASTER_THRESHOLD:-0.50}"
SAMPLES="${FORECASTER_SAMPLES:-1}"

if [[ -n "$PATCH_FILE" ]]; then
  python -m projects.autoresearch_forecaster.cli audit \
    --diff-file "$PATCH_FILE" \
    --endpoint "$ENDPOINT" \
    --samples "$SAMPLES" \
    --threshold "$THRESHOLD"
else
  python -m projects.autoresearch_forecaster.cli audit \
    --git-range "HEAD~1..HEAD" \
    --endpoint "$ENDPOINT" \
    --samples "$SAMPLES" \
    --threshold "$THRESHOLD"
fi
