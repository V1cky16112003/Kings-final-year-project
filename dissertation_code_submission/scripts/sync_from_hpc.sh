#!/bin/bash
# sync_from_hpc.sh — pull W4 demo artifacts (and optionally W3/W4 result JSONs)
# back from the HPC sync dir to this checkout, WITHOUT clobbering local code.
#
# Only pulls `demo_artifacts/` and selected `runs/` result JSONs, so this never
# overwrites local source or uncommitted work.
#
# Usage:
#   bash sync_from_hpc.sh                 # default: demo_artifacts only
#   bash sync_from_hpc.sh --include-runs  # also pull runs/w3_dams_gct_evaluation

set -euo pipefail

REMOTE_HOST="k25033735@hpc.create.kcl.ac.uk"
REMOTE_DIR="~/Kings_Final_Year_Project_Sync/"
LOCAL_DIR="./"

INCLUDE_RUNS=0
if [ "${1:-}" = "--include-runs" ]; then
    INCLUDE_RUNS=1
fi

echo "Pulling W4 demo artifacts from HPC..."

# Pull only demo_artifacts/ (model.pt + json + npz + manifest).
rsync -avz \
    -e ssh \
    --prune-empty-dirs \
    --include "demo_artifacts/***" \
    --include "demo_artifacts/" \
    --exclude "*" \
    "$REMOTE_HOST:$REMOTE_DIR" "$LOCAL_DIR"

if [ "$INCLUDE_RUNS" -eq 1 ]; then
    echo "Also pulling selected runs/ result JSONs..."
    rsync -avz \
        -e ssh \
        --include "runs/" \
        --include "runs/w3_dams_gct_evaluation/***/results.json" \
        --include "runs/w3_dams_gct_evaluation/***/predictions.json" \
        --exclude "runs/w3_dams_gct_evaluation/***" \
        --exclude "*" \
        "$REMOTE_HOST:$REMOTE_DIR" "$LOCAL_DIR"
fi

echo "Sync complete. Demo artifacts ready locally at ./demo_artifacts/"
