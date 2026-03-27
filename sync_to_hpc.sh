#!/bin/bash

# Configuration
REMOTE_HOST="hpc.create.kcl.ac.uk"
REMOTE_DIR="~/Kings_Final_Year_Project_Sync/"
LOCAL_DIR="./"

echo "Syncing local project to King's HPC..."

# We use rsync over SSH. 
# -a: archive mode (preserves permissions, times, etc)
# -v: verbose
# -z: compress file data during the transfer
# --exclude: ignore unnecessary files or large folders like .git or node_modules/venv
rsync -avz \
    --exclude '.git' \
    --exclude '.gemini' \
    --exclude '*.pyc' \
    --exclude '__pycache__' \
    --exclude '.DS_Store' \
    "$LOCAL_DIR" "$REMOTE_HOST:$REMOTE_DIR"

echo "Sync complete! Project is available at $REMOTE_DIR on the HPC."
