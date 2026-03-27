#!/bin/bash
# ============================================================
# GitHub Setup Script — King's Final Year Project
# Run this directly in YOUR Mac terminal (not via automation)
# Make sure GITHUB_TOKEN is already exported in your terminal
# ============================================================

set -e

PROJECT_DIR="/Users/v1cky1611/Documents/King's final year project"
cd "$PROJECT_DIR"

# Clean up any partial git init
rm -rf .git

# Initialize fresh
git init
git config user.email "k25033735@kcl.ac.uk"
git config user.name "V1cky16112003"

# Set remote (uses your GITHUB_TOKEN env var)
git remote add origin "https://V1cky16112003:${GITHUB_TOKEN}@github.com/V1cky16112003/Kings-final-year-project.git"

# Stage all code
git add .

# Commit
git commit -m "Initial commit: MAET exact replication (SEED-VII paper)

- src/models/maet/: Exact replication of official MAET GitHub code
  - multi_view_embedding.py: view-specific sigmoid gating
  - transformer_blocks.py: DropPath, layer scale (gamma), BEiT-style attention
  - maet.py: separate EEG/Eye CLS tokens, Fusion class, trunc_normal_ init
- train_maet.py: 4-fold subject-dependent CV, AdamW + cosine warmup
- configs/maet_seed_vii.yaml: paper-exact hyperparameters
- scripts/train_maet.slurm: KCL Rosalind nmes_gpu partition"

# Push
git branch -M main
git push -u origin main

echo ""
echo "✅ Code pushed to: https://github.com/V1cky16112003/Kings-final-year-project"
