#!/bin/bash
#SBATCH --job-name=antigravity_test
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --time=00:05:00
#SBATCH --partition=cpu

echo "Starting Antigravity test job..."
echo "Running on node: $HOSTNAME"
echo "Current directory: $(pwd)"
sleep 10
echo "Test job finished successfully!"
