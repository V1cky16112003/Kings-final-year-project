#!/bin/bash
# Install script for DAMS-GCT Python Environment on KCL HPC
echo "Loading Anaconda module..."
module load anaconda3/2022.10-gcc-13.2.0

echo "Creating 'emotion_env' conda environment with Python 3.10..."
conda create -n emotion_env python=3.10 -y

echo "Activating 'emotion_env'..."
source /software/spackages_v0_21_prod/apps/linux-ubuntu22.04-zen2/gcc-13.2.0/anaconda3-2022.10-5wy43yh5crcsmws4afls5thwoskzarhe/etc/profile.d/conda.sh
conda activate emotion_env

echo "Installing PyTorch for CUDA 11.8 (KCL CREATE recommendation)..."
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y

echo "Installing standard data science libraries..."
pip install numpy pandas scipy scikit-learn matplotlib pyyaml tqdm jupyterlab openpyxl mne

echo "Environment installation complete! You now have 'emotion_env' ready for SLURM."
