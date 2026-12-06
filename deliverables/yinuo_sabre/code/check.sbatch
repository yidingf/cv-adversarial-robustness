#!/bin/bash
#SBATCH --job-name=cv-sabre-check
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --time=00:35:00
#SBATCH --output=logs/check-%j.log
set -euo pipefail
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export CV_SABRE_ASSETS_ROOT="$(realpath ..)"
nvidia-smi -L
.venv-gpu/bin/python -u code/check_sabre.py \
    --test-batch "$CV_SABRE_ASSETS_ROOT/input/cifar10_test_batch" \
    --protocol code/config/protocol.json
