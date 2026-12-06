#!/bin/bash
# Run from the run directory, the parent of code/. Assets are one level up.
#SBATCH --job-name=cv-sabre-ctx-check
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:40:00
#SBATCH --output=logs/ctx-check-%j.log
set -euo pipefail
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export CV_SABRE_ASSETS_ROOT="$(realpath ..)"
PYTHON=${SABRE_PYTHON:-.venv-gpu/bin/python}
nvidia-smi -L
(cd code && "$PYTHON" -B -m unittest test_context_bpda -v)
"$PYTHON" -u code/check_ctx.py \
    --test-batch "$CV_SABRE_ASSETS_ROOT/input/cifar10_test_batch" \
    --config code/config/protocol.json \
    --out results/check_ctx.json
