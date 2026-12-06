#!/bin/bash
# Run from the run directory, the parent of code/. Assets are one level up.
# Submit with --array=0-2 (full, no_randomization, no_coefficient_filter).
#SBATCH --job-name=cv-sabre-ctx-eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=01:30:00
#SBATCH --output=logs/ctx-eval-%A_%a.log
set -euo pipefail
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export CV_SABRE_ASSETS_ROOT="$(realpath ..)"
PYTHON=${SABRE_PYTHON:-.venv-gpu/bin/python}
variants=(full no_randomization no_coefficient_filter)
variant=${variants[$SLURM_ARRAY_TASK_ID]}
if [[ $variant == full ]]; then model=wavelet_preprocessing; else model="sabre_$variant"; fi
nvidia-smi -L
"$PYTHON" -u code/evaluate_sabre.py \
    --factory adversarial_models:make_sabre \
    --variant "$variant" \
    --model "$model" \
    --checkpoint-info 'Archived CIFAR-10 SABRE ResNet-18; SHA256 2229336db40dc6d5d64041e404763ea9953e94d841d1339aff2e3b403134358d; 0-1 RGB; internal mean (0.4914, 0.4822, 0.4465), std (0.2023, 0.1994, 0.2010); seed 2026; one native forward per score, ten internal variants where enabled.' \
    --test-batch "$CV_SABRE_ASSETS_ROOT/input/cifar10_test_batch" \
    --config code/config/adaptive_ctx.json \
    --out "results/adaptive_ctx/$variant" \
    --device cuda --attacks BPDAEOTCTX
