#!/bin/bash
#SBATCH --job-name=cv-sabre-audit
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=logs/audit-%j.log
set -euo pipefail
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
.venv-gpu/bin/python -B code/merge_shared_shards.py --root .
.venv-gpu/bin/python -B code/organize_results.py --root .
.venv-gpu/bin/python -B code/scripts/finalize_results.py results/wavelet_preprocessing --out shared_validation
{
    find results shared_validation -type f -print0 | sort -z | xargs -0 sha256sum
    sha256sum ablation_table.csv shared_worst_case.csv environment.txt
} > SHA256SUMS
sha256sum -c SHA256SUMS
