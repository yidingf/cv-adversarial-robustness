#!/usr/bin/env bash
# Submit from the run directory (the parent of code/); its parent is the asset root.
#SBATCH --job-name=cv-at2021-corr
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=6
#SBATCH --mem=6G
#SBATCH --time=00:45:00
#SBATCH --output=logs/at2021-%j.log
set -euo pipefail
run_dir="$PWD"
assets_root="$(dirname "$run_dir")"
python="$assets_root/.venv/bin/python"
dec2_raw="${DEC2_RAW:?Set DEC2_RAW to the Dec 2 raw/ folder}"

printf 'job=%s host=%s cpu_threads=%s\n' "$SLURM_JOB_ID" "$(hostname)" "$SLURM_CPUS_PER_TASK"
"$python" -c 'import sys, torch, numpy; print("python", sys.version.split()[0], "torch", torch.__version__, "numpy", numpy.__version__)'

# Gate 1: the Dec 2 AT reference must reproduce exactly.
"$python" -u code/reproduce_dec2_at.py --assets-root "$assets_root" --dec2-raw "$dec2_raw"

# Main run: Liam's AT checkpoint on the same 30,000 inputs.
"$python" -u code/run_at2021.py --assets-root "$assets_root" \
    --checkpoint "$run_dir/checkpoint/Addepalli2021Towards_RN18.pt" \
    --output "$run_dir/results/at2021_full.csv"
