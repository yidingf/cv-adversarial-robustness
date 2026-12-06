#!/bin/bash
#SBATCH --job-name=cv-sabre-eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=06:00:00
#SBATCH --output=logs/eval-%j.log
set -euo pipefail
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export CV_SABRE_ASSETS_ROOT="$(realpath ..)"
mode=${1:-ablations}
if [[ $mode == shared ]]; then
    variant=full
elif [[ -v SLURM_ARRAY_TASK_ID ]]; then
    variants=(no_randomization no_coefficient_filter no_reconstruction)
    variant=${variants[$SLURM_ARRAY_TASK_ID]}
else
    variant=${1:?Pass a SABRE variant}
fi
nvidia-smi -L

evaluate() {
    local config=$1
    local output=$2
    local model=$3
    shift 3
    .venv-gpu/bin/python -u code/evaluate_sabre.py \
        --factory adversarial_models:make_sabre \
        --variant "$variant" \
        --model "$model" \
        --checkpoint-info 'Archived CIFAR-10 SABRE ResNet-18; SHA256 2229336db40dc6d5d64041e404763ea9953e94d841d1339aff2e3b403134358d; 0-1 RGB; internal mean (0.4914, 0.4822, 0.4465), std (0.2023, 0.1994, 0.2010); seed 2026; one native forward per score, ten internal variants where enabled.' \
        --test-batch "$CV_SABRE_ASSETS_ROOT/input/cifar10_test_batch" \
        --config "$config" --out "$output" --device cuda "$@"
}

if [[ $mode == shared ]]; then
    shards=(light eotpgd fab autoattack)
    shard=${shards[$SLURM_ARRAY_TASK_ID]}
    case "$shard" in
        light) attacks=(FGSM FFGSM BIM PGD MIFGSM TIFGSM APGD) ;;
        eotpgd) attacks=(EOTPGD) ;;
        fab) attacks=(FAB) ;;
        autoattack) attacks=(AutoAttack) ;;
    esac
    evaluate code/config/protocol.json "staging/shared/$shard" wavelet_preprocessing --attacks "${attacks[@]}"
    exit
fi

case "$variant" in
    full)
        evaluate code/config/adaptive.json results/adaptive/full wavelet_preprocessing --attacks BPDAEOT
        ;;
    no_randomization|no_coefficient_filter|no_reconstruction)
        evaluate code/config/adaptive.json "results/adaptive/$variant" "sabre_$variant"
        ;;
    *) printf 'Unknown variant: %s\n' "$variant" >&2; exit 2 ;;
esac
