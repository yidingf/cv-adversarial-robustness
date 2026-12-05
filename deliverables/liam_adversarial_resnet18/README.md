# Adversarially Trained ResNet-18 — Evaluation Results

**Contributor:** Liam Wang

## Model

This experiment uses the adversarially trained ResNet-18 model `Addepalli2021Towards_RN18` from RobustBench, evaluated on CIFAR-10 under an L-infinity threat model.

The model accepts RGB images in the range [0, 1]. No additional input normalization is applied outside the loaded model.

The model checkpoint was downloaded using RobustBench and is not included in this repository.

**Checkpoint SHA256:**

`5F306C8140E7C4061E8BF2A2D2B093DF2BB67CDB8C655FAB7FC1D9BF26ACE8F7`

## Evaluation Setup

The experiments use the shared evaluation framework and the configuration in `config/protocol.json`.

- Dataset: CIFAR-10
- Clean evaluation: 10,000 test images
- Adversarial evaluation: 1,000 fixed test images
- Threat model: Untargeted L-infinity
- Perturbation budget: 8/255
- Batch size: 32
- Random seed: 2026
- Attacks: FGSM, FFGSM, BIM, PGD, EOT-PGD, MI-FGSM, TI-FGSM, APGD, FAB, and AutoAttack

## Results

| Metric | Accuracy |
|---|---:|
| Clean Accuracy | 80.23% |
| Subset Clean Accuracy | 80.30% |
| FGSM | 62.40% |
| FFGSM | 65.30% |
| BIM | 59.80% |
| PGD | 60.00% |
| EOT-PGD | 60.00% |
| MI-FGSM | 60.30% |
| TI-FGSM | 61.10% |
| APGD | 59.30% |
| FAB | 55.30% |
| AutoAttack | 54.80% |
| **Worst-case Robust Accuracy** | **54.60%** |

Worst-case robust accuracy is calculated by checking whether each image remains correctly classified under all ten evaluated attacks.

## Files

The `run/` directory contains the merged evaluation metadata, per-attack summary, per-image outcomes, and completion marker.

The `summary/` directory contains the aggregated results table and comparison plot generated using the shared `summarize.py` script.

All ten attacks were evaluated on the same test subset. The per-image results were checked for consistency before merging.