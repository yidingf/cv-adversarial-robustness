# SABRE CIFAR-10 final results

**Main finding.** SABRE's high accuracy under the shared gradient attacks comes from gradient masking. A corrected BPDA+EOT attack (`BPDAEOTCTX`) reduces SABRE to **0.0%** on the 1,000 shared attack images. The clean and common-corruption results do not change.

| SABRE configuration | Clean (1,000 images) | PGD | Dec 5 BPDA+EOT | Dec 6 `BPDAEOTCTX` |
| --- | ---: | ---: | ---: | ---: |
| Full SABRE | 93.2% | 93.2% | 93.2% | **0.0%** |
| Input randomization off | 93.3% | 93.3% | 93.3% | **0.0%** |
| Coefficient filtering off | 93.0% | 93.0% | 93.0% | **0.0%** |
| Reconstruction bypassed | 86.3% | 0.1% | 0.2% | not applicable |

For full SABRE, worst-case accuracy over the ten shared attacks is 24.2%. With `BPDAEOTCTX` added, it is 0/1,000 (95% Clopper-Pearson upper bound 0.37%). Report 0.0% as SABRE's adversarial accuracy.

## Shared adversarial evaluation

Use `results/wavelet_preprocessing` as the SABRE input to the group finalizer. It contains the metadata, ten attack summaries, all 10,000 attack-by-image records, and the completion marker. The 10,000-image clean accuracy is 92.73%. On the 1,000-image attack subset, clean accuracy is 93.2%, AutoAttack accuracy is 24.6%, and the ten-attack worst-case accuracy is 24.2%. Worst-case accuracy requires a correct prediction on the clean image and under every attack.

The evaluation uses the archived CIFAR-10 SABRE ResNet-18 checkpoint with SHA-256 `2229336db40dc6d5d64041e404763ea9953e94d841d1339aff2e3b403134358d`. It follows the shared protocol with seed 2026 and an L-infinity budget of 8/255. Each score uses one native forward draw. Configurations with input randomization enabled use ten internal variants per forward. The runs used PyTorch 2.7.1+cu118 and TorchAttacks 3.5.1.

## Why the shared gradient attacks fail

Under FGSM, FFGSM, BIM, PGD, EOT-PGD, MI-FGSM and TI-FGSM, SABRE keeps 93.2%. No correct image becomes wrong, and 65 to 68 of the 68 wrong images become correct. FAB also leaves 93.2%. Only APGD (85.5%) and AutoAttack (24.6%) cause failures. An attack that follows a useful gradient does not make wrong images correct, so these attacks receive a misleading gradient.

The cause is in the reconstruction network (`DenoisingCNN`). It receives nine input channels: the processed image and two context images. SABRE makes each context image with a one-step attack on a detached copy of the input. Six of the nine channels therefore pass no gradient back to the input. The Dec 5 BPDA+EOT replaced only the wavelet transform with the identity, so it still missed this path.

## Corrected attack: `BPDAEOTCTX`

- **Schedule.** Same as BPDA+EOT: 40 steps, step size 2/255, 10 EOT draws per step, random start, L-infinity 8/255.
- **Backward pass.** The identity replaces the transform and the detached step that makes each context image. The archived model then normalizes the context images; that step keeps its exact gradient.
- **Forward pass and scoring.** Unchanged. Scoring uses the native model with one forward draw on the same 1,000 images, labels and seed.

Checks before the full run, on 96 test images outside the attack subset ([`results/check_ctx.json`](results/check_ctx.json)):

- Logits are identical with and without the wrapper, and the new gradients are finite and nonzero.
- One FGSM step along the new gradient turns 79 to 80 correct images wrong and raises the total loss from about 39 to about 843.
- Steps along the native, transform-only and opposite gradients turn at most one correct image wrong and fix 11 to 13 wrong images.
- The mean cosine between the new and transform-only gradients is −0.63. The old attack pushed images toward the correct class.

On the 1,000 shared images, `BPDAEOTCTX` turns every correct image wrong (932, 933 and 930 images) and no wrong image correct. Clean outcomes match the Dec 5 records for all 1,000 images.

**Interpretation.** Input randomization and coefficient filtering give no measurable adversarial robustness. The reconstruction stage blocked the earlier gradients, but it does not stop an attack that follows the correct gradient. `results/adaptive/` keeps the Dec 5 records of the weaker attack.

## Files

- `results/wavelet_preprocessing/`: shared ten-attack run, the group finalizer input.
- `results/adaptive/`: Dec 5 PGD, EOT-PGD and transform-only BPDA+EOT for four configurations.
- `results/adaptive_ctx/`: Dec 6 `BPDAEOTCTX` for three configurations. Its protocol is `code/config/adaptive_ctx.json`.
- `results/check_ctx.json`: gradient checks on 96 held-out images.
- [`ablation_table.csv`](ablation_table.csv): all attacks per configuration. [`adaptive_ctx_comparison.csv`](adaptive_ctx_comparison.csv): old and new attack, image by image. [`shared_worst_case.csv`](shared_worst_case.csv): ten-attack worst case per image.
- [`adversarial_report_section.md`](adversarial_report_section.md): report text for the adversarial results.
- `code/`: evaluation and attack code. `adversarial_models.py` holds the context BPDA wrapper, `adaptive_attack.py` holds `BPDAEOT` and `BPDAEOTCTX`, and `test_context_bpda.py` checks the backward rule.
- `SHA256SUMS`: hashes of all delivered files.

## Reproduce

The code needs the archived SABRE checkpoint, the historical SABRE source and the CIFAR-10 test batch. They are not in this repository. `code/run_plan.md` lists the steps. Copy `code/` into a run directory whose parent holds those assets, then run:

```bash
sbatch code/ctx_check.sbatch              # 10 unit tests, then the 96-image gradient checks
sbatch --array=0-2 code/ctx_eval.sbatch   # BPDAEOTCTX for three configurations
python code/compare_ctx.py --shared results/wavelet_preprocessing --old results/adaptive \
    --new results/adaptive_ctx --out NEW_FILE.csv
```

The comparison script needs only the standard library and reproduces `adaptive_ctx_comparison.csv` from the delivered files. Each `BPDAEOTCTX` run took about 13 minutes on one GTX 1080 Ti.

## Clean and common-corruption evaluation

[The report section](corruptions/final_report_section.md) covers 10,000 test images under clean, Gaussian noise, and Gaussian blur conditions. The tables, figure, official test labels, and per-image predictions are under `corruptions/results/`. The AT row uses `Addepalli2021Towards_RN18`, the same checkpoint as the shared adversarial benchmark: 80.24% clean, 76.64% under Gaussian noise and 73.49% under Gaussian blur. Its run is in `corruptions/at2021/`: code, 30,000 predictions, the job log and the checkpoint hash. The same job first re-scored the earlier AT reference, `Addepalli2022Efficient_RN18` (records in `corruptions/results/raw/`), and reproduced all 30,000 of its predictions, so both runs used identical inputs. On the 1,000 shared attack images, the new clean predictions agree with Liam's run on every image. The raw records contain test indices, labels, and numerical outcomes. Checkpoint hashes for this evaluation are recorded in the original experiment materials.
