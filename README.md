# CV adversarial robustness: Yiding's midpoint handoff

This folder implements the shared evaluation infrastructure. No trained model or CIFAR-10 research result is included. `smoke` outputs, if present, only check software on synthetic images and a random toy model.

## Setup and software check

Python 3.10+ recommended; CPU supports the software check. Use CUDA for full attacks.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python evaluate.py --factory adapters:toy --model software_check --checkpoint-info 'random toy; no checkpoint' --smoke --attacks FGSM FFGSM BIM PGD EOTPGD MIFGSM TIFGSM APGD FAB --out results/smoke
python summarize.py results/smoke --out output/smoke_summary --allow-smoke
```

AutoAttack standard is expensive even on a tiny fixture and is checked separately. The smoke flag shortens standalone iterative attacks, but does NOT shorten AutoAttack's internal attacks. Neither mode produces research evidence. Dependencies are version ranged except TorchAttacks; preserve `pip freeze` from an actual shared evaluation environment before formal runs.

## Team contract

Each model owner provides a `module:function` factory returning a PyTorch module. Input: float RGB `[B,3,32,32]`, in `[0,1]`; output: `[B,10]` logits. The returned module includes its actual training normalization exactly once. Preprocessing must be inside the model so gradients traverse the whole pipeline. Do not detach inputs, use argmax, or disable gradients in forward. Difficult-to-differentiate operations require Yinuo's separately implemented BPDA adapter; this project does not implement BPDA.

Document checkpoint source, architecture, training normalization and checkpoint SHA256. Do not use the toy factory as a baseline. No checkpoint-loading architecture is guessed here. CIFAR ResNet-18 variants differ from torchvision's ImageNet model. An adversarial RobustBench checkpoint may have a different backbone; agree the selection and record the difference before comparisons.

```bash
python evaluate.py --factory adapters:standard --model standard_resnet18 --checkpoint-info 'SOURCE; SHA256; architecture; mean/std' --device cuda --out results/standard_resnet18
```

Omit `--attacks` for the ten-attack run. For a pilot, pass `--attacks FGSM PGD`; label it a pilot and compare only matching runs. All commands are run from this folder. Each output directory must be new to avoid overwrites. Failed runs lack `COMPLETE` and cannot enter summaries.

## Frozen protocol draft

`config/protocol.json` is the single configuration. Seed 2026, attack subset 1,000 of the 10,000 CIFAR-10 test images, batch size 32, epsilon 8/255. CPU-generated seeded permutation fixes the same indices for all models; indices and configuration hash are saved. Clean accuracy uses all 10,000 images; subset clean accuracy is also recorded. Accuracies are fractions, runtime seconds (attack generation plus adversarial scoring, excluding full clean pass). Evaluation uses all subset images, never a different clean-correct subset per model. Robust correctness requires both a correct clean prediction and correct adversarial prediction.

FGSM uses epsilon only; FFGSM alpha=10/255; BIM/MI-FGSM/TI-FGSM 20 steps; PGD/EOT-PGD 40 steps, alpha=2/255; EOT-PGD 10 gradient draws; APGD-CE and untargeted FAB 100 steps, 1 restart; AutoAttack uses TorchAttacks `standard`. TI-FGSM uses a Gaussian kernel of size 5 and disables input diversity. APGD/FAB use Linf explicitly. AutoAttack is an ensemble containing targeted subattacks; overall success means any incorrect class, consistent with an untargeted evaluation objective. This is a draft shared protocol, not a claim that attack convergence has been established.

Prediction averages logits over `prediction_draws` (currently 1). For randomized wavelet defense, agree repeated prediction evaluation and sensitivity checks with Yinuo before formal runs; one draw is a preliminary convention, not a reliable estimate of stochastic robustness. Standard AutoAttack is not a complete adaptive evaluation for a randomized/non-differentiable defense. BPDA+EOT results and attack-strength sweeps remain required. Changing shared parameters or prediction draws requires all compared runs to be regenerated.

## Output and aggregation

Every run contains `metadata.json`, `summary.csv`, `per_image.csv`, and `COMPLETE`. Metadata includes source/checkpoint description, exact resolved protocol, package versions, indices, device and smoke flag. Summary has the eight requested fields plus subset accuracy, protocol hash and smoke marker. Per-image rows preserve clean/attack correctness and actual Linf distance. Invalid perturbations stop the run.

```bash
python summarize.py results/standard_resnet18 results/adversarial_resnet18 results/wavelet_preprocessing --out output/final
```

Aggregation validates matching protocols, indices, attack lists, complete rows and per-image totals. It emits `all_attacks.csv`, `main_table.csv`, `comparison.png`. Worst-case accuracy is the fraction correct on clean inputs AND on every evaluated attack for the same image; it is not the minimum of aggregate attack accuracies. Partial attack lists are marked by attacks_evaluated, and must not be described as ten-attack results. Smoke runs are rejected unless explicitly allowed.

## Next steps after midpoint

1. Owners provide model factories and checkpoint metadata; verify normalization and clean accuracy.
2. Run a shared small CIFAR pilot, verify bounds, gradients, runtime and attack-strength trends.
3. Agree protocol and stochastic evaluation; preserve environment versions; run the fixed subset.
4. Yinuo adds adaptive BPDA+EOT and well-defined ablation variants; export matching per-image outcomes. Clarify whether reconstruction means inverse wavelet transform or an extra module before removing it.
5. Generate real tables/figures and replace pending entries in the group report.

## Official implementation reference

https://adversarial-attacks-pytorch.readthedocs.io/en/latest/attacks.html
