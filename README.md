# Adversarial Robustness Evaluation — Final

Shared evaluation code for our CIFAR-10 project comparing standard training, adversarial training, and wavelet preprocessing.

**Current status:** All three shared-protocol adversarial deliveries are available and their saved records pass numerical validation. Over the ten shared attacks, standard, AT and SABRE worst-case accuracies are 0.0%, 54.6% and 24.2%. A corrected adaptive attack (BPDA+EOT through SABRE's detached reconstruction context) reduces SABRE to 0.0%, so its shared-attack score reflects gradient masking. Full-test clean scores remain owner-reported. See `docs/yiding_final/` and `deliverables/yiding_aggregation/`.

## Final results

| Model | Clean | Gaussian noise | Gaussian blur | Worst case, ten shared attacks | Final worst case with adaptive attack |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard ResNet-18 | 93.07% | 52.99% | 79.58% | 0.0% | 0.0% |
| Adversarial training (Addepalli2021Towards_RN18) | 80.24% | 76.64% | 73.49% | 54.6% | 54.6% |
| SABRE | 92.73% | 79.35% | 70.66% | 24.2% | 0.0% |

Clean and corruption accuracy use all 10,000 test images. Attack results use the shared 1,000-image subset at L-infinity 8/255. Liam's shared run reports 80.23% clean accuracy for the AT model; the corruption run gives 80.24% (one image differs).

| Delivery | Owner | Contents |
| --- | --- | --- |
| `deliverables/hanbing_standard_resnet18/` | Hanbing | Standard ResNet-18 shared-attack run |
| `deliverables/liam_adversarial_resnet18/` | Liam | AT ResNet-18 shared-attack run |
| `deliverables/yinuo_sabre/` | Yinuo | SABRE shared-attack run, adaptive attack (`BPDAEOTCTX`), ablations, clean and corruption study |
| `deliverables/yiding_aggregation/` and `docs/yiding_final/` | Yiding | Three-model aggregation, report text and speaker notes |

## 1. Set up the environment

Run these commands from this project folder (macOS/Linux):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If the environment is already installed, only run `source .venv/bin/activate`. CPU is sufficient for the basic check; full evaluation is intended for a GPU. `requirements-lock.txt` records the environment used during initial verification and may need adjustment for other platforms.

## 2. Check all ten attacks

```bash
python evaluate.py --factory adapters:toy --model practice_all --checkpoint-info "temporary test model" --smoke --out results/practice_all_attacks
```

Omitting `--attacks` runs all ten configured attacks: FGSM, FFGSM, BIM, PGD, EOT-PGD, MIFGSM, TIFGSM, APGD, FAB, and AutoAttack.

`--smoke` uses eight synthetic images and reduces standalone iterative attack steps. It does not shorten AutoAttack's internal attacks. Labels come from the toy model's own predictions, so these accuracy values are only software checks, not research results.

**Use a new output directory for each run.** If you already ran this command, keep the existing results or choose a different `--out` path.

## 3. Check aggregation and generate a table/plot

```bash
python verify_aggregation.py
python summarize.py results/practice_all_attacks --out output/practice_all_summary --allow-smoke
```

The first command checks the worst-case metric and rejection of incomplete or missing data. The second creates:

- `all_attacks.csv`: results for each attack.
- `main_table.csv`: model-level summary.
- `comparison.png`: clean versus worst-case robust accuracy.

`--allow-smoke` explicitly permits software-check data. Omit it for real experiments. Summary output directories must also be new.

## 4. Connect a real model — next stage

Each model owner adds a loading function to `adapters.py` (or another importable module). The returned PyTorch model must:

- Accept raw RGB images shaped `[B, 3, 32, 32]` in `[0,1]`.
- Return ten class logits shaped `[B,10]`.
- Include the checkpoint's actual normalization exactly once.
- Include any preprocessing inside the model, with gradients available for attacks.

Record the checkpoint source, SHA256, architecture, and normalization. BPDA+EOT and wavelet ablations are separate work and are not implemented here.

After implementing a function such as `standard()`, a full evaluation would use:

```bash
python evaluate.py --factory adapters:standard --model standard_resnet18 --checkpoint-info "SOURCE; SHA256; architecture; normalization" --device cuda --out results/standard_resnet18
```

This example requires an actual model-loading function and checkpoint; neither is provided yet. Without `--smoke`, the evaluator loads/downloads CIFAR-10. Use `--attacks FGSM PGD` to select only those attacks for a pilot.

## 5. Shared settings and results

`config/protocol.json` contains the **draft shared protocol**: seed 2026, 1,000 attack-test images, batch size 32, and an L-infinity budget of 8/255. Clean accuracy uses all 10,000 test images; subset clean accuracy is also saved. Agree on settings before formal runs, including repeated prediction evaluation for randomized defenses. Compare runs with matching configurations, sample indices, and attack lists.

Each completed run saves:

| File | Contents |
| --- | --- |
| `metadata.json` | Configuration, sample indices, model description, and software versions |
| `summary.csv` | Per-attack accuracy and runtime |
| `per_image.csv` | Per-image clean/attack outcomes and perturbation size |
| `COMPLETE` | Marker that all requested attacks finished |

Accuracies are fractions from 0 to 1; runtime is in seconds for attack generation and adversarial scoring. Worst-case accuracy counts images that are correct on clean inputs and remain correct under every evaluated attack.

Model owners should return the **complete result directory**, not just the summary CSV. Once real results are available:

```bash
python summarize.py results/standard_resnet18 results/adversarial_resnet18 results/wavelet_preprocessing --out output/three_model_comparison
```

Standard attacks alone do not establish robustness for randomized or non-differentiable defenses; adaptive evaluation remains necessary.

## Group draft and progress

- `docs/group_midpoint_draft.txt`: editable group report draft.
- `docs/Yiding_midpoint_progress.txt`: Yiding's completed work and next steps.
- [SABRE midpoint report section](docs/Yinuo_midpoint_progress.md): Yinuo's CIFAR-10 pilot and component ablations.

[TorchAttacks documentation](https://adversarial-attacks-pytorch.readthedocs.io/en/latest/attacks.html)

## Final result intake and Yiding's report material

`scripts/finalize_results.py` validates real-data submissions before generating tables and charts. It checks the shared protocol, seeded image selection, complete per-image records, labels, perturbation values, and summary arithmetic. Original result files remain the evidence source.

```bash
python scripts/finalize_results.py results/standard_resnet18 deliverables/liam_adversarial_resnet18/run results/wavelet_preprocessing --out output/three_model_final
```

Provide the actual three run-directory paths and choose a new output directory. A single available model can also be processed by supplying only its run directory. `validation.json` records how many model submissions were received. Confirm their checkpoint identities cover the intended standard, adversarially trained and SABRE roles. Adaptive attack and ablation results use their own experimental settings and should accompany the shared comparison.

The output includes `main_table.csv`, `main_table_percent.csv`, `all_attacks.csv`, `attack_comparison.png`, `comparison.png`, and `validation.json`.

`docs/yiding_final/` contains Yiding's report text, speaker script and handoff instructions. The report text explains the shared methods and the already-verified AT results. Full-test clean accuracy remains owner-reported in the current evidence.

Validation regression checks run with `python -m unittest discover -s tests -v`.
