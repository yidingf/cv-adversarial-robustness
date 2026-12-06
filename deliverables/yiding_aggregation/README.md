# Verified three-model aggregation

All three submitted common-attack result directories passed the shared intake checks. This delivery recomputes aggregate values from 30,000 per-image records.

| Model | Full clean (reported) | AutoAttack | Worst case, ten shared attacks | Adaptive attack | Final worst case |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard ResNet-18 | 93.07% | 0.0% | 0.0% | not needed | 0.0% |
| Adversarial training | 80.23% | 54.8% | 54.6% | not needed | 54.6% |
| SABRE | 92.73% | 24.6% | 24.2% | 0.0% (BPDAEOTCTX) | **0.0%** |

The standard and AT models are plain differentiable networks, so the shared white-box attacks already use their true gradients. SABRE needs an adaptive attack because its reconstruction stage hides part of the gradient. Yinuo's corrected BPDA+EOT attack (`BPDAEOTCTX`) uses the same 1,000 images, seed, budget and scoring rule. Its records, code and checks are in `deliverables/yinuo_sabre`. The corruption study there now uses the same AT checkpoint (80.24% clean, 76.64% Gaussian noise, 73.49% Gaussian blur).

`final_table_percent.csv` is the final table with the adaptive column. `main_table_percent.csv` and `all_attacks.csv` are the `finalize_results.py` output for the ten shared attacks; `all_attacks.csv` retains fractional accuracies. `source_manifest.json` identifies the immutable experiment commits and checks performed. Each model uses the same 1,000-image attack subset, seed 2026 and Linf budget 8/255.

The full-test clean values come from model-owner summaries. The submitted adversarial tensors and model weights are unavailable for independent rerunning. Hanbing reports that upstream standard weights may have been selected using the official test split. The SABRE BPDA backward-path question is resolved: the first BPDA+EOT missed the detached reconstruction context, and the corrected attack reduces SABRE to 0/1,000.

Use the source directories with `python scripts/finalize_results.py STANDARD_RUN AT_RUN SABRE_RUN --out output/three_model_final` from the repository root. Choose a new output directory. Figure data and Yiding's report text use these verified aggregates.
