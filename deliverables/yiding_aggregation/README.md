# Verified three-model aggregation

All three submitted common-attack result directories passed the shared intake checks. This delivery recomputes aggregate values from 30,000 per-image records.

| Model | Full clean (reported) | AutoAttack | Across-attack worst case |
| --- | ---: | ---: | ---: |
| Standard ResNet-18 | 93.07% | 0.0% | 0.0% |
| Adversarial training | 80.23% | 54.8% | 54.6% |
| SABRE | 92.73% | 24.6% | 24.2% |

`main_table_percent.csv` contains percentages. `all_attacks.csv` retains fractional accuracies. `source_manifest.json` identifies the immutable experiment commits and checks performed. Each model uses the same 1,000-image attack subset, seed 2026 and Linf budget 8/255.

The full-test clean values come from model-owner summaries. The submitted adversarial tensors and model weights are unavailable for independent rerunning. Hanbing reports that upstream standard weights may have been selected using the official test split. Complete SABRE BPDA backward-path implementation review remains pending.

Use the source directories with `python scripts/finalize_results.py STANDARD_RUN AT_RUN SABRE_RUN --out output/three_model_final` from the repository root. Choose a new output directory. Figure data and Yiding's report text use these verified aggregates.
