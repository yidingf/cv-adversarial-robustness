# SABRE context-BPDA rerun (2026-12-06)

## Question, reason and decision rule

**Question.** Does SABRE keep 93.2% accuracy under gradient attacks only because the attack gets no gradient through the reconstruction context?

**Reason.** In the Dec 5 run, PGD, EOT-PGD and transform-only BPDA+EOT changed no correct prediction to wrong. They changed 66 to 68 of the 68 wrong predictions to correct. AutoAttack reduced accuracy to 24.6%. `DenoisingCNN` builds `ctx_fwd` and `ctx_bwd` from a detached input copy, so 6 of its 9 input channels give no gradient to the input. The old BPDA replaced only the transform Jacobian.

**New attack.** `BPDAEOTCTX` uses the same EOT-PGD schedule as `BPDAEOT` (40 steps, step 2/255, 10 EOT draws, random start, L-inf 8/255). It replaces the Jacobian of the transform and of the detached one-step attack that makes each context image with the identity. The archived model then normalizes both context images; that step keeps its exact gradient (1/std per channel). Forward values do not change. Scoring uses the native model with one draw.

**Decision rule.**
- The check job must show identical logits with and without the wrapper, and finite, nonzero gradients. If not, stop.
- On 96 images outside the attack subset, one FGSM step with the new gradient must increase the native cross-entropy and give more correct-to-wrong than wrong-to-correct changes (`direction_gate: pass` for `full`). If not, stop and report. Do not try other gradient fixes.
- Then run `BPDAEOTCTX` on the 1,000 shared images for `full`, `no_randomization` and `no_coefficient_filter`. `no_reconstruction` has no context path and keeps its Dec 5 result.
- Report accuracy, correct-to-wrong and wrong-to-correct counts, and the per-image worst case of the 10 shared attacks plus `BPDAEOTCTX`.

## Steps

1. Copy this `code/` folder into a new lab run directory next to the Dec 5 run, so `..` is the assets root. Create `logs/` and `results/`.
2. Run `test_context_bpda.py` with `CV_SABRE_ASSETS_ROOT` set (CPU is enough).
3. `sbatch code/ctx_check.sbatch`. Read `results/check_ctx.json`.
4. If the gate passes: `sbatch --array=0-2 code/ctx_eval.sbatch`.
5. Run `compare_ctx.py` against the Dec 5 shared and adaptive results.

## Files changed from the Dec 5 code

`adversarial_models.py` (context wrapper and `set_context_bpda`), `adaptive_attack.py` (`BPDAEOTCTX`), `evaluate_sabre.py` (new attack, metadata, check that BPDA is off during scoring), new `config/adaptive_ctx.json`, `check_ctx.py`, `ctx_check.sbatch`, `ctx_eval.sbatch`, `compare_ctx.py`, `test_context_bpda.py`.
