# SABRE under adaptive attack

## Methods

We evaluated the archived SABRE ResNet-18 on the shared 1,000-image CIFAR-10 attack subset (seed 2026, untargeted L-infinity budget 8/255). Each score used one native forward pass. With input randomization enabled, that pass averages ten internal variants. We tested full SABRE and three frozen-weight ablations: input randomization off, adaptive coefficient filtering off, and learned reconstruction bypassed.

SABRE contains steps that block or distort input gradients, so standard attacks can overstate its robustness. We therefore ran BPDA+EOT. It keeps the native forward pass and uses the identity as the backward pass of non-differentiable steps. It averages gradients over ten random draws per step (40 steps, step size 2/255, random start). [BPDA and EOT](https://arxiv.org/abs/1802.00420)

Our first BPDA+EOT replaced only the wavelet transform with the identity. SABRE's reconstruction network also receives two context images. SABRE makes each one with a one-step attack on a detached copy of the input, so six of the network's nine input channels return no gradient. The corrected attack, `BPDAEOTCTX`, also uses the identity for this detached step. The archived model then normalizes the context images, and that step keeps its exact gradient. The forward pass does not change.

Before the full run, we checked the corrected attack on 96 test images outside the attack subset. Logits were identical with and without the change, and the new gradients were finite and nonzero. We then compared one FGSM step along four gradients: native, transform-only, corrected, and the opposite of corrected.

## Results

**Table 3.** Accuracy on the 1,000-image attack subset.

| Configuration | Clean | PGD | BPDA+EOT (transform only) | BPDA+EOT (corrected) |
| --- | ---: | ---: | ---: | ---: |
| Full SABRE | 93.2% | 93.2% | 93.2% | **0.0%** |
| Input randomization off | 93.3% | 93.3% | 93.3% | **0.0%** |
| Adaptive coefficient filtering off | 93.0% | 93.0% | 93.0% | **0.0%** |
| Learned reconstruction bypassed | 86.3% | 0.1% | 0.2% | — |

Under the shared attacks, full SABRE kept 93.2% under seven gradient-sign attacks, FAB and transform-only BPDA+EOT. These attacks changed no correct prediction to wrong. Instead, they changed 65 to 68 of the 68 wrong predictions to correct. APGD reduced accuracy to 85.5% and AutoAttack to 24.6%. Across all ten shared attacks, 24.2% of images stayed correct.

The corrected gradient behaved like a real attack direction. One FGSM step along it changed 79 to 80 of the 96 check images from correct to wrong. It raised the summed cross-entropy from about 39 to about 843. Steps along the native, transform-only and opposite gradients changed at most one correct prediction to wrong and fixed 11 to 13 wrong ones. The transform-only gradient pointed away from the corrected one (mean cosine −0.63).

Under `BPDAEOTCTX`, every correct image became wrong in all three tested configurations (932, 933 and 930 images), and no wrong image became correct. Full SABRE's worst-case accuracy over the ten shared attacks and `BPDAEOTCTX` is 0/1,000 (95% Clopper-Pearson interval 0 to 0.37%). Clean predictions were identical to the earlier run for all 1,000 images, and every perturbation stayed within 8/255.

## Discussion

SABRE's apparent robustness under standard gradient attacks is gradient masking. The detached context path sent attacks in a direction that helped the classifier. Once the attack follows the correct gradient, the archived checkpoint has no measurable robustness at 8/255. Input randomization and coefficient filtering did not change this result. Bypassing reconstruction already made standard attacks succeed (0.1% under PGD), because it removes the masked path.

These results apply to one recovered checkpoint and the 1,000-image subset. Scores use one forward draw, as in the shared protocol. We did not test whether repeated draws recover any images. The clean and common-corruption results in the previous section do not depend on this attack, and they stand.

[Ablation table](ablation_table.csv) · [Image-level comparison](adaptive_ctx_comparison.csv) · [Gradient checks](results/check_ctx.json) · [Attack code](code/adaptive_attack.py)
