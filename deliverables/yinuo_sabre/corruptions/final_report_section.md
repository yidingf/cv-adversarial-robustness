# SABRE on clean and corrupted CIFAR-10 images

## Methods

We evaluated the standard ResNet-18, the adversarially trained ResNet-18 `Addepalli2021Towards_RN18` from RobustBench (the AT checkpoint of the group's adversarial benchmark), and the archived SABRE ResNet-18 on all 10,000 official CIFAR-10 test images. Each model received the same 32 × 32 RGB inputs, scaled to [0, 1], with its checkpoint-specific preprocessing. We tested clean images, additive Gaussian noise with a standard deviation of 0.08 on the [0, 1] scale, and Gaussian blur with a 3 × 3 kernel and a standard deviation of 0.8 pixels. We clipped noisy inputs to [0, 1] and used reflect padding for blur. The noise realization was shared across models and seeds.

For each SABRE ablation, we froze the weights and changed one stage at inference time. We disabled input randomization, disabled adaptive coefficient filtering while retaining the forward and inverse wavelet transforms, or bypassed the learned reconstruction stage before classification. SABRE used 10 internal variants in the full configuration. We averaged the top-1 accuracies of the two separately scored runs with inference seeds 17 and 83. The deterministic standard and AT baselines were scored once. We estimated paired accuracy differences using 4,000 bootstrap resamples of image IDs within class, with the inference seeds and corruption realization held fixed. [CIFAR-10 dataset](https://cave.cs.toronto.edu/kriz/cifar.html) · [SABRE paper](https://alec-diallo.github.io/publications/sabre) · [Standard checkpoint source](https://github.com/huyvnphan/PyTorch_CIFAR10/tree/641cac24371b17052b9bb6e56af1c83b5e97cd7f)

## Results

**Table 1.** Top-1 accuracy on the full CIFAR-10 test set.

| Model | Clean | Gaussian noise | Gaussian blur |
| --- | ---: | ---: | ---: |
| Standard ResNet-18 | 93.07% | 52.99% | 79.58% |
| AT ResNet-18 (Addepalli2021Towards_RN18) | 80.24% | 76.64% | 73.49% |
| SABRE ResNet-18 | 92.73% | 79.35% | 70.66% |

SABRE was within 0.34 percentage points (pp) of the standard model on clean inputs and 12.49 pp above the AT model (paired 95% interval [11.69, 13.26]). Under Gaussian noise, SABRE scored 26.36 pp above the standard model and 2.71 pp above the AT model ([1.85, 3.62]). Under Gaussian blur, SABRE scored 8.92 pp below the standard model and 2.83 pp below the AT model ([−3.86, −1.80]). These checkpoints were trained independently, so the model comparisons include differences in training and model implementation. An earlier run with a different AT checkpoint, `Addepalli2022Efficient_RN18`, gave 85.71%, 80.69% and 78.79%.

**Table 2.** Inference-time SABRE ablations with frozen weights.

| Configuration | Clean | Gaussian noise | Gaussian blur |
| --- | ---: | ---: | ---: |
| Full SABRE | 92.730% | 79.350% | 70.660% |
| Input randomization off | 92.710% | 79.260% | 70.680% |
| Adaptive coefficient filtering off | 92.720% | 79.455% | 70.435% |
| Learned reconstruction bypassed | 87.140% | 72.425% | 72.925% |

Retaining learned reconstruction increased clean accuracy by **5.59 pp** (paired 95% interval [5.03, 6.14]) and noisy accuracy by **6.93 pp** ([6.15, 7.66]). Under blur, it reduced accuracy by **2.27 pp** (full minus bypassed [−3.06, −1.49]). The other ablations changed accuracy by at most 0.225 pp. Retaining adaptive coefficient filtering increased blurred accuracy by 0.225 pp ([0.105, 0.350]). These intervals describe individual comparisons at the tested corruption strengths and for the recovered checkpoint.

![SABRE ablation accuracy differences with paired 95% bootstrap intervals](results/component_ablation.png)

**Figure 1.** Positive differences favor retaining the indicated component. Bars show paired 95% bootstrap intervals. The reconstruction ablation bypasses the entire reconstruction stage, including its gradient-derived context.

The CLSP lab run produced 330,000 verified prediction rows. This section covers clean accuracy and two common corruptions. The group’s shared adversarial benchmark remains a separate part of the final report. [Model comparison](results/model_comparison.csv) · [Full ablation results](results/summary/accuracy.csv) · [Evaluation details](../README.md)
