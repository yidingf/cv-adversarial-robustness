# SABRE component ablations

**Methods.** We evaluated a recovered CIFAR-10 SABRE ResNet-18 checkpoint on 500 images from the official test set, with 50 images per class. We used the same images for clean inputs, additive Gaussian noise (standard deviation 0.08 on the [0, 1] pixel scale), and 3 × 3 Gaussian blur (standard deviation 0.8 pixels). For each SABRE ablation, we kept the weights frozen and removed one component at inference time. Disabling coefficient filtering retained the forward and inverse wavelet transforms. The separately trained Addepalli ResNet-18 served as a reference.

**Preliminary results.** Top-1 accuracy averaged over two preset seeds (17 and 83).

| Configuration | Clean | Gaussian noise | Gaussian blur |
| --- | ---: | ---: | ---: |
| SABRE ResNet-18, full pipeline | 93.4% | 79.2% | 70.5% |
| SABRE, input randomization off | 93.2% | 79.0% | 70.2% |
| SABRE, adaptive coefficient filtering off | 93.1% | 79.5% | 69.8% |
| SABRE, learned reconstruction bypassed | 86.6% | 71.4% | 73.2% |
| Addepalli AT ResNet-18, separate training | 84.4% | 80.4% | 78.2% |

**Discussion.** Keeping the learned reconstruction stage increased accuracy by 6.8 percentage points on clean images and 7.8 points under Gaussian noise. The paired 95% bootstrap intervals were [4.1, 9.5] and [4.6, 11.1] points, respectively. Under blur, the point estimate favored bypassing reconstruction by 2.7 points, and the interval for retaining it crossed zero ([-6.3, 0.9] points). Switching off input randomization or coefficient filtering changed the estimates by at most 0.7 points. The bootstrap resampled images within each class and held the two seeds fixed. These results describe inference-time changes to the recovered checkpoint at the tested corruption strengths. The next milestones are to connect SABRE to the shared evaluator and confirm clean accuracy on the full test set.

[Official CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
