# Standard ResNet-18 corruption pilot

## Model

Ordinarily trained CIFAR-10 ResNet-18 from:
https://github.com/huyvnphan/PyTorch_CIFAR10

Architecture reference commit:
641cac24371b17052b9bb6e56af1c83b5e97cd7f

Checkpoint SHA256:
72d30ca70e7d54e24a26628113604c40bc872eb8dc7a44f50ec58c3a1400f1b0

Place the checkpoint at:
data/checkpoints/standard_resnet18.pt

## Protocol

- Official CIFAR-10 test split.
- 500 images, with 50 images per class.
- Sampling seed: 661.
- Gaussian noise: standard deviation 0.08, seed 20261115.
- Gaussian blur: 3x3 kernel, sigma 0.8, reflect padding.
- CPU inference with frozen weights.
- Normalization is applied once inside the model wrapper.

## Run

From the repository root:

python -m pilots.standard_resnet18.run_pilot --out results/standard_resnet18/pilot_01

Use a new output directory for each run.

## Results

| Condition | Correct | Total | Accuracy |
| --- | ---: | ---: | ---: |
| Clean | 472 | 500 | 94.4% |
| Gaussian noise | 277 | 500 | 55.4% |
| Gaussian blur | 408 | 500 | 81.6% |

These are common-corruption results, not adversarial robustness results.
Clean accuracy is measured on the sampled 500 images, not the full test set.
The model is independently trained; differences from SABRE cannot be
attributed solely to preprocessing.

The evidence directory preserves per-image predictions, metadata,
summary metrics, and the completion marker from this run.