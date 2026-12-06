# Standard ResNet-18 CIFAR-10 final results

**Contributor:** Hanbing Jiang

## Shared adversarial evaluation

Use [`deliverables/hanbing_standard_resnet18/results/standard_resnet18`](results/standard_resnet18) as the
Standard ResNet-18 input to the group finalizer. It contains the run metadata,
ten attack summaries, all 10,000 attack-by-image records, and the
completion marker. [`shared_worst_case.csv`](shared_worst_case.csv) gives the
per-image intersection of the ten results, computed from the original records.

| Metric | Accuracy |
| --- | ---: |
| Clean, official 10,000-image test split | 93.07% |
| Clean, fixed 1,000-image attack subset | 92.50% |
| PGD | 0.10% |
| AutoAttack | 0.00% |
| Worst case across all ten shared attacks | 0.00% |

An image counts toward worst-case accuracy when its prediction is correct
on the clean input and under every shared attack.

## Protocol and verification

The run uses the shared `config/protocol.json` with seed
`2026`, batch size `32`, an
untargeted L-infinity budget of `8/255`, and
`1` forward draw per score. Its protocol
hash matches the adversarially trained ResNet-18 and SABRE submissions.
Yiding's group finalizer validated the full protocol, sample indices, class
labels and per-image results across all three models. This run used an
NVIDIA L4, Python `3.10.12`, PyTorch `2.9.1+cu129`,
and TorchAttacks `3.5.1`.

Protocol SHA-256 `b34f7795b5c3a6d8ec65c50b270e537ea06b3de8410344012db309480db1a7dc`

## Checkpoint and input normalization

The ordinarily trained checkpoint is `state_dicts/resnet18.pt` from
[huyvnphan/PyTorch_CIFAR10](https://github.com/huyvnphan/PyTorch_CIFAR10/tree/641cac24371b17052b9bb6e56af1c83b5e97cd7f).
Place the weight file at `data/checkpoints/standard_resnet18.pt`.
The model factory `pilots.standard_resnet18.load_model:standard` accepts RGB
BCHW tensors in `[0, 1]` and applies normalization once using mean
`(0.4914, 0.4822, 0.4465)` and standard deviation
`(0.2471, 0.2435, 0.2616)`. The model uses a 3×3 convolutional stem and
retains the upstream max pooling layer.

Checkpoint SHA-256 `72d30ca70e7d54e24a26628113604c40bc872eb8dc7a44f50ec58c3a1400f1b0`

CIFAR-10 test batch SHA-256 `f53d8d457504f7cff4ea9e021afcf0e0ad8e24a91f3fc42091b8adef61157831`

The upstream example chooses its best checkpoint by validation accuracy,
and its validation loader uses the official CIFAR-10 test split. The
published weights may therefore have been selected using the evaluation
split.

## Reproduce

From the repository root, install `requirements.txt`, verify the checkpoint
SHA-256 above, and choose a new output directory.

```sh
python evaluate.py \
  --factory pilots.standard_resnet18.load_model:standard \
  --model standard_resnet18 \
  --checkpoint-info 'huyvnphan/PyTorch_CIFAR10 resnet18.pt; SHA256 72d30ca70e7d54e24a26628113604c40bc872eb8dc7a44f50ec58c3a1400f1b0' \
  --config config/protocol.json \
  --device cuda \
  --out results/standard_resnet18
```

Run `shasum -a 256 -c SHA256SUMS` in this delivery directory to verify the
submitted files.
