"""Score RobustBench Addepalli2021Towards_RN18 on the full-test clean and corruption inputs.

This is the AT checkpoint of the group's shared adversarial benchmark. The inputs come from
run_pilot.py, so they are the same tensors as in the Dec 2 run (noise seed 20261115, SD 0.08;
3 x 3 blur, SD 0.8 px). The model is deterministic, so it runs once.
"""

import argparse
from collections import OrderedDict
import csv
import hashlib
import io
import os
from pathlib import Path
import time

import torch

from robustbench_resnet import ResNet18
from run_pilot import build_conditions, load_images


MODEL_NAME = "at_resnet18_addepalli2021towards"
# SHA-256 that Liam reported for the RobustBench download (deliverables/liam_adversarial_resnet18/README.md).
EXPECTED_SHA256 = "5f306c8140e7c4061e8bf2a2d2b093df2bb67cdb8c655fab7fc1d9bf26ace8f7"
SEED = 0  # Recorded only to keep the shared CSV schema; the model has no randomness.
BATCH_SIZE = 20


def load_model(checkpoint):
    data = checkpoint.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError(f"Checkpoint SHA-256 {digest} does not match Liam's {EXPECTED_SHA256}")
    loaded = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    state = loaded["state_dict"] if "state_dict" in loaded else loaded
    # RobustBench removes these prefixes, then loads strictly.
    weights = OrderedDict()
    for key, value in state.items():
        for prefix in ("module.", "model."):
            key = key.removeprefix(prefix)
        weights[key] = value
    model = ResNet18()
    model.load_state_dict(weights, strict=True)
    return model.cpu().eval(), digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-root", type=Path, required=True, help="Directory containing input/cifar10_test_batch")
    parser.add_argument("--checkpoint", type=Path, required=True, help="RobustBench Addepalli2021Towards_RN18.pt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-class", type=int, default=1000, choices=range(1, 1001), metavar="1-1000")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "2")))
    torch.set_num_interop_threads(1)
    model, digest = load_model(args.checkpoint)
    print(f"checkpoint_sha256={digest} torch={torch.__version__}", flush=True)
    images, labels, indices = load_images(args.assets_root / "input" / "cifar10_test_batch", args.per_class)
    conditions = build_conditions(images)
    for condition, condition_images in conditions.items():
        tensor_hash = hashlib.sha256(condition_images.numpy().tobytes()).hexdigest()
        print(f"input {condition} shape={tuple(condition_images.shape)} sha256={tensor_hash}", flush=True)

    rows = []
    with torch.no_grad():
        for condition, condition_images in conditions.items():
            start = time.monotonic()
            predictions = []
            for batch in condition_images.split(BATCH_SIZE):
                logits = model(batch)
                if logits.shape != (len(batch), 10) or not torch.isfinite(logits).all().item():
                    raise RuntimeError(f"{MODEL_NAME} returned invalid logits for {condition}")
                predictions.extend(logits.argmax(dim=1).tolist())
            correct = sum(int(p == y) for p, y in zip(predictions, labels.tolist(), strict=True))
            print(f"{condition} {MODEL_NAME} {correct}/{len(labels)} elapsed={time.monotonic() - start:.1f}s", flush=True)
            rows.extend(
                (SEED, condition, MODEL_NAME, int(index), int(label), predicted)
                for index, label, predicted in zip(indices, labels, predictions, strict=True)
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pending = args.output.with_name(f".{args.output.name}.pending")
    with pending.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("seed", "condition", "model", "index", "label", "prediction"))
        writer.writerows(rows)
    pending.rename(args.output)
    print(f"Saved {len(rows)} predictions: {args.output}", flush=True)


if __name__ == "__main__":
    main()
