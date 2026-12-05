"""Evaluate standard ResNet-18 on clean and corrupted CIFAR-10 images."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torchvision.datasets import CIFAR10

from .load_model import CHECKPOINT, PROJECT_ROOT, standard


EXPECTED_CHECKPOINT_SHA256 = (
    "72d30ca70e7d54e24a26628113604c40bc872eb8dc7a44f50ec58c3a1400f1b0"
)
SAMPLE_SEED = 661
NOISE_SEED = 20261115
NOISE_STD = 0.08
BLUR_SIGMA = 0.8


def load_inputs(data_root):
    dataset = CIFAR10(
        root=str(data_root),
        train=False,
        download=True,
    )
    labels = np.asarray(dataset.targets, dtype=np.int64)

    rng = np.random.default_rng(SAMPLE_SEED)
    indices = np.sort(
        np.concatenate([
            rng.choice(
                np.flatnonzero(labels == label),
                size=50,
                replace=False,
            )
            for label in range(10)
        ])
    )

    images = (
        torch.from_numpy(dataset.data[indices])
        .permute(0, 3, 1, 2)
        .contiguous()
        .float()
        / 255.0
    )
    selected_labels = labels[indices]

    assert len(np.unique(indices)) == 500
    assert np.bincount(selected_labels, minlength=10).tolist() == [50] * 10

    return images, selected_labels, indices


def build_conditions(images):
    generator = torch.Generator().manual_seed(NOISE_SEED)
    noise = torch.randn(images.shape, generator=generator) * NOISE_STD

    positions = torch.arange(-1, 2, dtype=images.dtype)
    kernel = torch.exp(-(positions ** 2) / (2 * BLUR_SIGMA ** 2))
    kernel = kernel / kernel.sum()
    kernel_2d = (
        torch.outer(kernel, kernel)
        .expand(3, 1, 3, 3)
        .contiguous()
    )

    blurred = F.conv2d(
        F.pad(images, (1, 1, 1, 1), mode="reflect"),
        kernel_2d,
        groups=3,
    )

    return {
        "clean": images,
        "gaussian_noise": (images + noise).clamp(0, 1),
        "gaussian_blur": blurred.clamp(0, 1),
    }


def predict(model, images, batch_size):
    predictions = []

    with torch.inference_mode():
        for batch in images.split(batch_size):
            logits = model(batch)
            if logits.shape != (len(batch), 10):
                raise ValueError(f"Unexpected output shape: {logits.shape}")
            if not torch.isfinite(logits).all():
                raise ValueError("Model output contains non-finite values")

            predictions.extend(logits.argmax(dim=1).tolist())

    return np.asarray(predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "data",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=20)
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.out.exists():
        parser.error("Output directory already exists; choose a new path")

    digest = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    if digest != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError("Checkpoint SHA256 does not match the recorded baseline")

    torch.set_num_threads(2)
    torch.manual_seed(17)

    model = standard()
    images, labels, indices = load_inputs(args.data)
    conditions = build_conditions(images)

    args.out.mkdir(parents=True, exist_ok=False)

    metadata = {
        "model": "standard_resnet18",
        "checkpoint_sha256": digest,
        "source": "https://github.com/huyvnphan/PyTorch_CIFAR10",
        "architecture_reference_commit": (
            "641cac24371b17052b9bb6e56af1c83b5e97cd7f"
        ),
        "dataset": "CIFAR-10 official test split",
        "sample_count": len(indices),
        "samples_per_class": 50,
        "sample_seed": SAMPLE_SEED,
        "sample_indices": indices.tolist(),
        "inference_seed": 17,
        "noise_seed": NOISE_SEED,
        "noise_std": NOISE_STD,
        "blur_kernel_size": 3,
        "blur_sigma": BLUR_SIGMA,
        "blur_padding": "reflect",
        "normalization_mean": [0.4914, 0.4822, 0.4465],
        "normalization_std": [0.2471, 0.2435, 0.2616],
        "device": "cpu",
        "batch_size": args.batch_size,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "note": (
            "Common-corruption pilot, not adversarial evaluation. "
            "Clean accuracy is measured on the sampled 500 images only."
        ),
    }
    (args.out / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    summary = []

    with (args.out / "predictions.csv").open(
        "x", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow([
            "seed", "condition", "model", "index", "label", "prediction"
        ])

        for condition, inputs in conditions.items():
            predicted = predict(model, inputs, args.batch_size)
            correct = int((predicted == labels).sum())
            accuracy = correct / len(labels)

            writer.writerows(
                (
                    17,
                    condition,
                    "standard_resnet18",
                    int(index),
                    int(label),
                    int(prediction),
                )
                for index, label, prediction in zip(
                    indices, labels, predicted
                )
            )
            file.flush()

            summary.append({
                "condition": condition,
                "correct": correct,
                "total": len(labels),
                "accuracy": accuracy,
            })
            print(
                f"{condition}: {correct}/{len(labels)} "
                f"({accuracy:.2%})",
                flush=True,
            )

    with (args.out / "summary.csv").open(
        "x", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["condition", "correct", "total", "accuracy"],
        )
        writer.writeheader()
        writer.writerows(summary)

    (args.out / "COMPLETE").write_text(
        "All three conditions completed.\n",
        encoding="utf-8",
    )
    print(f"Results saved to {args.out}")


if __name__ == "__main__":
    main()