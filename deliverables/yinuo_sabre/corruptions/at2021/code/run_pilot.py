"""Frozen-checkpoint CIFAR-10 experiment on clean and common corruptions."""

import argparse
import csv
import hashlib
import os
from pathlib import Path
import pickle
import time

import numpy as np
import torch
import torch.nn.functional as F

from load_models import load_models


TEST_BATCH_SHA256 = "f53d8d457504f7cff4ea9e021afcf0e0ad8e24a91f3fc42091b8adef61157831"
SAMPLE_SEED = 661
NOISE_SEED = 20261115
NOISE_STD = 0.08
BLUR_SIGMA = 0.8


def load_images(path, per_class):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != TEST_BATCH_SHA256:
        raise ValueError("The file digest must match the official CIFAR-10 test batch")
    batch = pickle.loads(content, encoding="bytes")
    labels = np.asarray(batch[b"labels"], dtype=np.int64)
    data = batch[b"data"]
    if data.shape != (10000, 3072) or data.dtype != np.uint8:
        raise ValueError("Unexpected CIFAR-10 test batch")
    if labels.shape != (10000,) or np.bincount(labels).tolist() != [1000] * 10:
        raise ValueError("Unexpected CIFAR-10 test labels")

    rng = np.random.default_rng(SAMPLE_SEED)
    indices = np.sort(np.concatenate([
        rng.choice(np.flatnonzero(labels == label), per_class, replace=False)
        for label in range(10)
    ]))
    images = torch.from_numpy(data[indices].reshape(-1, 3, 32, 32)).float() / 255
    return images, labels[indices], indices


def build_conditions(images):
    generator = torch.Generator().manual_seed(NOISE_SEED)
    noise = torch.randn(images.shape, generator=generator) * NOISE_STD
    positions = torch.arange(-1, 2, dtype=images.dtype)
    kernel = torch.exp(-(positions ** 2) / (2 * BLUR_SIGMA ** 2))
    kernel = kernel / kernel.sum()
    filter_2d = torch.outer(kernel, kernel).expand(3, 1, 3, 3).contiguous()
    blurred = F.conv2d(F.pad(images, (1, 1, 1, 1), mode="reflect"), filter_2d, groups=3)
    return {"clean": images, "gaussian_noise": (images + noise).clamp(0, 1),
            "gaussian_blur": blurred.clamp(0, 1)}


def check_inputs(conditions, labels, indices, per_class, sabre):
    assert len(indices) == len(set(indices)) == 10 * per_class
    assert np.bincount(labels).tolist() == [per_class] * 10
    clean = conditions["clean"]
    for images in conditions.values():
        assert images.shape == clean.shape and torch.isfinite(images).all().item()
        assert images.min().item() >= 0 and images.max().item() <= 1
    assert not torch.equal(clean, conditions["gaussian_noise"])
    assert not torch.equal(clean, conditions["gaussian_blur"])
    assert torch.equal(build_conditions(clean)["gaussian_noise"], conditions["gaussian_noise"])
    probe = clean[:2] * 255
    recovered = sabre.core.iwt(sabre.core.fwt(probe))
    torch.testing.assert_close(recovered, probe, rtol=1e-5, atol=2e-4)


def predict(model_name, images, seed, batch_size, sabre, baseline):
    core = sabre.core
    use_rand = core.use_rand
    original_filter = core.apply_wavelet_processing
    if model_name == "sabre_no_randomization":
        core.use_rand = False
    if model_name == "sabre_no_coefficient_filter":
        core.apply_wavelet_processing = lambda batch: core.iwt(core.fwt(batch))
    try:
        torch.manual_seed(seed)
        predictions = []
        for batch in images.split(batch_size):
            if model_name == "at_resnet18":
                logits = baseline(batch)
            elif model_name == "sabre_no_reconstruction":
                filtered = sabre.base_model.normalize_data(sabre.transform(batch))
                logits = sabre.base_model.classifier(filtered)
            else:
                logits = sabre(batch)
            if logits.shape != (len(batch), 10) or not torch.isfinite(logits).all().item():
                raise RuntimeError(f"{model_name} returned invalid logits")
            predictions.extend(logits.argmax(dim=1).tolist())
        return predictions
    finally:
        core.use_rand = use_rand
        core.apply_wavelet_processing = original_filter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--per-class", type=int, default=50, choices=range(1, 1001), metavar="1-1000")
    parser.add_argument("--condition", choices=("clean", "gaussian_noise", "gaussian_blur"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    assets_root = args.assets_root.resolve()
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "2")))
    torch.set_num_interop_threads(1)
    sabre, baseline = load_models(assets_root)
    images, labels, indices = load_images(assets_root / "input/cifar10_test_batch", args.per_class)
    conditions = build_conditions(images)
    check_inputs(conditions, labels, indices, args.per_class, sabre)
    if args.condition:
        conditions = {args.condition: conditions[args.condition]}

    rows = []
    with torch.no_grad():
        for condition, condition_images in conditions.items():
            for model in (
                "at_resnet18", "sabre_full", "sabre_no_randomization",
                "sabre_no_coefficient_filter", "sabre_no_reconstruction",
            ):
                start = time.monotonic()
                predictions = predict(model, condition_images, args.seed, 20, sabre, baseline)
                correct = int((np.asarray(predictions) == labels).sum())
                print(f"seed={args.seed} {condition} {model} {correct}/{len(labels)} "
                      f"elapsed={time.monotonic() - start:.2f}s", flush=True)
                rows.extend(
                    (args.seed, condition, model, int(index), int(label), predicted)
                    for index, label, predicted in zip(indices, labels, predictions, strict=True)
                )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    temporary = args.output.with_suffix(".pending")
    with temporary.open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("seed", "condition", "model", "index", "label", "prediction"))
        writer.writerows(rows)
    temporary.rename(args.output)
    print(f"Saved {len(rows)} predictions: {args.output}", flush=True)


if __name__ == "__main__":
    main()
