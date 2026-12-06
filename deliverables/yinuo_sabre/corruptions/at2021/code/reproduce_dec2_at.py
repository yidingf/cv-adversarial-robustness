"""Gate: re-score the Dec 2 AT reference (Addepalli2022Efficient_RN18) and require identical predictions.

If this passes, the new run uses the same inputs, environment and numerics as the Dec 2 run.
"""

import argparse
import csv
import os
from pathlib import Path

import torch

from load_models import load_models
from run_pilot import build_conditions, load_images, predict


def archived_predictions(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return {int(row["index"]): int(row["prediction"]) for row in csv.DictReader(stream) if row["model"] == "at_resnet18"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-root", type=Path, required=True)
    parser.add_argument("--dec2-raw", type=Path, required=True, help="Dec 2 raw/ folder with clean-17.csv and the others")
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "2")))
    torch.set_num_interop_threads(1)
    assets_root = args.assets_root.resolve()
    sabre, baseline = load_models(assets_root)
    images, labels, indices = load_images(assets_root / "input" / "cifar10_test_batch", 1000)
    conditions = build_conditions(images)
    with torch.no_grad():
        for condition, condition_images in conditions.items():
            predictions = predict("at_resnet18", condition_images, 17, 20, sabre, baseline)
            archived = archived_predictions(args.dec2_raw / f"{condition}-17.csv")
            if len(archived) != len(indices):
                raise ValueError(f"{condition}: archived file has {len(archived)} AT rows")
            differ = sum(archived[int(index)] != predicted for index, predicted in zip(indices, predictions, strict=True))
            correct = sum(int(p == y) for p, y in zip(predictions, labels.tolist(), strict=True))
            print(f"{condition} at_resnet18 {correct}/{len(labels)} differing_from_dec2={differ}", flush=True)
            if differ:
                raise SystemExit(f"{condition}: {differ} predictions differ from the Dec 2 run")
    print("Dec 2 AT predictions reproduced exactly for all three conditions.", flush=True)


if __name__ == "__main__":
    main()
