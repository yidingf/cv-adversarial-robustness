"""Verify and summarize paired predictions from the two midpoint pilot runs."""

import argparse
import csv
import json
from pathlib import Path
import random


SEEDS = (17, 83)
CONDITIONS = ("clean", "gaussian_noise", "gaussian_blur")
MODELS = (
    "sabre_full", "sabre_no_randomization", "sabre_no_coefficient_filter",
    "sabre_no_reconstruction", "at_resnet18",
)
SAMPLES = 500


def read_predictions(prediction_dir):
    assignments = {}
    predictions = {}
    for seed in SEEDS:
        with (prediction_dir / f"{seed}.csv").open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                index = int(row["index"])
                label = int(row["label"])
                predicted = int(row["prediction"])
                key = (int(row["seed"]), row["condition"], row["model"], index)
                if key in predictions or key[0] != seed:
                    raise ValueError(f"Unexpected or duplicate result: {key}")
                if not (0 <= index < 10000 and 0 <= label <= 9 and 0 <= predicted <= 9):
                    raise ValueError(f"Invalid prediction: {row}")
                if assignments.setdefault(index, label) != label:
                    raise ValueError(f"Inconsistent label for index {index}")
                predictions[key] = int(predicted == label)
    if len(assignments) != SAMPLES or len(predictions) != len(SEEDS)*len(CONDITIONS)*len(MODELS)*SAMPLES:
        raise ValueError("Wrong number of inputs or predictions")
    return assignments, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    assignments, predictions = read_predictions(args.predictions)
    groups = [[index for index, answer in sorted(assignments.items()) if answer == label]
              for label in range(10)]
    if any(len(group) != 50 for group in groups):
        raise ValueError("Expected 50 samples per class")
    all_indices = sorted(assignments)
    rng = random.Random(913)
    resamples = [
        [index for group in groups for index in rng.choices(group, k=len(group))]
        for _ in range(4000)
    ]
    table = {}
    for condition in CONDITIONS:
        table[condition] = {}
        for model in MODELS:
            counts = [sum(predictions[(seed, condition, model, index)] for index in all_indices)
                      for seed in SEEDS]
            estimates = {
                "correct_by_seed": counts,
                "accuracy_percent": 100 * sum(counts) / (SAMPLES * len(SEEDS)),
                "accuracy_percent_by_seed": [100 * count / SAMPLES for count in counts],
            }
            if model.startswith("sabre_") and model != "sabre_full":
                differences = {
                    index: sum(predictions[(seed, condition, "sabre_full", index)]
                               - predictions[(seed, condition, model, index)] for seed in SEEDS)
                    for index in all_indices
                }
                scale = 100 / (SAMPLES * len(SEEDS))
                samples = sorted(sum(differences[index] for index in draw) * scale for draw in resamples)
                estimates["full_minus_variant_pp"] = sum(differences.values()) * scale
                estimates["paired_bootstrap_95_ci_pp"] = [samples[100], samples[3899]]
            if model in ("at_resnet18", "sabre_no_randomization"):
                if any(predictions[(SEEDS[0], condition, model, index)] !=
                       predictions[(SEEDS[1], condition, model, index)] for index in all_indices):
                    raise ValueError(f"Deterministic control changed between seeds: {model}")
            table[condition][model] = estimates

    summary = {
        "sample_count": SAMPLES, "seeds": SEEDS, "bootstrap_replicates": len(resamples),
        "bootstrap_unit": "test image, stratified by class, fixed two-seed average",
        "conditions": table,
    }
    with args.output.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(summary, file, indent=2)
        file.write("\n")
    print(f"Verified {len(predictions)} paired predictions over {SAMPLES} official test images.")
    for model in MODELS:
        print(model, [round(table[condition][model]["accuracy_percent"], 2) for condition in CONDITIONS])


if __name__ == "__main__":
    main()
