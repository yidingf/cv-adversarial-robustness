"""Check the Addepalli2021Towards_RN18 corruption predictions and compare them with the Dec 2 models.

Uses only the Python standard library. Writes summary.json and model_comparison.csv to a new directory.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random

CONDITIONS = ("clean", "gaussian_noise", "gaussian_blur")
NEW_MODEL = "at_resnet18_addepalli2021towards"
LABELS_SHA256 = "e71765bc7446f2a3f16cfc9b29283ab7f4898f448ef23cf197a7bc3f61c2bcec"
SAMPLE_COUNT = 10000
BOOTSTRAP_SEED = 913  # same as the Dec 2 summary
BOOTSTRAP_REPLICATES = 4000


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def correctness(path, model, seed, labels, condition):
    """Per-image 0/1 correctness, in index order, for one model, seed and condition."""
    found = {}
    for row in rows(path):
        if row["model"] != model or row["seed"] != str(seed) or row["condition"] != condition:
            continue
        index = int(row["index"])
        if index in found or int(row["label"]) != labels[index]:
            raise ValueError(f"{path}: duplicate index or wrong label at {index}")
        found[index] = int(int(row["prediction"]) == labels[index])
    if sorted(found) != list(range(SAMPLE_COUNT)):
        raise ValueError(f"{path}: {model} {condition} seed {seed} does not cover all {SAMPLE_COUNT} images")
    return [found[index] for index in range(SAMPLE_COUNT)]


def interval(paired, groups, rng):
    sums = []
    for _ in range(BOOTSTRAP_REPLICATES):
        sampled = [index for group in groups for index in rng.choices(group, k=len(group))]
        sums.append(sum(map(paired.__getitem__, sampled)))
    sums.sort()
    tail = BOOTSTRAP_REPLICATES // 40
    return [sums[tail], sums[-tail - 1]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True, help="at2021_full.csv from the lab run")
    parser.add_argument("--dec2-results", type=Path, required=True, help="FinalSABRE/results (official_labels.csv, raw/, standard/)")
    parser.add_argument("--liam-per-image", type=Path, required=True, help="Liam's shared-protocol per_image.csv")
    parser.add_argument("--out-dir", type=Path, required=True, help="new directory")
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error(f"Choose a new output directory: {args.out_dir}")

    label_path = args.dec2_results / "official_labels.csv"
    if hashlib.sha256(label_path.read_bytes()).hexdigest() != LABELS_SHA256:
        raise ValueError("official_labels.csv does not match the Dec 2 digest")
    labels = [int(row["label"]) for row in rows(label_path)]
    groups = [[i for i, y in enumerate(labels) if y == c] for c in range(10)]

    new_rows = rows(args.predictions)
    if len(new_rows) != 3 * SAMPLE_COUNT or {r["model"] for r in new_rows} != {NEW_MODEL}:
        raise ValueError("Expected 30,000 rows of the new model")

    summary = {"model": NEW_MODEL, "conditions": {}}
    table = []
    rng = random.Random(BOOTSTRAP_SEED)
    for condition in CONDITIONS:
        new = correctness(args.predictions, NEW_MODEL, 0, labels, condition)
        sabre = [correctness(args.dec2_results / "raw" / f"{condition}-{seed}.csv", "sabre_full", seed, labels, condition)
                 for seed in (17, 83)]
        at2022 = correctness(args.dec2_results / "raw" / f"{condition}-17.csv", "at_resnet18", 17, labels, condition)
        standard = correctness(args.dec2_results / "standard" / "full.csv", "standard_resnet18", 17, labels, condition)
        accuracy = {
            "standard_resnet18": 100 * sum(standard) / SAMPLE_COUNT,
            "at_resnet18_addepalli2022efficient": 100 * sum(at2022) / SAMPLE_COUNT,
            NEW_MODEL: 100 * sum(new) / SAMPLE_COUNT,
            "sabre_full": 100 * (sum(sabre[0]) + sum(sabre[1])) / (2 * SAMPLE_COUNT),
        }
        # Paired differences on the 0-2 scale (two SABRE seeds; deterministic models counted twice).
        scale = 100 / (2 * SAMPLE_COUNT)
        contrasts = {
            "sabre_minus_at2021": [a + b - 2 * n for a, b, n in zip(*sabre, new, strict=True)],
            "standard_minus_at2021": [2 * s - 2 * n for s, n in zip(standard, new, strict=True)],
        }
        entry = {"correct": sum(new), "accuracy_percent": accuracy}
        for name, paired in contrasts.items():
            low, high = interval(paired, groups, rng)
            entry[name] = {"pp": sum(paired) * scale, "paired_bootstrap_95_ci_pp": [low * scale, high * scale]}
        summary["conditions"][condition] = entry
        if condition == "clean":
            liam = {int(r["sample_index"]): int(r["clean_correct"]) for r in rows(args.liam_per_image) if r["attack"] == "PGD"}
            agree = sum(liam[i] == new[i] for i in liam)
            summary["liam_clean_check"] = {
                "shared_images": len(liam), "clean_flags_agreeing": agree,
                "liam_full_test_clean_percent": 80.23, "this_run_full_test_clean_percent": accuracy[NEW_MODEL],
            }
    for model in ("standard_resnet18", "at_resnet18_addepalli2022efficient", NEW_MODEL, "sabre_full"):
        table.append([model] + [f"{summary['conditions'][c]['accuracy_percent'][model]:.2f}" for c in CONDITIONS])

    args.out_dir.mkdir(parents=True)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (args.out_dir / "model_comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "clean_accuracy_percent", "gaussian_noise_accuracy_percent", "gaussian_blur_accuracy_percent"])
        writer.writerows(table)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
