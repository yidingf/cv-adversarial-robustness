
import csv
import json
from pathlib import Path

runs = [
    "liam_fgsm_pgd_1000",
    "liam_ffgsm_bim_1000",
    "liam_mifgsm_tifgsm_1000",
    "liam_eotpgd_1000",
    "liam_apgd_1000",
    "liam_fab_1000",
    "liam_autoattack_1000",
]

expected_attacks = {
    "FGSM", "FFGSM", "BIM", "PGD", "EOTPGD",
    "MIFGSM", "TIFGSM", "APGD", "FAB", "AutoAttack"
}

results = {}
clean_status = {}
reference = None
sample_ids = None

for run_name in runs:
    path = Path("results") / run_name

    assert (path / "COMPLETE").exists(), f"Incomplete: {run_name}"

    metadata = json.loads(
        (path / "metadata.json").read_text()
    )

    signature = (
        metadata["model"],
        metadata["protocol_hash"],
        tuple(metadata["sample_indices"]),
        metadata["smoke"],
        metadata["checkpoint_info"],
    )

    if reference is None:
        reference = signature
        sample_ids = set(metadata["sample_indices"])
    else:
        assert signature == reference, (
            f"Configuration mismatch: {run_name}"
        )

    assert metadata["smoke"] is False
    assert sample_ids is not None
    assert len(sample_ids) == 1000

    with (path / "per_image.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        attack = row["attack"]
        idx = int(row["sample_index"])
        clean = int(row["clean_correct"])
        robust = int(row["robust_correct"])

        assert attack in metadata["attacks"]
        assert idx in sample_ids

        if idx in clean_status:
            assert clean_status[idx] == clean
        else:
            clean_status[idx] = clean

        if attack not in results:
            results[attack] = {}

        assert idx not in results[attack], (
            f"Duplicate: {attack}, {idx}"
        )

        results[attack][idx] = robust

assert sample_ids is not None, "No sample IDs loaded"

assert set(results) == expected_attacks
assert set(clean_status) == sample_ids

for attack in results:
    assert set(results[attack]) == sample_ids

print("All ten attacks validated.")
print("Number of images:", len(sample_ids))

print("\nPer-attack robust accuracy:")
for attack in sorted(results):
    accuracy = sum(results[attack].values()) / len(sample_ids)
    print(f"{attack}: {accuracy * 100:.2f}%")

worst_count = sum(
    clean_status[idx] == 1
    and all(results[attack][idx] == 1 for attack in results)
    for idx in sample_ids
)

worst_accuracy = worst_count / len(sample_ids)

print("\nWorst-case robust accuracy:")
print(f"Correct under ALL attacks: {worst_count}/1000")
print(f"Worst-case Accuracy: {worst_accuracy * 100:.2f}%")
