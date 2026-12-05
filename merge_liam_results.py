
import csv
import json
from pathlib import Path

RUNS = [
    "liam_fgsm_pgd_1000",
    "liam_ffgsm_bim_1000",
    "liam_mifgsm_tifgsm_1000",
    "liam_eotpgd_1000",
    "liam_apgd_1000",
    "liam_fab_1000",
    "liam_autoattack_1000",
]

ATTACKS = [
    "FGSM", "FFGSM", "BIM", "PGD", "EOTPGD",
    "MIFGSM", "TIFGSM", "APGD", "FAB", "AutoAttack"
]

output = Path("results/liam_all_attacks_1000")

# Preserve existing results; never overwrite them.
if output.exists():
    raise FileExistsError(f"Output already exists: {output}")

reference = None
merged_summary = []
merged_images = []
seen_attacks = set()
clean_outcomes = {}

for name in RUNS:
    folder = Path("results") / name

    assert (folder / "COMPLETE").exists(), name

    metadata = json.loads(
        (folder / "metadata.json").read_text()
    )

    signature = (
        metadata["model"],
        metadata["factory"],
        metadata["checkpoint_info"],
        metadata["protocol_hash"],
        tuple(metadata["sample_indices"]),
        metadata["smoke"],
    )

    if reference is None:
        reference = signature
        base_metadata = metadata.copy()
    else:
        assert signature == reference, f"Mismatch: {name}"

    assert metadata["smoke"] is False

    with (folder / "summary.csv").open(newline="") as f:
        reader = csv.DictReader(f)
        summary_fields = reader.fieldnames
        assert summary_fields is not None, "Missing summary CSV header"
        summary_rows = list(reader)

    with (folder / "per_image.csv").open(newline="") as f:
        reader = csv.DictReader(f)
        image_fields = reader.fieldnames
        assert image_fields is not None, "Missing per-image CSV header"
        image_rows = list(reader)


    run_attacks = set(metadata["attacks"])

    assert {r["attack"] for r in summary_rows} == run_attacks
    assert len(summary_rows) == len(run_attacks)
    assert not (seen_attacks & run_attacks)

    seen_attacks.update(run_attacks)

    expected_ids = set(metadata["sample_indices"])

    for row in image_rows:
        idx = int(row["sample_index"])
        attack = row["attack"]
        clean = int(row["clean_correct"])

        assert attack in run_attacks
        assert idx in expected_ids

        if idx in clean_outcomes:
            assert clean_outcomes[idx] == clean
        else:
            clean_outcomes[idx] = clean

    assert len(image_rows) == (
        len(expected_ids) * len(run_attacks)
    )
    assert len({
        (r["attack"], r["sample_index"])
        for r in image_rows
    }) == len(image_rows)

    merged_summary.extend(summary_rows)
    merged_images.extend(image_rows)

assert seen_attacks == set(ATTACKS)
assert len(clean_outcomes) == 1000
assert len(merged_summary) == 10
assert len(merged_images) == 10000

base_metadata["attacks"] = ATTACKS
base_metadata["merged_from"] = RUNS

output.mkdir(parents=True)

(output / "metadata.json").write_text(
    json.dumps(base_metadata, indent=2)
)

with (output / "summary.csv").open(
    "w", newline=""
) as f:
    writer = csv.DictWriter(f, fieldnames=summary_fields)
    writer.writeheader()
    writer.writerows(merged_summary)

with (output / "per_image.csv").open(
    "w", newline=""
) as f:
    writer = csv.DictWriter(f, fieldnames=image_fields)
    writer.writeheader()
    writer.writerows(merged_images)

(output / "COMPLETE").write_text(
    "All ten attacks completed and merged.\n"
)

print("Merge successful!")
print("Model:", base_metadata["model"])
print("Attacks:", len(merged_summary))
print("Per-image records:", len(merged_images))
print("Output:", output)
