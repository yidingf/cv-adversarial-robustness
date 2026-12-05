"""Audit submitted experiment files and rebuild evidence tables without model inference."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import torch


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, default=Path('config/protocol.json'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--source-commit', required=True)
    args = parser.parse_args()
    require(not args.out.exists(), 'Choose a new audit output directory')
    source = args.source
    folder = source / 'deliverables/liam_adversarial_resnet18/run'
    metadata = json.loads((folder / 'metadata.json').read_text())
    protocol = json.loads(args.protocol.read_text())
    summary = read_csv(folder / 'summary.csv')
    images = read_csv(folder / 'per_image.csv')
    checks = []

    def check(condition, name):
        require(condition, name)
        checks.append(name)

    check((folder / 'COMPLETE').is_file(), 'Completion marker exists')
    check(metadata['smoke'] is False, 'Submission is a real-data run')
    check(metadata['protocol'] == protocol, 'Full protocol matches shared configuration')
    protocol_hash = hashlib.sha256(json.dumps(metadata['protocol'], sort_keys=True).encode()).hexdigest()
    check(metadata['protocol_hash'] == protocol_hash, 'Recorded protocol hash recomputes correctly')
    indices = metadata['sample_indices']
    expected_indices = torch.randperm(10000, generator=torch.Generator().manual_seed(protocol['seed']))[:protocol['num_samples']].tolist()
    check(indices == expected_indices, 'Test indices match seeded shared selection')
    attacks = list(protocol['attacks'])
    check(len(summary) == 10 and {row['attack'] for row in summary} == set(attacks), 'Ten distinct attack summary rows exist')
    expected = {(attack, index) for attack in attacks for index in indices}
    keys = [(row['attack'], int(row['sample_index'])) for row in images]
    check(len(keys) == len(set(keys)) and set(keys) == expected, 'Exactly 10000 unique expected per-image records exist')
    clean = {}
    labels = {}
    worst = dict.fromkeys(indices, True)
    failures_by_attack = {}
    for row in images:
        index = int(row['sample_index'])
        label = int(row['label'])
        clean_value = int(row['clean_correct'])
        adv_value = int(row['adv_correct'])
        robust = int(row['robust_correct'])
        distance = float(row['linf'])
        require(row['model'] == metadata['model'], 'Per-image model mismatch')
        require(0 <= label < 10, 'Invalid class label')
        require(all(value in (0, 1) for value in (clean_value, adv_value, robust)), 'Invalid correctness flag')
        require(robust == int(clean_value and adv_value), 'Robust correctness logic mismatch')
        require(clean.setdefault(index, clean_value) == clean_value, 'Clean outcome varies between attacks')
        require(labels.setdefault(index, label) == label, 'Label varies between attacks')
        require(math.isfinite(distance) and 0 <= distance <= protocol['epsilon'] + 1e-5, 'Recorded perturbation outside tolerance')
        worst[index] &= bool(robust)
        if not robust:
            failures_by_attack.setdefault(row['attack'], set()).add(index)
    checks.append('Models, labels, correctness logic and recorded perturbations are consistent')
    clean_subset = sum(clean.values()) / len(indices)
    counts = Counter(row['attack'] for row in images if int(row['robust_correct']))
    by_attack = {row['attack']: row for row in summary}
    table = []
    for attack in attacks:
        row = by_attack[attack]
        require(row['model'] == metadata['model'], 'Summary model mismatch')
        require(int(row['num_samples']) == len(indices), 'Summary sample count mismatch')
        require(row['protocol_hash'] == protocol_hash, 'Summary hash mismatch')
        require(row['smoke'].lower() == 'false', 'Summary smoke marker mismatch')
        require(int(row['random_seed']) == protocol['seed'], 'Summary seed mismatch')
        require(float(row['epsilon']) == protocol['epsilon'], 'Summary epsilon mismatch')
        require(abs(float(row['subset_clean_accuracy']) - clean_subset) < 1e-12, 'Subset clean accuracy mismatch')
        require(abs(float(row['robust_accuracy']) - counts[attack] / len(indices)) < 1e-12, 'Robust accuracy mismatch')
        runtime = float(row['runtime'])
        require(math.isfinite(runtime) and runtime >= 0, 'Invalid runtime')
        table.append(dict(attack=attack, correct=counts[attack], total=len(indices), accuracy_percent=counts[attack] / 10, runtime_seconds=runtime))
    clean_full = {float(row['clean_accuracy']) for row in summary}
    check(len(clean_full) == 1 and 0 <= next(iter(clean_full)) <= 1, 'Reported full-test clean accuracy is consistent across summaries')
    checks.append('All per-attack accuracy totals, sample counts and subset clean metrics recompute correctly')
    worst_count = sum(worst.values())
    auto_only = {index for index in indices if index not in failures_by_attack['AutoAttack']}
    extra_failures = sorted(index for index in auto_only if not worst[index])
    main_row = dict(model=metadata['model'], full_test_clean_reported=next(iter(clean_full)), subset_clean=clean_subset,
                    PGD=counts['PGD']/len(indices), AutoAttack=counts['AutoAttack']/len(indices),
                    worst_case=worst_count/len(indices), worst_case_correct=worst_count, total=len(indices))

    # Independently recompute the standard-model corruption pilot from predictions.
    standard_dir = source / 'pilots/standard_resnet18/evidence'
    standard = read_csv(standard_dir / 'predictions.csv')
    standard_meta = json.loads((standard_dir / 'metadata.json').read_text())
    conditions = ('clean', 'gaussian_noise', 'gaussian_blur')
    standard_summary = {row['condition']: row for row in read_csv(standard_dir / 'summary.csv')}
    standard_labels = {}
    standard_scores = {}
    standard_keys = set()
    for row in standard:
        index = int(row['test_index'] if 'test_index' in row else row['index'])
        label = int(row['label'])
        pred = int(row['prediction'])
        key = (row['condition'], index)
        require(key not in standard_keys, 'Duplicate standard prediction')
        standard_keys.add(key)
        require(standard_labels.setdefault(index, label) == label, 'Standard pilot labels inconsistent')
        require(0 <= label < 10 and 0 <= pred < 10, 'Invalid standard class')
    require(standard_keys == {(condition, index) for condition in conditions for index in standard_meta['sample_indices']}, 'Standard pilot coverage mismatch')
    for condition in conditions:
        rows = [row for row in standard if row['condition'] == condition]
        score = sum(row['prediction'] == row['label'] for row in rows) / len(rows)
        require(abs(score - float(standard_summary[condition]['accuracy'])) < 1e-12, 'Standard pilot accuracy mismatch')
        standard_scores[condition] = score * 100
    check(len(standard_labels) == 500 and sorted(Counter(standard_labels.values()).values()) == [50]*10, 'Standard pilot has 500 paired images, 50 per class, and recomputed accuracies')

    sabre_dir = source / 'pilots/sabre_corruptions/evidence'
    sabre_summary = json.loads((sabre_dir / 'summary.json').read_text())
    for seed in (17, 83):
        records = read_csv(sabre_dir / f'{seed}.csv')
        for row in records:
            index = int(row['index'])
            require(index in standard_labels and standard_labels[index] == int(row['label']), 'Corruption pilots have different images/labels')
        for condition in conditions:
            for model in ('sabre_full', 'sabre_no_randomization', 'sabre_no_coefficient_filter', 'sabre_no_reconstruction', 'at_resnet18'):
                selected = [row for row in records if row['condition'] == condition and row['model'] == model]
                require(len(selected) == 500 and len({row['index'] for row in selected}) == 500, 'SABRE pilot coverage mismatch')
                correct = sum(row['prediction'] == row['label'] for row in selected)
                position = (17, 83).index(seed)
                require(correct == sabre_summary['conditions'][condition][model]['correct_by_seed'][position], 'SABRE pilot count mismatch')
    checks.append('Both SABRE seed files reproduce reported counts and match standard-pilot images and labels')
    pilot = [dict(model='Standard ResNet-18', checkpoint='huyvnphan/PyTorch_CIFAR10', **standard_scores)]
    for model, title in [('at_resnet18', 'Pilot AT reference'), ('sabre_full', 'Full SABRE')]:
        pilot.append(dict(model=title, checkpoint='Addepalli2022 pilot checkpoint' if model == 'at_resnet18' else 'Recovered SABRE checkpoint',
                          **{condition: sabre_summary['conditions'][condition][model]['accuracy_percent'] for condition in conditions}))
    inventory = [
        dict(owner='Liam', experiment='Ten common attacks', status='Submitted; numeric audit passed', missing='Independent full-clean and checkpoint verification remain provenance limits'),
        dict(owner='Hanbing', experiment='Standard model ten common attacks', status='Pending repository delivery', missing='COMPLETE, metadata.json, summary.csv, per_image.csv; checkpoint source/hash'),
        dict(owner='Yinuo', experiment='SABRE ten common attacks', status='Pending repository delivery', missing='COMPLETE, metadata.json, summary.csv, per_image.csv; prediction policy'),
        dict(owner='Yinuo', experiment='BPDA+EOT and four preprocessing configurations', status='Pending repository delivery', missing='Clean, PGD, EOT-PGD and BPDA+EOT results plus per-image records and adaptive settings'),
    ]
    args.out.mkdir(parents=True)
    write_csv(args.out/'liam_attacks.csv', table)
    write_csv(args.out/'liam_main.csv', [main_row])
    write_csv(args.out/'corruption_pilot.csv', pilot)
    write_csv(args.out/'delivery_status.csv', inventory)
    write_csv(args.out/'autoattack_survivors_broken_elsewhere.csv', [dict(sample_index=index, successful_attacks='|'.join(attack for attack in attacks if index in failures_by_attack.get(attack, set()))) for index in extra_failures])
    manifest = {str(path.relative_to(source)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(source.rglob('*')) if path.is_file()}
    report = dict(source_commit=args.source_commit, passed_checks=checks, liam=main_row,
                  extra_failures_beyond_autoattack=extra_failures,
                  provenance_limits=['Recorded Linf values were checked; adversarial tensors are unavailable for independent norm recomputation.',
                                     'Full-test clean accuracy is owner-reported. Per-image evidence independently confirms only the 1000-image subset.',
                                     'Checkpoint digest is documented but weights are absent from this snapshot.',
                                     'Original seven separate run directories are unavailable; merged files are the audited evidence.'],
                  source_sha256=manifest, inventory=inventory)
    (args.out/'audit.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(passed=len(checks), main=main_row, extra_failures=extra_failures), indent=2))


if __name__ == '__main__':
    main()
