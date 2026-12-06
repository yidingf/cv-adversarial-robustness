"""Validate incoming shared-protocol runs, then atomically generate tables and plots."""
import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def csv_rows(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def audit_run(folder, protocol):
    require((folder/'COMPLETE').is_file(), f'{folder}: missing COMPLETE')
    metadata = json.loads((folder/'metadata.json').read_text())
    require(metadata['smoke'] is False, f'{folder}: real-data results required')
    require(metadata['protocol'] == protocol, f'{folder}: protocol differs from the shared configuration')
    actual_hash = hashlib.sha256(json.dumps(metadata['protocol'], sort_keys=True).encode()).hexdigest()
    require(metadata['protocol_hash'] == actual_hash, f'{folder}: metadata hash does not match its protocol')
    indices = metadata['sample_indices']
    expected = torch.randperm(10000, generator=torch.Generator().manual_seed(protocol['seed']))[:protocol['num_samples']].tolist()
    require(indices == expected, f'{folder}: test indices differ from the shared selection')
    attacks = list(protocol['attacks'])
    require(set(metadata['attacks']) == set(attacks) and len(metadata['attacks']) == len(attacks), f'{folder}: expected ten distinct common attacks')
    records = csv_rows(folder/'per_image.csv')
    keys = [(row['attack'], int(row['sample_index'])) for row in records]
    expected_keys = {(attack, index) for attack in attacks for index in indices}
    require(len(keys) == len(set(keys)) and set(keys) == expected_keys, f'{folder}: missing or duplicate per-image records')
    clean = {}
    labels = {}
    counts = dict.fromkeys(attacks, 0)
    for row in records:
        index = int(row['sample_index'])
        flags = [int(row[name]) for name in ('clean_correct', 'adv_correct', 'robust_correct')]
        require(all(flag in (0, 1) for flag in flags), f'{folder}: invalid correctness flag')
        require(flags[2] == int(flags[0] and flags[1]), f'{folder}: robust_correct logic is inconsistent')
        require(row['model'] == metadata['model'], f'{folder}: per-image model name mismatch')
        label = int(row['label'])
        require(0 <= label < 10, f'{folder}: invalid class label')
        require(labels.setdefault(index, label) == label, f'{folder}: labels differ between attacks')
        require(clean.setdefault(index, flags[0]) == flags[0], f'{folder}: clean outcomes differ between attacks')
        distance = float(row['linf'])
        require(math.isfinite(distance) and 0 <= distance <= protocol['epsilon'] + 1e-5, f'{folder}: recorded perturbation exceeds budget')
        counts[row['attack']] += flags[2]
    summary = csv_rows(folder/'summary.csv')
    require(len(summary) == len(attacks) and {row['attack'] for row in summary} == set(attacks), f'{folder}: incomplete summary')
    subset_clean = sum(clean.values())/len(indices)
    for row in summary:
        require(row['model'] == metadata['model'], f'{folder}: summary model mismatch')
        require(row['smoke'].lower() == 'false', f'{folder}: summary smoke flag mismatch')
        require(row['protocol_hash'] == actual_hash, f'{folder}: summary hash mismatch')
        require(int(row['num_samples']) == len(indices), f'{folder}: sample count mismatch')
        require(int(row['random_seed']) == protocol['seed'], f'{folder}: seed mismatch')
        require(float(row['epsilon']) == protocol['epsilon'], f'{folder}: epsilon mismatch')
        require(abs(float(row['subset_clean_accuracy'])-subset_clean) < 1e-10, f'{folder}: subset clean total mismatch')
        require(abs(float(row['robust_accuracy'])-counts[row['attack']]/len(indices)) < 1e-10, f'{folder}: robust accuracy mismatch')
        runtime = float(row['runtime'])
        require(math.isfinite(runtime) and runtime >= 0, f'{folder}: runtime must be finite and nonnegative')
    full_clean = {float(row['clean_accuracy']) for row in summary}
    require(len(full_clean) == 1 and all(0 <= value <= 1 for value in full_clean), f'{folder}: inconsistent reported full-test clean accuracy')
    return metadata, labels


def make_report_figures(folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    rows = csv_rows(folder/'all_attacks.csv')
    main = csv_rows(folder/'main_table.csv')
    attacks = list(dict.fromkeys(row['attack'] for row in rows))
    models = [row['model'] for row in main]
    scores = {(row['model'], row['attack']): float(row['robust_accuracy'])*100 for row in rows}
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(attacks))
    width = .8/len(models)
    for position, model in enumerate(models):
        ax.bar(x+(position-(len(models)-1)/2)*width, [scores[(model, attack)] for attack in attacks], width=width, label=model)
    ax.set(xticks=x, xticklabels=attacks, ylabel='Robust accuracy (%)', ylim=(0, 100), title='Shared-protocol adversarial evaluation')
    ax.tick_params(axis='x', rotation=35)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(folder/'attack_comparison.png', dpi=200)
    plt.close(fig)
    with (folder/'main_table_percent.csv').open('w', newline='') as stream:
        columns = ['model', 'clean_full_percent', 'clean_subset_percent', 'PGD_percent', 'AutoAttack_percent', 'worst_case_percent']
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in main:
            writer.writerow(dict(zip(columns, [row['model']] + [round(float(row[key])*100, 6) for key in ['clean_accuracy', 'subset_clean_accuracy', 'PGD', 'AutoAttack', 'worst_case_accuracy']])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', type=Path)
    parser.add_argument('--protocol', type=Path, default=ROOT/'config/protocol.json')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    require(not args.out.exists(), 'Choose a new output directory')
    models = set()
    reference_labels = None
    submissions = []
    for folder in args.runs:
        metadata, labels = audit_run(folder, protocol)
        require(metadata['model'] not in models, 'Each model must appear only once')
        require(reference_labels is None or labels == reference_labels, 'Class labels differ across model submissions')
        reference_labels = labels
        models.add(metadata['model'])
        submissions.append(dict(model=metadata['model'], run=str(folder.resolve()), checkpoint_info=metadata.get('checkpoint_info', ''), protocol_hash=metadata['protocol_hash']))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.finalize-', dir=args.out.parent) as temporary:
        stage = Path(temporary)/'summary'
        # Canonicalize representation in temporary metadata so semantically equal
        # protocols with different JSON number formatting can be compared.
        canonical_hash = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
        normalized_runs = []
        for position, folder in enumerate(args.runs):
            normalized = Path(temporary)/f'run-{position}'
            shutil.copytree(folder, normalized)
            metadata = json.loads((normalized/'metadata.json').read_text())
            metadata['protocol'] = protocol
            metadata['protocol_hash'] = canonical_hash
            metadata['attacks'] = list(protocol['attacks'])
            (normalized/'metadata.json').write_text(json.dumps(metadata))
            rows = csv_rows(normalized/'summary.csv')
            by_attack = {row['attack']: row for row in rows}
            rows = [by_attack[attack] for attack in protocol['attacks']]
            for row in rows:
                row['protocol_hash'] = canonical_hash
            with (normalized/'summary.csv').open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            normalized_runs.append(normalized)
        environment = dict(os.environ)
        environment.setdefault('MPLCONFIGDIR', str(Path(temporary)/'mpl'))
        subprocess.run([sys.executable, str(ROOT/'summarize.py'), *map(str, normalized_runs), '--out', str(stage)], check=True, env=environment)
        make_report_figures(stage)
        manifest = dict(submissions=submissions, models_received=len(models), intended_comparison_model_count=3,
                        three_model_count_reached=len(models)==3,
                        interpretation='Count checks do not establish that submitted models cover the three intended roles. Confirm checkpoint identities before final comparison.',
                        provenance_limits=['Full-test clean accuracy is reported by model owners.', 'Recorded distances are checked against epsilon; adversarial tensors are absent.'])
        (stage/'validation.json').write_text(json.dumps(manifest, indent=2)+'\n')
        stage.rename(args.out)
    print(f'Validated {len(models)} model submissions; outputs saved to {args.out}')


if __name__ == '__main__':
    main()
