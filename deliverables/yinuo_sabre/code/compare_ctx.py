"""Compare the old transform-only BPDA with the context BPDA, image by image.

Reads team-schema run directories (metadata.json, per_image.csv, COMPLETE).
Writes one CSV and prints a Markdown table. Needs only the standard library.
"""

import argparse
import csv
import json
from pathlib import Path


VARIANTS = ('full', 'no_randomization', 'no_coefficient_filter')


def read_run(folder):
    folder = Path(folder)
    if not (folder / 'COMPLETE').is_file():
        raise ValueError(f'{folder}: missing COMPLETE')
    metadata = json.loads((folder / 'metadata.json').read_text(encoding='utf-8'))
    with (folder / 'per_image.csv').open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    runs = {}
    for row in rows:
        runs.setdefault(row['attack'], {})[int(row['sample_index'])] = row
    indices = metadata['sample_indices']
    for attack, by_index in runs.items():
        if sorted(by_index) != sorted(indices) or len(by_index) != len(indices):
            raise ValueError(f'{folder}: {attack} does not cover the recorded sample indices')
    return metadata, runs


def counts(by_index):
    rows = by_index.values()
    clean = sum(r['clean_correct'] == '1' for r in rows)
    robust = sum(r['robust_correct'] == '1' for r in rows)
    return {
        'num_samples': len(by_index),
        'subset_clean_accuracy': clean / len(by_index),
        'robust_accuracy': robust / len(by_index),
        'correct_to_wrong': sum(r['clean_correct'] == '1' and r['adv_correct'] == '0' for r in rows),
        'wrong_to_correct': sum(r['clean_correct'] == '0' and r['adv_correct'] == '1' for r in rows),
        'max_linf': max(float(r['linf']) for r in rows),
    }


def worst_case(runs, attacks, indices):
    survivors = sum(all(runs[a][i]['robust_correct'] == '1' for a in attacks) for i in indices)
    return survivors / len(indices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shared', required=True, type=Path, help='ten-attack shared run for full SABRE')
    parser.add_argument('--old', required=True, type=Path, help='folder with old adaptive runs, one per variant')
    parser.add_argument('--new', required=True, type=Path, help='folder with context-BPDA runs, one per variant')
    parser.add_argument('--new-attack', default='BPDAEOTCTX')
    parser.add_argument('--out', required=True, type=Path, help='new CSV file')
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)

    shared_meta, shared = read_run(args.shared)
    indices = shared_meta['sample_indices']
    labels = {i: shared['PGD'][i]['label'] for i in indices}
    rows = []
    for variant in VARIANTS:
        new_folder = args.new / variant
        if not new_folder.is_dir():
            continue
        new_meta, new_runs = read_run(new_folder)
        old_meta, old_runs = read_run(args.old / variant)
        for meta, runs in ((new_meta, new_runs), (old_meta, old_runs)):
            if meta['sample_indices'] != indices:
                raise ValueError(f'{variant}: sample indices differ from the shared run')
            for by_index in runs.values():
                if any(by_index[i]['label'] != labels[i] for i in indices):
                    raise ValueError(f'{variant}: labels differ from the shared run')
        sources = [('old', attack, old_runs[attack]) for attack in old_runs]
        sources.append(('new', args.new_attack, new_runs[args.new_attack]))
        for source, attack, by_index in sources:
            rows.append({'variant': variant, 'source': source, 'attack': attack, **counts(by_index)})
        if variant == 'full':
            combined = dict(shared)
            combined[args.new_attack] = new_runs[args.new_attack]
            shared_attacks = list(shared)
            rows.append({'variant': variant, 'source': 'shared', 'attack': f'worst case of {len(shared_attacks)} shared attacks',
                         'num_samples': len(indices), 'robust_accuracy': worst_case(shared, shared_attacks, indices)})
            rows.append({'variant': variant, 'source': 'shared+new', 'attack': f'worst case of {len(shared_attacks)} shared attacks + {args.new_attack}',
                         'num_samples': len(indices), 'robust_accuracy': worst_case(combined, shared_attacks + [args.new_attack], indices)})

    fields = ['variant', 'source', 'attack', 'num_samples', 'subset_clean_accuracy', 'robust_accuracy',
              'correct_to_wrong', 'wrong_to_correct', 'max_linf']
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print('| variant | source | attack | robust acc | correct→wrong | wrong→correct |')
    print('|---|---|---|---|---|---|')
    for row in rows:
        print(f"| {row['variant']} | {row['source']} | {row['attack']} | {row['robust_accuracy']:.3f} | "
              f"{row.get('correct_to_wrong', '')} | {row.get('wrong_to_correct', '')} |")


if __name__ == '__main__':
    main()
