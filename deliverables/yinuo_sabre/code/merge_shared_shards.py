"""Validate disjoint SABRE shared-attack shards and publish one canonical run."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from organize_results import SHARED_ATTACKS, audit_run, require


SUMMARY_FIELDS = (
    'model', 'attack', 'epsilon', 'num_samples', 'clean_accuracy', 'subset_clean_accuracy',
    'robust_accuracy', 'random_seed', 'runtime', 'protocol_hash', 'smoke',
)
IMAGE_FIELDS = (
    'model', 'attack', 'sample_index', 'label', 'clean_correct', 'adv_correct', 'robust_correct', 'linf',
)
SHARDS = {
    'light': tuple(attack for attack in SHARED_ATTACKS if attack not in ('EOTPGD', 'FAB', 'AutoAttack')),
    'eotpgd': ('EOTPGD',),
    'fab': ('FAB',),
    'autoattack': ('AutoAttack',),
}


def read_rows(path, fields):
    with path.open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream, strict=True)
        require(tuple(reader.fieldnames or ()) == fields, f'{path}: CSV fields differ from the evaluator schema')
        rows = list(reader)
    require(all(None not in row and None not in row.values() for row in rows),
            f'{path}: a CSV row has the wrong number of fields')
    return rows


def write_rows(path, fields, rows):
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def common_metadata(metadata, folder):
    protocol = metadata['protocol']
    require(protocol['dataset'] == 'CIFAR10' and tuple(protocol['attacks']) == SHARED_ATTACKS,
            f'{folder}: expected the canonical CIFAR-10 attack configuration')
    require(protocol['seed'] == 2026, f'{folder}: seed differs from shared protocol')
    for field in ('model', 'factory', 'checkpoint_info', 'gpu'):
        require(isinstance(metadata.get(field), str) and metadata[field].strip(),
                f'{folder}: missing {field} provenance')
    device = metadata['device']
    require(device == 'cuda' or (device.startswith('cuda:') and device[5:].isdigit()),
            f'{folder}: expected a CUDA device')
    require(metadata.get('sabre_variant') == 'full', f'{folder}: expected the full SABRE variant')
    require('shards' not in metadata, f'{folder}: expected an original shard')
    return {field: value for field, value in metadata.items() if field != 'attacks'}


def collect_shards(root):
    reference = None
    shared_metadata = None
    summary_by_attack, images_by_key, provenance = {}, {}, []
    for name, expected_attacks in SHARDS.items():
        folder = root / 'staging' / 'shared' / name
        shard = audit_run(folder, expected_attacks)
        metadata = common_metadata(shard.metadata, folder)
        if reference is None:
            reference = shard
            shared_metadata = metadata
        else:
            differences = sorted(field for field in metadata.keys() | shared_metadata.keys()
                                 if field not in metadata or field not in shared_metadata
                                 or metadata[field] != shared_metadata[field])
            require(not differences, f'{folder}: inconsistent shard metadata: {", ".join(differences)}')
            require(reference.labels == shard.labels, f'{folder}: sample labels differ between shards')
            require(reference.clean == shard.clean, f'{folder}: sample clean masks differ between shards')
            require(reference.full_clean_accuracy == shard.full_clean_accuracy,
                    f'{folder}: full clean accuracy differs between shards')

        for row in read_rows(folder / 'summary.csv', SUMMARY_FIELDS):
            attack = row['attack']
            require(attack not in summary_by_attack, f'{folder}: duplicate attack {attack}')
            summary_by_attack[attack] = row
        for row in read_rows(folder / 'per_image.csv', IMAGE_FIELDS):
            key = row['attack'], int(row['sample_index'])
            require(key not in images_by_key, f'{folder}: duplicate attack and sample {key}')
            images_by_key[key] = row
        provenance.append(dict(
            path=folder.relative_to(root).as_posix(),
            attacks=shard.metadata['attacks'],
            sha256={filename: hashlib.sha256((folder / filename).read_bytes()).hexdigest()
                    for filename in ('metadata.json', 'summary.csv', 'per_image.csv', 'COMPLETE')},
        ))

    require(set(summary_by_attack) == set(SHARED_ATTACKS), 'incomplete canonical attack coverage')
    shared_metadata['attacks'] = list(SHARED_ATTACKS)
    shared_metadata['shards'] = provenance
    summary = [summary_by_attack[attack] for attack in SHARED_ATTACKS]
    images = [images_by_key[attack, index] for attack in SHARED_ATTACKS for index in reference.indices]
    return shared_metadata, summary, images


def merge(root):
    output = root / 'results' / 'wavelet_preprocessing'
    require(not output.exists() and not output.is_symlink(), f'{output}: output already exists')
    metadata, summary, images = collect_shards(root)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix='.wavelet_preprocessing-') as directory:
        stage = Path(directory)
        (stage / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
        write_rows(stage / 'summary.csv', SUMMARY_FIELDS, summary)
        write_rows(stage / 'per_image.csv', IMAGE_FIELDS, images)
        (stage / 'COMPLETE').write_text('All requested attacks finished.\n', encoding='utf-8')
        audit_run(stage, SHARED_ATTACKS)
        require(not output.exists() and not output.is_symlink(), f'{output}: output already exists')
        stage.rename(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='Experiment root with staging/shared shards')
    args = parser.parse_args()
    try:
        output = merge(args.root)
    except (OSError, ValueError, TypeError, KeyError, csv.Error) as error:
        parser.exit(1, f'{error}\n')
    print(f'Published canonical shared result at {output}')


if __name__ == '__main__':
    main()
