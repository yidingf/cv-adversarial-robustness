"""Validate SABRE run records and build the two handoff tables."""

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile


SHARED_ATTACKS = (
    'FGSM', 'FFGSM', 'BIM', 'PGD', 'EOTPGD', 'MIFGSM', 'TIFGSM', 'APGD', 'FAB', 'AutoAttack',
)
ABLATION_ATTACKS = {'pgd': 'PGD', 'eot_pgd': 'EOTPGD', 'bpda_eot': 'BPDAEOT'}
VARIANTS = ('full', 'no_randomization', 'no_coefficient_filter', 'no_reconstruction')
FULL_TEST_SIZE = 10000
PERTURBATION_TOLERANCE = 1e-5
ACCURACY_TOLERANCE = 1e-10


@dataclass
class Run:
    folder: Path
    metadata: dict
    labels: dict[int, int]
    clean: dict[int, int]
    robust: dict[str, dict[int, int]]
    full_clean_accuracy: float

    @property
    def indices(self):
        return self.metadata['sample_indices']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def matching_attacks(actual, expected):
    return len(actual) == len(expected) and set(actual) == set(expected)


def audit_run(folder, attacks):
    try:
        return read_run(folder, attacks)
    except (OSError, ValueError, TypeError, KeyError) as error:
        raise ValueError(f'{folder}: {error}') from error


def read_run(folder, attacks):
    for filename in ('metadata.json', 'summary.csv', 'per_image.csv', 'COMPLETE'):
        require((folder / filename).is_file(), f'missing {filename}')

    metadata = json.loads((folder / 'metadata.json').read_text(encoding='utf-8'))
    protocol = metadata['protocol']
    protocol_hash = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    require(metadata['protocol_hash'] == protocol_hash, 'metadata protocol hash mismatch')
    require(metadata['smoke'] is False, 'expected a real-data run')
    require(matching_attacks(metadata['attacks'], attacks), f'expected attacks {", ".join(attacks)}')
    indices = metadata['sample_indices']
    require(isinstance(indices, list) and all(type(index) is int and 0 <= index < FULL_TEST_SIZE
                                             for index in indices), 'invalid sample indices')
    index_set = set(indices)
    require(0 < len(indices) == len(index_set) == protocol['num_samples'],
            'duplicate sample indices or inconsistent sample count')
    epsilon = float(protocol['epsilon'])
    require(0 < epsilon <= 1, 'invalid protocol epsilon')

    labels, clean = {}, {}
    robust = {attack: {} for attack in attacks}
    for row in read_csv(folder / 'per_image.csv'):
        attack, index = row['attack'], int(row['sample_index'])
        location = f'per_image.csv {attack} sample {index}'
        require(attack in robust and index in index_set, f'{location}: unexpected attack or sample')
        require(index not in robust[attack], f'{location}: duplicate record')
        require(row['model'] == metadata['model'], f'{location}: model mismatch')
        label = int(row['label'])
        require(0 <= label < 10 and labels.setdefault(index, label) == label,
                f'{location}: invalid or inconsistent label')
        clean_flag, adv_flag, robust_flag = (int(row[key]) for key in (
            'clean_correct', 'adv_correct', 'robust_correct',
        ))
        require(all(flag in (0, 1) for flag in (clean_flag, adv_flag, robust_flag)),
                f'{location}: correctness flags must be binary')
        require(robust_flag == (clean_flag and adv_flag), f'{location}: inconsistent robust_correct')
        require(clean.setdefault(index, clean_flag) == clean_flag,
                f'{location}: inconsistent clean_correct across attacks')
        distance = float(row['linf'])
        require(0 <= distance <= epsilon + PERTURBATION_TOLERANCE,
                f'{location}: invalid or over-budget Linf distance')
        robust[attack][index] = robust_flag
    for attack, outcomes in robust.items():
        require(len(outcomes) == len(indices), f'per_image.csv: incomplete {attack} sample coverage')

    summary = read_csv(folder / 'summary.csv')
    require(matching_attacks([row['attack'] for row in summary], attacks),
            'summary.csv: missing, duplicate or unexpected attack')
    subset_clean_accuracy = sum(clean.values()) / len(indices)
    full_clean_accuracies = set()
    for row in summary:
        attack = row['attack']
        location = f'summary.csv {attack}'
        require(row['model'] == metadata['model'] and row['smoke'].lower() == 'false',
                f'{location}: model or smoke flag mismatch')
        require(row['protocol_hash'] == protocol_hash and int(row['random_seed']) == protocol['seed'],
                f'{location}: protocol hash or seed mismatch')
        require(int(row['num_samples']) == len(indices) and float(row['epsilon']) == epsilon,
                f'{location}: sample count or epsilon mismatch')
        full_clean_accuracy = float(row['clean_accuracy'])
        require(0 <= full_clean_accuracy <= 1 and math.isclose(
            full_clean_accuracy, round(full_clean_accuracy * FULL_TEST_SIZE) / FULL_TEST_SIZE,
            rel_tol=0, abs_tol=ACCURACY_TOLERANCE,
        ), f'{location}: invalid full clean accuracy for {FULL_TEST_SIZE} images')
        full_clean_accuracies.add(full_clean_accuracy)
        require(math.isclose(float(row['subset_clean_accuracy']), subset_clean_accuracy,
                             rel_tol=0, abs_tol=ACCURACY_TOLERANCE),
                f'{location}: subset clean accuracy disagrees with per-image records')
        robust_accuracy = sum(robust[attack].values()) / len(indices)
        require(math.isclose(float(row['robust_accuracy']), robust_accuracy,
                             rel_tol=0, abs_tol=ACCURACY_TOLERANCE),
                f'{location}: robust accuracy disagrees with per-image records')
        runtime = float(row['runtime'])
        require(math.isfinite(runtime) and runtime >= 0, f'{location}: invalid runtime')
    require(len(full_clean_accuracies) == 1, 'summary.csv: inconsistent full clean accuracy')
    return Run(folder, metadata, labels, clean, robust, full_clean_accuracies.pop())


def build_ablation_table(root, shared, adaptive):
    rows = []
    for variant, run in adaptive.items():
        clean_run = shared if variant == 'full' else run
        attack_count = len(run.indices)
        subset_clean_count = sum(clean_run.clean.values())
        row = dict(
            variant=variant,
            clean_accuracy=clean_run.full_clean_accuracy,
            clean_correct_count=round(clean_run.full_clean_accuracy * FULL_TEST_SIZE),
            clean_num_samples=FULL_TEST_SIZE,
            subset_clean_accuracy=subset_clean_count / attack_count,
            subset_clean_correct_count=subset_clean_count,
            attack_num_samples=attack_count,
            clean_source=clean_run.folder.relative_to(root).as_posix(),
        )
        for metric, attack in ABLATION_ATTACKS.items():
            source = clean_run if attack != 'BPDAEOT' else run
            count = sum(source.robust[attack].values())
            row[f'{metric}_accuracy'] = count / attack_count
            row[f'{metric}_correct_count'] = count
            row[f'{metric}_source'] = source.folder.relative_to(root).as_posix()
        rows.append(row)
    return rows


def build_shared_worst_case_table(shared):
    images = [dict(
        record_type='image', sample_index=index, label=shared.labels[index],
        clean_correct=shared.clean[index],
        worst_case_correct=int(all(shared.robust[attack][index] for attack in SHARED_ATTACKS)),
    ) for index in shared.indices]
    worst_case_count = sum(row['worst_case_correct'] for row in images)
    count = len(images)
    headline = dict(
        record_type='summary', sample_index='', label='', clean_correct='', worst_case_correct='',
        num_samples=count, subset_clean_correct_count=sum(shared.clean.values()),
        worst_case_correct_count=worst_case_count, worst_case_accuracy=worst_case_count / count,
        attacks_evaluated=len(SHARED_ATTACKS),
    )
    return [headline, *images]


def write_csv(path, rows):
    stream = NamedTemporaryFile(dir=path.parent, mode='w', newline='', encoding='utf-8',
                                prefix=f'.{path.stem}-', suffix='.csv', delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        try:
            temporary.replace(path)
        except OSError as error:
            # The Windows AppContainer can allow writes but reject renames.
            if getattr(error, 'winerror', None) != 650:
                raise
            path.write_bytes(temporary.read_bytes())
    finally:
        temporary.unlink(missing_ok=True)


def organize(root):
    shared = audit_run(root / 'results' / 'wavelet_preprocessing', SHARED_ATTACKS)
    adaptive = {}
    for variant in VARIANTS:
        attacks = ('BPDAEOT',) if variant == 'full' else tuple(ABLATION_ATTACKS.values())
        run = audit_run(root / 'results' / 'adaptive' / variant, attacks)
        require(run.indices == shared.indices, f'{run.folder}: ordered sample indices differ from shared run')
        require(run.labels == shared.labels, f'{run.folder}: sample labels differ from shared run')
        require(run.metadata['protocol']['epsilon'] == shared.metadata['protocol']['epsilon'],
                f'{run.folder}: epsilon differs from shared run')
        adaptive[variant] = run

    full = adaptive['full']
    require(full.metadata['protocol']['seed'] == shared.metadata['protocol']['seed']
            and full.metadata['device'] == shared.metadata['device'],
            f'{full.folder}: expected same seed and device as the shared run')
    require(full.clean == shared.clean, f'{full.folder}: full adaptive clean flags differ from shared run')
    require(math.isclose(full.full_clean_accuracy, shared.full_clean_accuracy,
                         rel_tol=0, abs_tol=ACCURACY_TOLERANCE),
            f'{full.folder}: full clean accuracy differs from shared run')

    ablation = build_ablation_table(root, shared, adaptive)
    worst_case = build_shared_worst_case_table(shared)
    write_csv(root / 'ablation_table.csv', ablation)
    write_csv(root / 'shared_worst_case.csv', worst_case)
    return worst_case[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='Experiment root with a results directory')
    arguments = parser.parse_args()
    try:
        headline = organize(arguments.root)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(1, f'{error}\n')
    print(f"Shared worst case: {headline['worst_case_correct_count']}/{headline['num_samples']} "
          f"({headline['worst_case_accuracy']:.2%})")
    print('Wrote ablation_table.csv and shared_worst_case.csv')


if __name__ == '__main__':
    main()
