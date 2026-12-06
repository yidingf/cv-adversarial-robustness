import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


SCRIPT = Path(__file__).with_name('organize_results.py')
SHARED = ('FGSM', 'FFGSM', 'BIM', 'PGD', 'EOTPGD', 'MIFGSM', 'TIFGSM', 'APGD', 'FAB', 'AutoAttack')
SHARED_PATH = 'results/wavelet_preprocessing'


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def make_run(folder, attacks, clean=(1, 1, 1), failures=None):
    folder.mkdir(parents=True)
    protocol = dict(dataset='CIFAR10', seed=2026, num_samples=3, epsilon=8 / 255,
                    batch_size=32, prediction_draws=1, attacks=dict.fromkeys(attacks, {}))
    protocol_hash = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    metadata = dict(model=folder.name, protocol=protocol, protocol_hash=protocol_hash,
                    sample_indices=[9, 3, 7], attacks=attacks, smoke=False, device='cuda')
    (folder / 'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
    (folder / 'COMPLETE').touch()
    summary, images = [], []
    for attack in attacks:
        flags = [int(sample not in (failures or {}).get(attack, ())) for sample in (9, 3, 7)]
        robust = [c and a for c, a in zip(clean, flags)]
        summary.append(dict(model=folder.name, attack=attack, epsilon=8 / 255, num_samples=3,
                            clean_accuracy=0.8, subset_clean_accuracy=sum(clean) / 3,
                            robust_accuracy=sum(robust) / 3, random_seed=2026, runtime=1,
                            protocol_hash=protocol_hash, smoke=False))
        for index, sample in enumerate((9, 3, 7)):
            images.append(dict(model=folder.name, attack=attack, sample_index=sample, label=index,
                               clean_correct=clean[index], adv_correct=flags[index],
                               robust_correct=robust[index], linf=0.02))
    write_csv(folder / 'summary.csv', summary)
    write_csv(folder / 'per_image.csv', images)


class OrganizeResultsTests(unittest.TestCase):
    def setUp(self):
        fixture = TemporaryDirectory()
        self.addCleanup(fixture.cleanup)
        self.root = Path(fixture.name)
        make_run(self.root / SHARED_PATH, SHARED, failures={'FGSM': (9,), 'PGD': (3,)})
        make_run(self.root / 'results/adaptive/full', ('BPDAEOT',), failures={'BPDAEOT': (9, 7)})
        for variant in ('no_randomization', 'no_coefficient_filter', 'no_reconstruction'):
            make_run(self.root / 'results/adaptive' / variant, ('PGD', 'EOTPGD', 'BPDAEOT'),
                     clean=(1, 1, 0))

    def run_organizer(self):
        return subprocess.run([sys.executable, '-B', str(SCRIPT), '--root', str(self.root)],
                              capture_output=True, text=True, check=False)

    def test_builds_tables_from_cross_attack_intersection_and_canonical_full_rows(self):
        result = self.run_organizer()
        self.assertEqual(result.returncode, 0, result.stderr)
        headline, *images = read_csv(self.root / 'shared_worst_case.csv')
        self.assertEqual((headline['worst_case_correct_count'], headline['num_samples']), ('1', '3'))
        self.assertEqual([(row['sample_index'], row['worst_case_correct']) for row in images],
                         [('9', '0'), ('3', '0'), ('7', '1')])
        full, *variants = read_csv(self.root / 'ablation_table.csv')
        self.assertEqual((full['variant'], full['pgd_correct_count'], full['bpda_eot_correct_count']),
                         ('full', '2', '1'))
        self.assertEqual(full['pgd_source'], SHARED_PATH)
        self.assertEqual([row['subset_clean_correct_count'] for row in variants], ['2', '2', '2'])

    def test_rejects_false_robust_flag_without_writing_tables(self):
        path = self.root / SHARED_PATH / 'per_image.csv'
        images = read_csv(path)
        images[0]['robust_correct'] = 1
        write_csv(path, images)
        result = self.run_organizer()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('robust_correct', result.stderr)
        self.assertFalse((self.root / 'ablation_table.csv').exists())

    def test_rejects_disagreement_in_full_clean_accuracy(self):
        path = self.root / 'results/adaptive/full/summary.csv'
        summary = read_csv(path)
        summary[0]['clean_accuracy'] = 0.81
        write_csv(path, summary)
        result = self.run_organizer()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('full clean accuracy', result.stderr)


if __name__ == '__main__':
    unittest.main()
