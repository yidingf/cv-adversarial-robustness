import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from test_organize_results import make_run, read_csv, SHARED, write_csv


class SharedShardsTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        attacks_by_shard = {
            'light': ('TIFGSM', 'APGD', 'FGSM', 'FFGSM', 'BIM', 'PGD', 'MIFGSM'),
            'eotpgd': ('EOTPGD',), 'fab': ('FAB',), 'autoattack': ('AutoAttack',),
        }
        all_options = dict.fromkeys(SHARED, {})
        for shard, attacks in attacks_by_shard.items():
            folder = self.root / 'staging' / 'shared' / shard
            make_run(folder, attacks)
            path = folder / 'metadata.json'
            metadata = json.loads(path.read_text(encoding='utf-8'))
            metadata.update(model='wavelet_preprocessing', factory='adversarial_models:make_sabre',
                            checkpoint_info='checkpoint A', sabre_variant='full', gpu='Example GPU')
            metadata['protocol']['attacks'] = all_options
            self.write_metadata(path, metadata)
            for name in ('summary.csv', 'per_image.csv'):
                rows = read_csv(folder / name)
                for row in rows:
                    row['model'] = metadata['model']
                    if name == 'summary.csv':
                        row['protocol_hash'] = metadata['protocol_hash']
                write_csv(folder / name, rows[::-1])

    def write_metadata(self, path, metadata):
        import hashlib
        metadata['protocol_hash'] = hashlib.sha256(
            json.dumps(metadata['protocol'], sort_keys=True).encode(),
        ).hexdigest()
        path.write_text(json.dumps(metadata), encoding='utf-8')

    def test_orders_attacks_and_images_and_attributes_each_shard(self):
        from merge_shared_shards import collect_shards

        metadata, summary, images = collect_shards(self.root)
        self.assertEqual(metadata['attacks'], list(SHARED))
        self.assertEqual([row['attack'] for row in summary], list(SHARED))
        self.assertEqual([(row['attack'], row['sample_index']) for row in images],
                         [(attack, index) for attack in SHARED for index in ('9', '3', '7')])
        self.assertEqual(metadata['shards'][1]['path'], 'staging/shared/eotpgd')

    def test_rejects_a_different_gpu(self):
        from merge_shared_shards import collect_shards

        path = self.root / 'staging/shared/fab/metadata.json'
        metadata = json.loads(path.read_text(encoding='utf-8'))
        metadata['gpu'] = 'Other GPU'
        self.write_metadata(path, metadata)
        with self.assertRaisesRegex(ValueError, 'gpu'):
            collect_shards(self.root)

    def test_keeps_an_existing_output(self):
        from merge_shared_shards import merge

        folder = self.root / 'results/wavelet_preprocessing'
        folder.mkdir(parents=True)
        path = folder / 'original'
        path.touch()
        with self.assertRaisesRegex(ValueError, 'already exists'):
            merge(self.root)
        self.assertTrue(path.exists())


if __name__ == '__main__':
    unittest.main()
