"""Regression checks for incoming result validation; synthetic records only."""
import copy
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import shutil
import subprocess
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('finalize_results', ROOT/'scripts/finalize_results.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class IntakeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.folder = Path(self.temporary.name)
        self.protocol = dict(seed=2026, num_samples=2, epsilon=8/255, attacks={'FGSM': {}, 'PGD': {'steps': 40}})
        self.indices = torch.randperm(10000, generator=torch.Generator().manual_seed(2026))[:2].tolist()
        self.digest = hashlib.sha256(json.dumps(self.protocol, sort_keys=True).encode()).hexdigest()
        self.metadata = dict(model='synthetic_fixture', smoke=False, protocol=self.protocol, protocol_hash=self.digest, sample_indices=self.indices, attacks=['PGD','FGSM'])
        self.records = [dict(model='synthetic_fixture', attack=attack, sample_index=index, label=0, clean_correct=1, adv_correct=int((attack=='FGSM') == (position==0)), robust_correct=int((attack=='FGSM') == (position==0)), linf=8/255) for attack in ['PGD','FGSM'] for position,index in enumerate(self.indices)]
        self.summary = [dict(model='synthetic_fixture', attack=attack, smoke='False', protocol_hash=self.digest, num_samples=2, random_seed=2026, epsilon=8/255, subset_clean_accuracy=1, robust_accuracy=.5, clean_accuracy=.8, runtime=.1) for attack in ['FGSM','PGD']]
        self.save()

    def tearDown(self):
        self.temporary.cleanup()

    def save(self):
        (self.folder/'COMPLETE').touch()
        (self.folder/'metadata.json').write_text(json.dumps(self.metadata))
        for name, rows in [('per_image.csv',self.records),('summary.csv',self.summary)]:
            with (self.folder/name).open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

    def test_attack_order_is_irrelevant(self):
        metadata, labels = module.audit_run(self.folder,self.protocol)
        self.assertEqual(set(labels),set(self.indices))

    def test_original_aggregation_accepts_different_attack_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = root/'first', root/'second'
            shutil.copytree(self.folder, first)
            shutil.copytree(self.folder, second)
            metadata = json.loads((second/'metadata.json').read_text())
            metadata['model'] = 'second_synthetic_fixture'
            metadata['attacks'] = list(reversed(metadata['attacks']))
            (second/'metadata.json').write_text(json.dumps(metadata))
            for filename in ['summary.csv', 'per_image.csv']:
                with (second/filename).open(newline='') as stream:
                    rows = list(csv.DictReader(stream))
                for row in rows:
                    row['model'] = metadata['model']
                with (second/filename).open('w', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
            result = subprocess.run([sys.executable, str(ROOT/'summarize.py'), str(first), str(second), '--out', str(root/'combined')], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            with (root/'combined/main_table.csv').open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 2)

    def test_inconsistent_robust_flag_is_rejected(self):
        self.records[0]['robust_correct'] = 1-self.records[0]['robust_correct']
        self.save()
        with self.assertRaisesRegex(ValueError,'robust_correct'):
            module.audit_run(self.folder,self.protocol)

    def test_wrong_protocol_is_rejected(self):
        expected=copy.deepcopy(self.protocol)
        expected['attacks']['PGD']['steps']=100
        with self.assertRaisesRegex(ValueError,'protocol differs'):
            module.audit_run(self.folder,expected)

    def test_duplicate_image_is_rejected(self):
        self.records[-1]=dict(self.records[0])
        self.save()
        with self.assertRaisesRegex(ValueError,'missing or duplicate'):
            module.audit_run(self.folder,self.protocol)

    def test_excessive_perturbation_is_rejected(self):
        self.records[0]['linf']=.5
        self.save()
        with self.assertRaisesRegex(ValueError,'perturbation exceeds'):
            module.audit_run(self.folder,self.protocol)

    def test_bad_metadata_hash_is_rejected(self):
        self.metadata['protocol_hash']='invalid'
        self.save()
        with self.assertRaisesRegex(ValueError,'hash does not match'):
            module.audit_run(self.folder,self.protocol)


if __name__=='__main__':
    unittest.main()
