import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from modernization import finetune
from modernization.aam import AngularMargin
from modernization.common import HERE, file_hash, read_json
from dataset import EmbeddingStore
from evaluate import evaluate_model
from fixtures import fixture
from project import load_config
from modernization.run import execute, parse_args


class AAMTest(unittest.TestCase):
    def test_exact_alignment_has_finite_gradients(self):
        head = AngularMargin(2, 2)
        with torch.no_grad():
            head.weight.copy_(torch.eye(2))
        embeddings = torch.eye(2, requires_grad=True)
        loss = head(embeddings, torch.arange(2))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(embeddings.grad).all())
        self.assertTrue(torch.isfinite(head.weight.grad).all())

    def test_all_resumes_aam_and_reuses_all_three_controls(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = fixture(root)
            cmd = [str(HERE / 'run.py'), 'all', '--config', str(config), '--device', 'cpu', '--epochs', '2',
                   '--samples-per-epoch', '8']
            original = finetune.training_epoch
            output = root / 'results' / 'modernization-v1'
            checkpoints = root / 'checkpoints' / 'modernization-v1'

            def interrupt(run, data, model, objective, optimizer, seed, epoch, role, beat):
                value = original(run, data, model, objective, optimizer, seed, epoch, role, beat)
                if seed == 44 and epoch == 2 and role == 'aam':
                    raise KeyboardInterrupt
                return value

            with patch.object(finetune, 'training_epoch', side_effect=interrupt) as epochs:
                with self.assertRaises(KeyboardInterrupt), patch.object(sys, 'argv', cmd):
                    execute(parse_args())
            controls = [call for call in epochs.call_args_list if call.args[7] == 'vmf_control']
            self.assertEqual(len(controls), 6)
            control_path = checkpoints / 'vmf_control' / 'seed44' / 'state.pt'
            control_checksum = file_hash(control_path)
            aam_path = checkpoints / 'aam' / 'seed44' / 'state.pt'
            before = torch.load(aam_path, weights_only=True)
            self.assertEqual(before['epoch'], 1)
            self.assertIn('angular.weight', before['objective'])
            self.assertFalse((output / 'aam' / 'test_baseline.json').exists())

            with patch.object(finetune, 'training_epoch', wraps=original) as epochs, patch.object(sys, 'argv', cmd):
                execute(parse_args())
            self.assertEqual([(call.args[5], call.args[6], call.args[7]) for call in epochs.call_args_list],
                             [(44, 2, 'aam')])
            self.assertEqual(file_hash(control_path), control_checksum)
            resumed = torch.load(aam_path, weights_only=True)
            with (output / 'comparison.csv').open(newline='', encoding='utf-8') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual({row['experiment'] for row in rows}, {'shrink', 'centroid', 'aam'})
            self.assertEqual([row['seeds'] for row in rows if row['method'] == 'aam' and row['condition'] == 'clean'],
                             ['3'])
            legacy_store = EmbeddingStore(load_config(config), 'test')
            legacy = evaluate_model(legacy_store, None, legacy_store.manifest['trials']['test'],
                                    torch.device('cpu'), 16, mixed=True)
            self.assertEqual(read_json(output / 'aam' / 'test_baseline.json')['value'],
                             {condition: 100 * metrics['eer'] for condition, metrics in legacy.items()})

            reference = cmd.copy()
            reference[1] = 'aam'
            with patch.object(sys, 'argv', reference + ['--output-name', 'continuous', '--seeds', '44']):
                execute(parse_args())
            continuous_path = checkpoints.with_name('continuous') / 'aam' / 'seed44' / 'state.pt'
            continuous = torch.load(continuous_path, weights_only=True)
            self.assertEqual(resumed['history'], continuous['history'])
            for key in ('model', 'objective'):
                for name in resumed[key]:
                    self.assertTrue(torch.equal(resumed[key][name], continuous[key][name]))


if __name__ == '__main__':
    unittest.main()
