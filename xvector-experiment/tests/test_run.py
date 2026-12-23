import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch


DIRECTORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DIRECTORY))
spec = importlib.util.spec_from_file_location('xvector_run', DIRECTORY / 'run.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class FakeStore:
    def __init__(self, split):
        self.ids = ['a0', 'a1', 'b0', 'b1']
        self.conditions = ['clean', 'noise_0']
        self.metadata = {'signature': {'fixture': True}}
        self.fingerprint = f'{split}-fixture'
        basis = np.eye(4, runner.DIMENSION, dtype=np.float32)
        self.embeddings = np.stack((basis, basis), axis=1)
        trials = [{'left': 'a0', 'right': 'a1', 'label': 1},
                  {'left': 'b0', 'right': 'b1', 'label': 1},
                  {'left': 'a0', 'right': 'b0', 'label': 0},
                  {'left': 'a1', 'right': 'b1', 'label': 0}]
        self.manifest = {'fingerprint': 'fixture', 'trials': {'validation': trials, 'test': trials}}

    def condition(self, name):
        return self.embeddings[:, self.conditions.index(name), :]


class FullRunTest(unittest.TestCase):
    def test_completed_run_is_idempotent(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = {'paths': {'checkpoints': str(root / 'checkpoints'), 'results': str(root / 'results')},
                      'resnet': {'dimension': runner.DIMENSION},
                      'augmentation': {'snr_db': [0]},
                      'model': {'blocks': 1, 'hidden_multiplier': 1, 'normalization_epsilon': 1e-12},
                      'loss': {'epsilon': 1e-6, 'alphas': [0.25]},
                      'training': {'seeds': [42, 43], 'batch_size': 4, 'learning_rate': 0.001,
                                   'weight_decay': 0.01, 'epochs': 1, 'patience': 1, 'workers': 0,
                                   'validation_batch_size': 8, 'device': 'cpu'}}
            metadata = {'revision': 'fixture'}
            with patch.object(runner, 'extract_split'), \
                 patch.object(runner, 'XVectorStore', side_effect=lambda config, split, meta: FakeStore(split)), \
                 patch.object(runner, 'write_comparison'):
                runner.run_all(config, 'synthetic', root, metadata, torch.device('cpu'))
                destination = root / 'results' / 'synthetic'
                self.assertTrue((destination / 'evaluation.json').is_file())
                self.assertTrue((destination / 'summary.csv').is_file())
                first = (destination / 'evaluation.json').read_bytes()
                runner.run_all(config, 'synthetic', root, metadata, torch.device('cpu'))
                self.assertEqual((destination / 'evaluation.json').read_bytes(), first)


if __name__ == '__main__':
    unittest.main()
