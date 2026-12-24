import copy
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from test_run import FakeStore


DIRECTORY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DIRECTORY))
spec = importlib.util.spec_from_file_location('xvector_full', DIRECTORY / 'run_full.py')
full = importlib.util.module_from_spec(spec)
spec.loader.exec_module(full)


class FullAlphaGridTest(unittest.TestCase):
    def test_reuses_old_runs_and_adds_missing_alphas(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = {'paths': {'checkpoints': str(root / 'checkpoints'), 'results': str(root / 'results')},
                      'resnet': {'dimension': full.DIMENSION},
                      'augmentation': {'snr_db': [0]},
                      'model': {'blocks': 1, 'hidden_multiplier': 1, 'normalization_epsilon': 1e-12},
                      'loss': {'epsilon': 1e-6, 'alphas': [0.25]},
                      'training': {'seeds': [42, 43], 'batch_size': 4, 'learning_rate': 0.001,
                                   'weight_decay': 0.01, 'epochs': 1, 'patience': 1, 'workers': 0,
                                   'validation_batch_size': 8, 'device': 'cpu'}}
            train_store, validation_store = FakeStore('train'), FakeStore('validation')
            for name in ('mse', 'vmf', 'alpha_0.25'):
                for seed in config['training']['seeds']:
                    full.train_run(config, full.CHECKPOINT_EXPERIMENT, name, seed,
                                   train_store, validation_store, resume=True)
            old_path = root / 'checkpoints' / full.CHECKPOINT_EXPERIMENT / 'alpha_0.25_seed42' / 'best.pt'
            old_hash = full.file_hash(old_path)
            metadata = {'revision': 'fixture'}
            with patch.object(full, 'cached_model', return_value=(root, metadata)), \
                 patch.object(full, 'experiment_config', return_value=copy.deepcopy(config)), \
                 patch.object(full, 'XVectorStore', side_effect=lambda cfg, split, meta: FakeStore(split)), \
                 patch.object(full, 'write_comparison'):
                full.run_full('fixture', torch.device('cpu'))
                result = root / 'results' / full.RESULT_EXPERIMENT
                self.assertTrue((result / 'evaluation.json').is_file())
                self.assertEqual(full.file_hash(old_path), old_hash)
                self.assertTrue((root / 'checkpoints' / full.CHECKPOINT_EXPERIMENT /
                                 'alpha_0.75_seed43' / 'best.pt').is_file())
                first = (result / 'evaluation.json').read_bytes()
                full.run_full('fixture', torch.device('cpu'))
                self.assertEqual((result / 'evaluation.json').read_bytes(), first)


if __name__ == '__main__':
    unittest.main()
