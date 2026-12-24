import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from modernization import finetune
from modernization.centroid import SpeakerTargets
from modernization.common import HERE, read_json
from fixtures import fixture
from modernization.run import execute, parse_args


class CentroidTest(unittest.TestCase):
    def test_only_other_recordings_and_singletons(self):
        class Data:
            speakers = ['a', 'b']
            labels = np.array([0, 0, 0, 1])
            clean = np.eye(4, dtype='float32')

        targets = SpeakerTargets(Data())
        np.testing.assert_array_equal(targets.others(np.array([0, 2, 3])),
                                      [[0, .5, .5, 0], [.5, .5, 0, 0], [0, 0, 0, 1]])

    def test_resume_replays_incomplete_epoch_and_matches_continuous_training(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = fixture(root)
            cmd = [str(HERE / 'run.py'), 'centroid', '--config', str(config), '--seeds', '42',
                   '--device', 'cpu', '--epochs', '2', '--samples-per-epoch', '8']
            original = finetune.training_epoch

            def interrupt(run, data, model, objective, optimizer, seed, epoch, role, beat):
                loss = original(run, data, model, objective, optimizer, seed, epoch, role, beat)
                if role == 'centroid' and epoch == 2:
                    raise RuntimeError('сбой до сохранения эпохи')
                return loss

            with patch.object(finetune, 'training_epoch', side_effect=interrupt):
                with self.assertRaisesRegex(RuntimeError, 'сбой'), patch.object(sys, 'argv', cmd):
                    execute(parse_args())
            checkpoint = root / 'checkpoints' / 'modernization-v1' / 'centroid' / 'seed42' / 'state.pt'
            result = root / 'results' / 'modernization-v1' / 'centroid'
            self.assertEqual(torch.load(checkpoint, weights_only=True)['epoch'], 1)
            self.assertEqual(read_json(result / 'heartbeat.json')['state'], 'failed')
            self.assertFalse((result / 'test_baseline.json').exists())

            with patch.object(finetune, 'training_epoch', wraps=original) as epochs, patch.object(sys, 'argv', cmd):
                execute(parse_args())
            self.assertEqual([(call.args[6], call.args[7]) for call in epochs.call_args_list], [(2, 'centroid')])
            completed = torch.load(checkpoint, weights_only=True)
            self.assertTrue((result / 'summary.csv').is_file())

            with patch.object(sys, 'argv', cmd + ['--output-name', 'continuous']):
                execute(parse_args())
            reference = checkpoint.parents[2].with_name('continuous') / 'centroid' / 'seed42' / 'state.pt'
            continuous = torch.load(reference, weights_only=True)
            self.assertEqual(completed['history'], continuous['history'])
            for name in completed['model']:
                self.assertTrue(torch.equal(completed['model'][name], continuous['model'][name]))

            with self.assertRaisesRegex(ValueError, 'Checkpoint несовместим'):
                with patch.object(sys, 'argv', cmd + ['--learning-rate', '0.002']):
                    execute(parse_args())


if __name__ == '__main__':
    unittest.main()
