import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from modernization.common import HERE, Heartbeat, read_json
from fixtures import fixture
from modernization.run import execute, parse_args
from modernization.shrink import blend


class ShrinkTest(unittest.TestCase):
    def test_blend_extremes_and_normalization(self):
        base, enhanced = np.eye(2, dtype=np.float32)
        np.testing.assert_array_equal(blend(base[None], enhanced[None], 0), base[None])
        np.testing.assert_array_equal(blend(base[None], enhanced[None], 1), enhanced[None])
        np.testing.assert_allclose(blend(base[None], enhanced[None], .5), [[2 ** -.5, 2 ** -.5]])

    def test_heartbeat_updates_during_idle_and_marks_interruption(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'heartbeat.json'
            with self.assertRaises(KeyboardInterrupt):
                with Heartbeat(path, .025):
                    first = read_json(path)
                    for _ in range(100):
                        current = read_json(path)
                        if current['updated_at'] > first['updated_at']:
                            break
                        time.sleep(.01)
                    self.assertGreater(current['updated_at'], first['updated_at'])
                    self.assertEqual(current['progress_at'], first['progress_at'])
                    raise KeyboardInterrupt
            self.assertEqual(read_json(path)['state'], 'interrupted')

    def test_cli_reuses_evaluation_and_recovers_missing_summary(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = fixture(root)
            output = root / 'results' / 'modernization-v1' / 'shrink'
            cmd = [str(HERE / 'run.py'), 'shrink', '--config', str(config), '--seeds', '42']
            with patch.object(sys, 'argv', cmd):
                execute(parse_args())
            selection = read_json(output / 'selection.json')
            candidates = selection['value']['validation']
            self.assertEqual(selection['value']['weight'], min(candidates, key=lambda row: row['eer_percent'])['weight'])
            summary = (output / 'summary.csv').read_bytes()
            (output / 'summary.csv').unlink()
            test = output / 'test_vmf_seed42.json'
            before = test.stat().st_mtime_ns
            with patch.object(sys, 'argv', cmd):
                execute(parse_args())
            self.assertEqual(test.stat().st_mtime_ns, before)
            self.assertEqual((output / 'summary.csv').read_bytes(), summary)
            self.assertEqual(read_json(output / 'heartbeat.json')['state'], 'completed')


if __name__ == '__main__':
    unittest.main()
