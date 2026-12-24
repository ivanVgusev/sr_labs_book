import csv
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fixtures import fixture
from modernization import run
from modernization.common import file_hash, locked


class RunnerTest(unittest.TestCase):
    def test_all_holds_training_lock_until_comparison_and_reports_publish_failure(self):
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            root = Path(temporary)
            config = fixture(root)
            output = root / 'results' / 'modernization-v1'
            flags = ['--config', str(config), '--device', 'cpu', '--epochs', '1',
                     '--samples-per-epoch', '4']

            def execute(stage, *args):
                with patch.object(sys, 'argv', ['run.py', stage, *flags, *args]):
                    run.execute(run.parse_args())

            original = run.run_stage

            def compete(context, name, action):
                original(context, name, action)
                if name == 'centroid':
                    with self.assertRaisesRegex(RuntimeError, 'modernization-v1/training'):
                        execute('centroid', '--seeds', '43', '44')

            with patch.object(run, 'run_stage', side_effect=compete), locked(output, 'comparison'):
                with self.assertRaisesRegex(RuntimeError, 'modernization-v1/comparison'):
                    execute('all', '--seeds', '42')
            self.assertFalse((output / 'comparison.csv').exists())
            with redirect_stdout(io.StringIO()) as status:
                execute('status')
            self.assertIn('comparison: failed', status.getvalue())

            checkpoint = root / 'checkpoints' / 'modernization-v1' / 'vmf_control' / 'seed42' / 'state.pt'
            saved = (checkpoint.stat().st_mtime_ns, file_hash(checkpoint))
            execute('all', '--seeds', '42')
            self.assertEqual((checkpoint.stat().st_mtime_ns, file_hash(checkpoint)), saved)
            for name in ('shrink', 'centroid', 'aam'):
                with (output / name / 'individual.csv').open(encoding='utf-8', newline='') as stream:
                    self.assertEqual({row['seed'] for row in csv.DictReader(stream)} - {''}, {'42'})
            with (output / 'comparison.csv').open(encoding='utf-8', newline='') as stream:
                self.assertEqual({row['seeds'] for row in csv.DictReader(stream)}, {'1'})
            with redirect_stdout(io.StringIO()) as status:
                execute('status')
            self.assertIn('comparison: completed', status.getvalue())
