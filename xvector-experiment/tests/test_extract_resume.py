import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


MODULE_PATH = Path(__file__).resolve().parents[1] / 'extract.py'
spec = importlib.util.spec_from_file_location('xvector_extract', MODULE_PATH)
extract = importlib.util.module_from_spec(spec)
spec.loader.exec_module(extract)


class ExtractionResumeTest(unittest.TestCase):
    def test_manifest_uses_original_paths(self):
        config = {'paths': {'splits': '/original/splits', 'embeddings': '/separate/cache'},
                  'xvector': {'preparation_paths': {'splits': '/original/splits',
                                                    'embeddings': '/original/cache'}}}
        with patch.object(extract, 'load_manifest', side_effect=lambda value: value['paths']) as loader:
            paths = extract.load_experiment_manifest(config)
        self.assertEqual(paths['embeddings'], '/original/cache')
        self.assertEqual(config['paths']['embeddings'], '/separate/cache')
        loader.assert_called_once()

    def test_repeats_only_unconfirmed_record(self):
        records = [{'id': 'first'}, {'id': 'second'}]
        manifest = {'fingerprint': 'fixture', 'records': {'train': records},
                    'plans': {'train': {'first': {}, 'second': {}}}}
        calls = []
        fail = {'second': True}

        def views(record, plan, config):
            value = 1 if record['id'] == 'first' else 2
            yield 'clean', np.array([value], dtype=np.float32), {}
            yield 'noise_0', np.array([value + 10], dtype=np.float32), {}

        def embedding(encoder, audio, device):
            value = int(audio[0])
            calls.append(value)
            if value == 2 and fail['second']:
                raise RuntimeError('сбой после первой записи')
            result = np.zeros(extract.DIMENSION, dtype=np.float32)
            result[value] = 1
            return result

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = {'paths': {'embeddings': str(root / 'cache')},
                      'protocol': {'split_seed': 42},
                      'augmentation': {'snr_db': [0], 'reverb': False}}
            metadata = {'revision': 'fixture'}
            with patch.object(extract, 'load_manifest', return_value=manifest), \
                 patch.object(extract, 'extraction_signature', return_value={'fixture': True}), \
                 patch.object(extract, 'load_encoder', return_value=object()), \
                 patch.object(extract, 'make_views', side_effect=views), \
                 patch.object(extract, 'embedding', side_effect=embedding):
                with self.assertRaisesRegex(RuntimeError, 'сбой'):
                    extract.extract_split(config, 'train', root, metadata, 'cpu')
                progress = extract.read_json(root / 'cache' / 'train' / 'progress.json')
                self.assertEqual(progress['completed'], 1)
                fail['second'] = False
                extract.extract_split(config, 'train', root, metadata, 'cpu')
                self.assertEqual(calls, [1, 11, 2, 2, 12])
                store = extract.XVectorStore(config, 'train', metadata)
                self.assertEqual(store.embeddings.shape, (2, 2, extract.DIMENSION))


if __name__ == '__main__':
    unittest.main()
