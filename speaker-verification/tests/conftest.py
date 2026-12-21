import copy
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from project import load_config


@pytest.fixture
def prepared_config(tmp_path):
    config = copy.deepcopy(load_config())
    for key in ['dev', 'test', 'musan', 'rir', 'splits', 'embeddings', 'checkpoints', 'results']:
        config['paths'][key] = str(tmp_path / key)
    config['paths']['weights'] = str(tmp_path / 'fixture.weights')
    Path(config['paths']['weights']).write_bytes(b'synthetic test fixture, not ResNet weights')
    config['paths']['trials'] = str(tmp_path / 'trials.txt')
    config['protocol'].update(validation_fraction=0.34, validation_pairs_per_class=2, official_test_speakers=2)
    config['training'].update(epochs=3, patience=1, batch_size=8, device='cpu')
    rng = np.random.default_rng(42)
    for split, speaker_numbers in [('dev', range(1, 7)), ('test', range(7, 9))]:
        for speaker in speaker_numbers:
            for record in range(3):
                path = Path(config['paths'][split]) / f'id{speaker:05}' / 'video' / f'{record:05}.wav'
                path.parent.mkdir(parents=True, exist_ok=True)
                sf.write(path, rng.normal(0, 0.1, 1600), 16000, subtype='FLOAT')
    for index in range(20):
        noise_path = Path(config['paths']['musan']) / 'noise' / 'source' / f'{index}.wav'
        noise_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(noise_path, rng.normal(0, 0.1, 2000), 16000, subtype='FLOAT')
        rir_path = Path(config['paths']['rir']) / f'{index}.wav'
        rir_path.parent.mkdir(parents=True, exist_ok=True)
        response = rng.normal(0, 0.01, 128)
        response[0] = 1.
        sf.write(rir_path, response, 16000, subtype='FLOAT')
    Path(config['paths']['trials']).write_text('1 id00007/video/00000.wav id00007/video/00001.wav\n1 id00008/video/00000.wav id00008/video/00001.wav\n0 id00007/video/00000.wav id00008/video/00000.wav\n0 id00007/video/00001.wav id00008/video/00001.wav\n')
    return config


class FixtureExtractor(torch.nn.Module):
    def forward(self, waveform):
        return torch.fft.rfft(waveform[:, :1022]).real.float()


@pytest.fixture
def cached_config(prepared_config, monkeypatch):
    import extract_embeddings
    from make_splits import make_splits
    make_splits(prepared_config)
    monkeypatch.setattr(extract_embeddings, 'load_resnet', lambda config, device: FixtureExtractor().to(device))
    for split in ['train', 'validation', 'test']:
        extract_embeddings.extract_split(prepared_config, split)
    return prepared_config
