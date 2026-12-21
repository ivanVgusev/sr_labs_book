import copy
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from augmentation import add_noise, make_views, reverberate, save_audio
from dataset import EmbeddingPairs, EmbeddingStore
from evaluate import evaluate_experiment
from extract_embeddings import extract_split
from losses import configurations
from make_splits import load_manifest, make_splits, validate_manifest
from model import EnhancementMLP
from project import read_json
from train import train_run


def test_manifest_and_augmentation(prepared_config):
    manifest = make_splits(prepared_config)
    validate_manifest(manifest)
    assert load_manifest(prepared_config) == manifest
    record = manifest['records']['test'][0]
    views = list(make_views(record, manifest['plans']['test'][record['id']], prepared_config))
    repeated = list(make_views(record, manifest['plans']['test'][record['id']], prepared_config))
    for (name, audio, metadata), (_, other, _) in zip(views, repeated):
        assert len(audio) == record['samples']
        assert np.isfinite(audio).all()
        assert np.array_equal(audio, other)
        if name.startswith('noise_'):
            assert abs(metadata['snr_db'] - float(name.split('_')[1])) < 0.01
    path = Path(prepared_config['paths']['results']) / 'example.wav'
    save_audio(path, views[1][1], 16000)
    assert sf.info(path).samplerate == 16000
    with pytest.raises(FileExistsError):
        save_audio(path, views[1][1], 16000)
    with pytest.raises(FileExistsError):
        make_splits(prepared_config)
    broken = copy.deepcopy(manifest)
    broken['records']['validation'].append(broken['records']['train'][0])
    with pytest.raises(ValueError):
        validate_manifest(broken)


@pytest.mark.parametrize('snr', [20, 10, 5, 0])
def test_snr_measurement(snr):
    rng = np.random.default_rng(12)
    signal, noise = rng.normal(0, 1, (2, 16000))
    mixed, metadata = add_noise(signal, noise, snr)
    scaled_signal = signal * metadata['gain']
    measured = 10 * np.log10(np.mean(scaled_signal ** 2) / np.mean((mixed - scaled_signal) ** 2))
    assert measured == pytest.approx(snr, abs=1e-4)
    assert abs(mixed).max() <= 1.
    with pytest.raises(ValueError):
        add_noise(signal * 0, noise, snr)


def test_reverb():
    signal = np.random.default_rng(3).normal(0, .1, 1000)
    response = np.array([0., 1., 0.])
    assert np.allclose(reverberate(signal, response), signal, atol=1e-7)


def test_cache_and_pairs(cached_config):
    store = EmbeddingStore(cached_config, 'train')
    pairs = EmbeddingPairs(store)
    noisy, clean = pairs[0]
    assert noisy.shape == clean.shape == (512,)
    assert np.array_equal(clean.numpy(), store.condition('clean')[0])
    assert np.array_equal(noisy.numpy(), store.condition('noise_20')[0])
    extract_split(cached_config, 'train')
    changed = copy.deepcopy(cached_config)
    changed['augmentation']['seed'] += 1
    with pytest.raises(ValueError):
        EmbeddingStore(changed, 'train')


def test_training_evaluation_and_safe_repeat(cached_config, monkeypatch):
    config = cached_config
    config['training']['epochs'] = 1
    train_store, validation_store = EmbeddingStore(config, 'train'), EmbeddingStore(config, 'validation')
    for loss_name in configurations(config):
        for seed in config['training']['seeds']:
            train_run(config, 'synthetic', loss_name, seed, train_store, validation_store)
    run = Path(config['paths']['checkpoints']) / 'synthetic' / 'mse_seed42'
    checkpoint = torch.load(run / 'best.pt', map_location='cpu', weights_only=True)
    restored = EnhancementMLP(512, **config['model'])
    restored.load_state_dict(checkpoint['model'], strict=True)
    assert read_json(run / 'status.json')['state'] == 'completed'
    checksum = (run / 'best.pt').read_bytes()
    with pytest.raises(FileExistsError):
        train_run(config, 'synthetic', 'mse', 42, train_store, validation_store)
    train_run(config, 'synthetic', 'mse', 42, train_store, validation_store, resume=True)
    assert checksum == (run / 'best.pt').read_bytes()
    with pytest.raises(ValueError, match='provenance'):
        evaluate_experiment(config, 'synthetic')
    config['resnet']['source_training_verified'] = True
    result = evaluate_experiment(config, 'synthetic')
    assert len(result['results']) == 16
    assert evaluate_experiment(config, 'synthetic') == result
    assert (Path(config['paths']['results']) / 'synthetic' / 'summary.csv').is_file()
    for metrics in result['results'].values():
        assert len(metrics['clean']['scores']) == len(train_store.manifest['trials']['test'])
    import json
    import project
    monkeypatch.setenv('MPLCONFIGDIR', str(Path(config['paths']['results']) / 'matplotlib'))
    monkeypatch.setattr(project, 'load_config', lambda path: config)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    monkeypatch.setattr(plt, 'show', lambda: plt.gcf().canvas.draw())
    notebook = json.loads((Path(__file__).resolve().parents[1] / 'results.ipynb').read_text())
    namespace = {'display': lambda value: None}
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            source = ''.join(cell['source']).replace("EXPERIMENT = 'vox1-alpha-v1'", "EXPERIMENT = 'synthetic'")
            exec(compile(source, 'results.ipynb', 'exec'), namespace)
    import matplotlib.pyplot as plt
    plt.close('all')


def test_early_stopping(cached_config, monkeypatch):
    import train
    train_store, validation_store = EmbeddingStore(cached_config, 'train'), EmbeddingStore(cached_config, 'validation')
    metrics = {name: {'eer': 0.5} for name in validation_store.conditions}
    monkeypatch.setattr(train, 'evaluate_model', lambda *args, **kwargs: metrics)
    train_run(cached_config, 'early', 'vmf', 42, train_store, validation_store)
    run = Path(cached_config['paths']['checkpoints']) / 'early' / 'vmf_seed42'
    assert len(read_json(run / 'history.json')) == 2
    assert read_json(run / 'status.json')['best_epoch'] == 0


def test_interruption_and_resume(cached_config, monkeypatch):
    import train
    config = cached_config
    config['training']['epochs'] = 2
    config['training']['patience'] = 5
    train_store, validation_store = EmbeddingStore(config, 'train'), EmbeddingStore(config, 'validation')
    original_evaluate = train.evaluate_model
    calls = 0

    def interrupted_evaluate(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt('Искусственное прерывание для проверки восстановления')
        return original_evaluate(*args, **kwargs)

    monkeypatch.setattr(train, 'evaluate_model', interrupted_evaluate)
    with pytest.raises(KeyboardInterrupt):
        train_run(config, 'resume', 'mse', 42, train_store, validation_store)
    run = Path(config['paths']['checkpoints']) / 'resume' / 'mse_seed42'
    assert read_json(run / 'status.json')['state'] == 'interrupted'
    assert (run / 'best.pt').exists() and (run / 'last.pt').exists()
    monkeypatch.setattr(train, 'evaluate_model', original_evaluate)
    train_run(config, 'resume', 'mse', 42, train_store, validation_store, resume=True)
    train_run(config, 'continuous', 'mse', 42, train_store, validation_store)
    continuous_path = Path(config['paths']['checkpoints']) / 'continuous' / 'mse_seed42' / 'last.pt'
    resumed = torch.load(run / 'last.pt', weights_only=True)
    continuous = torch.load(continuous_path, weights_only=True)
    assert resumed['history'] == continuous['history']
    for key in resumed['model']:
        assert torch.equal(resumed['model'][key], continuous['model'][key])


def test_extraction_resume_and_corruption(prepared_config, monkeypatch):
    import extract_embeddings
    from conftest import FixtureExtractor
    from project import conditions
    make_splits(prepared_config)

    class InterruptedExtractor(FixtureExtractor):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, waveform):
            self.calls += 1
            if self.calls > len(conditions(prepared_config)):
                raise KeyboardInterrupt('Проверка прерывания извлечения')
            return super().forward(waveform)

    monkeypatch.setattr(extract_embeddings, 'load_resnet', lambda config, device: InterruptedExtractor())
    with pytest.raises(KeyboardInterrupt):
        extract_split(prepared_config, 'train')
    directory = Path(prepared_config['paths']['embeddings']) / 'train'
    assert read_json(directory / 'progress.json')['completed'] == 1
    assert not (directory / 'metadata.json').exists()
    prefix = np.load(directory / 'embeddings.npy')[0].copy()
    with pytest.raises(FileExistsError):
        extract_split(prepared_config, 'train')
    monkeypatch.setattr(extract_embeddings, 'load_resnet', lambda config, device: FixtureExtractor())
    extract_split(prepared_config, 'train', resume=True)
    store = EmbeddingStore(prepared_config, 'train')
    assert np.array_equal(store.embeddings[0], prefix)
    with (directory / 'embeddings.npy').open('r+b') as stream:
        stream.seek(-4, 2)
        stream.write(b'bad!')
    with pytest.raises(ValueError, match='Повреждён кеш'):
        EmbeddingStore(prepared_config, 'train')


@pytest.mark.parametrize('changed', ['code', 'data', 'missing_best'])
def test_completed_resume_checks_compatibility(cached_config, monkeypatch, changed):
    import train
    config = cached_config
    config['training']['epochs'] = 1
    train_store = EmbeddingStore(config, 'train')
    validation_store = EmbeddingStore(config, 'validation')
    train_run(config, 'completed', 'mse', 42, train_store, validation_store)
    if changed == 'code':
        monkeypatch.setattr(train, 'code_version', lambda: 'changed-code')
    elif changed == 'data':
        train_store.fingerprint = 'changed-data'
    else:
        (Path(config['paths']['checkpoints']) / 'completed/mse_seed42/best.pt').unlink()
    error = FileNotFoundError if changed == 'missing_best' else ValueError
    with pytest.raises(error):
        train_run(config, 'completed', 'mse', 42, train_store, validation_store, resume=True)
