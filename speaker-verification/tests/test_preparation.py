from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import make_splits as preparation
from evaluate import trial_scores
from project import read_json


def test_official_trials_keep_rows_direction_and_multiplicity(prepared_config):
    path = Path(prepared_config['paths']['trials'])
    rows = [line.split() for line in path.read_text().splitlines()]
    label, left, right = rows[0]
    negative_label, negative_left, negative_right = rows[2]
    rows.extend([[label, right, left], [negative_label, negative_right, negative_left],
                 [label, left, right], [label, left, left]])
    path.write_text(''.join(' '.join(row) + '\n' for row in rows))
    expected = [{'label': int(label), 'left': left, 'right': right} for label, left, right in rows]

    manifest = preparation.make_splits(prepared_config)
    assert manifest['trials']['test'] == expected
    assert preparation.load_manifest(prepared_config)['trials']['test'] == expected
    report = read_json(Path(prepared_config['paths']['splits']) / 'quality_report.json')
    assert report['official_trial_summary'] == {
        'rows': 8, 'exact_duplicates': 1, 'reversed_pairs': 2, 'self_pairs': 1}

    ids = [record['id'] for record in manifest['records']['test']]
    angles = np.arange(len(ids)) * .2
    clean = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    degraded = np.stack([np.cos(angles + .3), np.sin(angles + .3)], axis=-1)
    labels, scores = trial_scores(ids, clean, degraded, manifest['trials']['test'])
    by_id = {identifier: index for index, identifier in enumerate(ids)}
    assert labels.tolist() == [int(row[0]) for row in rows]
    assert np.allclose(scores, [np.sum(clean[by_id[left]] * degraded[by_id[right]])
                                for _, left, right in rows])
    assert scores[0] == scores[6]
    assert scores[0] != pytest.approx(scores[4])


def forbid_audio_inspection(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail('Дорогая проверка аудио началась до завершения предварительных проверок')
    monkeypatch.setattr(preparation, 'inspect_audio', unexpected)


@pytest.mark.parametrize('bad_trial, message', [
    ('2 id00007/video/00000.wav id00007/video/00001.wav\n', 'Некорректный trial'),
    ('1 id00007/video/missing.wav id00007/video/00001.wav\n', 'неизвестной записью'),
    ('0 id00007/video/00000.wav id00007/video/00001.wav\n', 'не соответствует дикторам'),
    ('0 id00007/video/00000.wav id00007/video/00000.wav\n', 'не соответствует дикторам'),
    ('1 id00007/video/00000.wav id00007/video/00001.wav\n', 'оба класса'),
])
def test_invalid_trials_fail_before_audio(prepared_config, monkeypatch, bad_trial, message):
    Path(prepared_config['paths']['trials']).write_text(bad_trial)
    forbid_audio_inspection(monkeypatch)
    with pytest.raises(ValueError, match=message):
        preparation.make_splits(prepared_config)
    assert not Path(prepared_config['paths']['splits']).exists()


@pytest.mark.parametrize('kind', ['musan', 'rir'])
def test_missing_resources_fail_before_audio(prepared_config, monkeypatch, kind):
    prepared_config['paths'][kind] += '-missing'
    forbid_audio_inspection(monkeypatch)
    with pytest.raises(FileNotFoundError, match='Нет аудиоресурсов'):
        preparation.make_splits(prepared_config)


def test_impossible_validation_count_fails_before_audio(prepared_config, monkeypatch):
    prepared_config['protocol']['validation_pairs_per_class'] = 1000
    forbid_audio_inspection(monkeypatch)
    with pytest.raises(ValueError, match='Недостаточно уникальных validation pairs'):
        preparation.make_splits(prepared_config)


def test_audio_energy_and_progress_without_blas(prepared_config, monkeypatch, capsys):
    path = Path(prepared_config['paths']['dev']) / 'id00001/video/00000.wav'
    audio = np.random.default_rng(7).normal(0, .1, 150000).astype(np.float32)
    sf.write(path, audio, 16000, subtype='FLOAT')

    def no_blas(*args, **kwargs):
        pytest.fail('Проверка энергии использует многопоточный np.dot')
    monkeypatch.setattr(np, 'dot', no_blas)
    records = preparation.scan_corpus(prepared_config['paths']['dev'], prepared_config)
    record = next(record for record in records if record['path'] == str(path))
    assert record['rms'] == pytest.approx(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    assert record['samples'] == len(audio)
    output = capsys.readouterr().out
    assert '0/18' in output
    assert '18/18' in output


@pytest.mark.parametrize('section, key, value, message', [
    ('training', 'seeds', [42, 43, 44, 42], 'seeds не должны повторяться'),
    ('loss', 'alphas', [.25, .25, .75], 'одинаковые имена запусков'),
    ('loss', 'alphas', [.25000001, .25000002], 'одинаковые имена запусков'),
    ('augmentation', 'snr_db', [20., 20.000001], 'одинаковые имена условий'),
])
def test_configuration_rejects_repeated_run_or_condition_names(tmp_path, section, key, value, message):
    import yaml
    from project import ROOT, load_config
    config = yaml.safe_load((ROOT / 'config.yaml').read_text())
    config[section][key] = value
    path = tmp_path / 'config.yaml'
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match=message):
        load_config(path)


@pytest.mark.parametrize('command', ['train', 'evaluate'])
def test_parent_directory_is_not_an_experiment(prepared_config, command):
    from evaluate import evaluate_experiment
    from train import train_run
    with pytest.raises(ValueError, match='experiment должен быть именем каталога'):
        if command == 'train':
            train_run(prepared_config, '..', 'mse', 42, None, None)
        else:
            evaluate_experiment(prepared_config, '..')


def training_records(config):
    import math
    import random
    records = preparation.index_corpus(config['paths']['dev'])
    speakers = sorted({record['speaker'] for record in records})
    random.Random(config['protocol']['split_seed']).shuffle(speakers)
    count = math.ceil(len(speakers) * config['protocol']['validation_fraction'])
    return [record for record in records if record['speaker'] not in speakers[:count]]


@pytest.mark.parametrize('different_speakers', [False, True])
def test_duplicate_wavs_within_train_are_reported_not_rejected(prepared_config, different_speakers):
    records = training_records(prepared_config)
    source = records[0]
    target = next(record for record in records[1:]
                  if (record['speaker'] != source['speaker']) == different_speakers)
    Path(target['path']).write_bytes(Path(source['path']).read_bytes())
    manifest = preparation.make_splits(prepared_config)
    preparation.load_manifest(prepared_config)
    assert len(manifest['records']['train']) == len(records)
    report = read_json(Path(prepared_config['paths']['splits']) / 'quality_report.json')
    duplicates = report['duplicate_audio']['train']
    assert duplicates['groups'] == 1
    assert duplicates['extra_files'] == 1
    assert duplicates['speaker_conflicts'] == int(different_speakers)
    assert set(duplicates['examples'][0]) == {source['path'], target['path']}


def test_failed_inspection_resumes_from_last_successful_file(prepared_config, monkeypatch, capsys):
    original = preparation.inspect_audio
    calls = []

    def interrupted(path, *args):
        calls.append(str(path))
        if len(calls) == 4:
            raise KeyboardInterrupt('test interruption')
        return original(path, *args)

    monkeypatch.setattr(preparation, 'inspect_audio', interrupted)
    with pytest.raises(KeyboardInterrupt):
        preparation.scan_corpus(prepared_config['paths']['dev'], prepared_config)
    assert len(calls) == 4
    calls.clear()

    def counted(path, *args):
        calls.append(str(path))
        return original(path, *args)

    monkeypatch.setattr(preparation, 'inspect_audio', counted)
    records = preparation.scan_corpus(prepared_config['paths']['dev'], prepared_config)
    assert len(records) == 18
    assert len(calls) == 15
    assert 'из кеша 3' in capsys.readouterr().out
    calls.clear()
    assert preparation.scan_corpus(prepared_config['paths']['dev'], prepared_config) == records
    assert not calls


def test_inspection_cache_refreshes_only_changed_file(prepared_config, monkeypatch):
    records = preparation.scan_corpus(prepared_config['paths']['dev'], prepared_config)
    changed = records[0]['path']
    sf.write(changed, np.ones(3210) * .2, 16000, subtype='FLOAT')
    original = preparation.inspect_audio
    calls = []

    def counted(path, *args):
        calls.append(str(path))
        return original(path, *args)

    monkeypatch.setattr(preparation, 'inspect_audio', counted)
    updated = preparation.scan_corpus(prepared_config['paths']['dev'], prepared_config)
    assert calls == [changed]
    assert updated[0]['samples'] == 3210
    assert updated[0]['sha256'] != records[0]['sha256']
    assert updated[1:] == records[1:]


def test_inspection_cache_respects_validation_parameters(prepared_config, monkeypatch):
    preparation.scan_corpus(prepared_config['paths']['dev'], prepared_config)
    prepared_config['augmentation']['minimum_rms'] = 1.
    with pytest.raises(ValueError, match='Слишком тихая запись'):
        preparation.scan_corpus(prepared_config['paths']['dev'], prepared_config)


def test_late_validation_error_keeps_audio_cache(prepared_config, monkeypatch):
    source = training_records(prepared_config)[0]['path']
    target = sorted(Path(prepared_config['paths']['test']).glob('*/*/*.wav'))[0]
    target.write_bytes(Path(source).read_bytes())
    with pytest.raises(ValueError, match='Одинаковое аудио между выборками'):
        preparation.make_splits(prepared_config)
    assert not Path(prepared_config['paths']['splits']).exists()
    forbid_audio_inspection(monkeypatch)
    # Both corpora were saved before the late manifest check; no WAV needs rereading.
    with pytest.raises(ValueError, match='Одинаковое аудио между выборками'):
        preparation.make_splits(prepared_config)


def test_copied_augmentation_sources_share_one_pool(prepared_config):
    from make_splits import resource_pools
    for kind in ['musan', 'rir']:
        files = sorted(Path(prepared_config['paths'][kind]).rglob('*.wav'))
        files[1].write_bytes(files[0].read_bytes())
    manifest = preparation.make_splits(prepared_config)
    for kind, pools in manifest['resources'].items():
        owners = {}
        for split, resources in pools.items():
            for resource in resources:
                assert owners.setdefault(resource['sha256'], split) == split
    report = read_json(Path(prepared_config['paths']['splits']) / 'quality_report.json')
    assert report['duplicate_resources']['noise']['extra_files'] == 1
    assert report['duplicate_resources']['rir']['extra_files'] == 1
    assert resource_pools(prepared_config) == manifest['resources']
