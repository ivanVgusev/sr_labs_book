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
