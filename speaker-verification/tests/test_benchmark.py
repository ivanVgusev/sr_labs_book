from pathlib import Path

import pytest

import benchmark
from conftest import FixtureExtractor
from project import conditions


def test_benchmark_without_manifest_preserves_production_artifacts(prepared_config, monkeypatch):
    monkeypatch.setattr(benchmark, 'load_resnet', lambda config, device: FixtureExtractor().to(device))
    result = benchmark.benchmark(prepared_config, utterances=3, batches=2, budget_seconds=30, device_name='cpu')
    assert result['counts'] == {'all_records': 24, 'train_records': 9}
    assert result['extraction']['measured_records'] == 3
    assert result['extraction']['conditions_per_record'] == len(conditions(prepared_config))
    assert result['estimates']['extraction_all_records_hours'] > 0
    assert set(result['training_batch_seconds']) == {'mse', 'vmf', 'alpha_0.25', 'alpha_0.5', 'alpha_0.75'}
    assert all(value > 0 for value in result['training_batch_seconds'].values())
    assert not Path(prepared_config['paths']['splits']).exists()
    assert not Path(prepared_config['paths']['embeddings']).exists()
    assert not Path(prepared_config['paths']['checkpoints']).exists()
    assert not list(Path(prepared_config['paths']['embeddings']).parent.glob('benchmark-*'))


@pytest.mark.parametrize('utterances,batches,seconds', [(0, 1, 1), (1, 0, 1), (1, 1, 0)])
def test_benchmark_rejects_empty_measurements(prepared_config, utterances, batches, seconds):
    with pytest.raises(ValueError, match='положительными'):
        benchmark.benchmark(prepared_config, utterances, batches, seconds, device_name='cpu')
