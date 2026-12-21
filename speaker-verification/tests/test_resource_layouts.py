import copy
from pathlib import Path

import pytest
import soundfile as sf

from augmentation import make_views
from make_splits import load_manifest, make_splits, resource_pools, validate_manifest


def split_noise(config):
    root = Path(config['paths']['musan'])
    destination = root.with_name('musan_split')
    for index, path in enumerate(sorted(root.glob('*/*/*.wav'))):
        audio, rate = sf.read(path)
        directory = destination / path.relative_to(root).with_suffix('')
        directory.mkdir(parents=True)
        for chunk in range(2 + index % 3):
            sf.write(directory / f'{chunk * 3:05d}.wav', audio[chunk:chunk + 1000], rate, subtype='FLOAT')
    config['paths']['musan'] = str(destination)


@pytest.mark.parametrize('chunked', [False, True])
def test_resource_layouts(prepared_config, chunked):
    config = prepared_config
    if chunked:
        split_noise(config)
    root = Path(config['paths']['rir'])
    for index, path in enumerate(sorted(root.glob('*.wav'))):
        destination = root / ('smallroom' if index % 2 else 'mediumroom') / f'Room{index}' / path.name
        destination.parent.mkdir(parents=True)
        path.rename(destination)

    pools = resource_pools(config)
    assert resource_pools(config) == pools
    for kind in ['noise', 'rir']:
        source_sets = [{resource['source_id'] for resource in pools[kind][split]}
                       for split in ['train', 'validation', 'test']]
        assert [len(sources) for sources in source_sets] == [16, 2, 2]
        assert len(set.union(*source_sets)) == 20
    assert sum(map(len, pools['rir'].values())) == 20
    expected_noise_count = 59 if chunked else 20
    assert sum(map(len, pools['noise'].values())) == expected_noise_count

    manifest = make_splits(config)
    assert load_manifest(config) == manifest
    for split in ['train', 'validation', 'test']:
        record = manifest['records'][split][0]
        views = list(make_views(record, manifest['plans'][split][record['id']], config))
        assert [name for name, _, _ in views] == manifest['conditions']
        assert all(len(audio) == record['samples'] for _, audio, _ in views)


def test_manifest_rejects_chunks_of_same_source_in_different_splits(prepared_config):
    split_noise(prepared_config)
    manifest = copy.deepcopy(make_splits(prepared_config))
    manifest.pop('plans')
    train = manifest['resources']['noise']['train']
    moved = train.pop(0)
    assert any(resource['source_id'] == moved['source_id'] for resource in train)
    manifest['resources']['noise']['validation'].append(moved)
    with pytest.raises(ValueError, match='Пересечение исходных записей'):
        validate_manifest(manifest)


def test_chunk_count_does_not_replace_source_count(prepared_config):
    split_noise(prepared_config)
    root = Path(prepared_config['paths']['musan'])
    prepared_config['paths']['musan'] = str(root / 'too_few')
    for path in sorted(root.glob('*/*/*/*.wav')):
        if path.parent.name in {'0', '1'}:
            destination = root / 'too_few' / path.relative_to(root)
            destination.parent.mkdir(parents=True, exist_ok=True)
            path.rename(destination)
    with pytest.raises(ValueError, match='Недостаточно файлов'):
        resource_pools(prepared_config)
