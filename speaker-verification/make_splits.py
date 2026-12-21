"""Этап 1: проверить реальное аудио и зафиксировать воспроизводимый протокол.

Manifest связывает записи, trials и планы искажений; последующие этапы читают
его вместо повторного случайного выбора данных. Исходные WAV не изменяются.
"""

import argparse
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from project import conditions, digest, file_hash, load_config, read_json, write_json


def inspect_audio(path, sample_rate, minimum_rms):
    """Проверить mono/sample rate/энергию и вернуть характеристики с SHA256."""
    info = sf.info(str(path))
    if info.samplerate != sample_rate or info.channels != 1 or info.frames < 2:
        raise ValueError(f'Требуются непустое mono и {sample_rate} Hz: {path}')
    energy = 0.0
    for block in sf.blocks(str(path), blocksize=65536, dtype='float64'):
        if not np.isfinite(block).all():
            raise ValueError(f'NaN/Inf в аудио: {path}')
        energy += float(np.dot(block, block))
    rms = math.sqrt(energy / info.frames)
    if rms < minimum_rms:
        raise ValueError(f'Слишком тихая запись, RMS={rms:g}: {path}')
    return {'samples': info.frames, 'sample_rate': info.samplerate,
            'sha256': file_hash(path), 'rms': rms}


def scan_corpus(root, config):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f'Корпус не найден: {root}')
    records = []
    for path in sorted(root.glob('*/*/*.wav')):
        identifier = path.relative_to(root).as_posix()
        speaker, video, filename = Path(identifier).parts
        if not speaker.startswith('id') or not speaker[2:].isdigit() or not video or not filename:
            raise ValueError(f'Некорректный идентификатор: {identifier}')
        records.append({'id': identifier, 'speaker': speaker, 'path': str(path.resolve()),
                        **inspect_audio(path, config['protocol']['sample_rate'],
                                        config['augmentation']['minimum_rms'])})
    if not records:
        raise ValueError(f'Не найдены WAV по шаблону id/video/record.wav: {root}')
    return records


def read_trials(path, records):
    """Проверить официальные пары: известные ID, верные метки, отсутствие дублей."""
    by_id = {record['id']: record for record in records}
    trials, seen = [], set()
    with Path(path).open(encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            parts = line.split()
            if len(parts) != 3 or parts[0] not in {'0', '1'}:
                raise ValueError(f'Некорректный trial, строка {number}: {path}')
            label, left, right = int(parts[0]), parts[1], parts[2]
            if left not in by_id or right not in by_id or left == right:
                raise ValueError(f'Trial с неизвестной записью или самопарой: строка {number}')
            if label != int(by_id[left]['speaker'] == by_id[right]['speaker']):
                raise ValueError(f'Метка trial не соответствует дикторам: строка {number}')
            key = tuple(sorted((left, right)))
            if key in seen:
                raise ValueError(f'Повторяющийся trial: строка {number}')
            seen.add(key)
            trials.append({'label': label, 'left': left, 'right': right})
    if {trial['label'] for trial in trials} != {0, 1}:
        raise ValueError('Trial-протокол должен содержать оба класса')
    return trials


def validation_trials(records, pairs_per_class, seed):
    """Создать фиксированные same/different пары только из Validation."""
    grouped = defaultdict(list)
    for record in records:
        grouped[record['speaker']].append(record['id'])
    speakers = sorted(grouped)
    positive_speakers = [speaker for speaker in speakers if len(grouped[speaker]) >= 2]
    if len(speakers) < 2 or not positive_speakers or pairs_per_class < 1:
        raise ValueError('Недостаточно дикторов/записей для validation trials')
    rng = random.Random(seed)
    trials = []
    for label in [1, 0]:
        seen = set()
        attempts = 0
        while len(seen) < pairs_per_class:
            attempts += 1
            if attempts > pairs_per_class * 1000:
                raise ValueError('Не удалось создать заданное число уникальных validation pairs')
            if label:
                left, right = rng.sample(grouped[rng.choice(positive_speakers)], 2)
            else:
                first, second = rng.sample(speakers, 2)
                left, right = rng.choice(grouped[first]), rng.choice(grouped[second])
            seen.add(tuple(sorted((left, right))))
        trials += [{'label': label, 'left': left, 'right': right} for left, right in sorted(seen)]
    return trials


def validate_manifest(manifest):
    """Отклонить утечки дикторов, записей и шумовых источников между выборками."""
    all_ids, all_speakers, all_hashes = set(), set(), set()
    for split in ['train', 'validation', 'test']:
        records = manifest['records'][split]
        if not records:
            raise ValueError(f'Пустая выборка: {split}')
        ids = [record['id'] for record in records]
        speakers = {record['speaker'] for record in records}
        hashes = [record['sha256'] for record in records]
        if len(set(ids)) != len(ids) or len(set(hashes)) != len(hashes):
            raise ValueError(f'Дублирующиеся записи: {split}')
        if all_ids.intersection(ids) or all_speakers.intersection(speakers) or all_hashes.intersection(hashes):
            raise ValueError(f'Утечка между split: {split}')
        if any(record['samples'] < 2 for record in records):
            raise ValueError(f'Пустая запись: {split}')
        all_ids.update(ids)
        all_speakers.update(speakers)
        all_hashes.update(hashes)
        if 'plans' in manifest and split in manifest['plans']:
            if set(manifest['plans'][split]) != set(ids):
                raise ValueError(f'Планы аугментации не соответствуют записям: {split}')
            pools = manifest['resources']['noise'][split]
            noise_by_path = {resource['path']: resource for resource in pools}
            rir_by_path = {resource['path']: resource for resource in manifest['resources'].get('rir', {}).get(split, [])}
            for plan in manifest['plans'][split].values():
                if plan['noise'] not in noise_by_path or noise_by_path[plan['noise']]['sha256'] != plan['noise_sha256']:
                    raise ValueError(f'Noise взят из другого split: {split}')
                if not 0 <= plan['offset'] < noise_by_path[plan['noise']]['samples']:
                    raise ValueError('Некорректное смещение шума')
                if 'rir' in plan and (plan['rir'] not in rir_by_path or rir_by_path[plan['rir']]['sha256'] != plan['rir_sha256']):
                    raise ValueError(f'RIR взят из другого split: {split}')
    for split in ['validation', 'test']:
        speakers = {r['id']: r['speaker'] for r in manifest['records'][split]}
        trials = manifest['trials'][split]
        if {trial['label'] for trial in trials} != {0, 1}:
            raise ValueError(f'Нужны оба класса trial: {split}')
        for trial in trials:
            if trial['left'] not in speakers or trial['right'] not in speakers:
                raise ValueError(f'Неизвестный trial ID: {split}')
            if trial['left'] == trial['right'] or trial['label'] != int(speakers[trial['left']] == speakers[trial['right']]):
                raise ValueError(f'Некорректная trial pair: {split}')
    for kind, pools in manifest.get('resources', {}).items():
        seen, seen_sources = set(), set()
        for split, resources in pools.items():
            hashes = {resource['sha256'] for resource in resources}
            if seen.intersection(hashes):
                raise ValueError(f'Пересечение ресурсов {kind}: {split}')
            seen.update(hashes)
            sources = {resource.get('source_id', resource['path']) for resource in resources}
            if seen_sources.intersection(sources):
                raise ValueError(f'Пересечение исходных записей ресурсов {kind}: {split}')
            seen_sources.update(sources)


def load_manifest(config):
    """Загрузить manifest, проверив его хеш и совместимость текущего YAML."""
    path = Path(config['paths']['splits']) / 'manifest.json'
    manifest = read_json(path)
    saved_hash = manifest.pop('fingerprint')
    if digest(manifest) != saved_hash:
        raise ValueError(f'Manifest изменён: {path}')
    manifest['fingerprint'] = saved_hash
    signature = {key: config[key] for key in ['paths', 'protocol', 'augmentation']}
    if manifest['preparation'] != signature:
        raise ValueError('Конфигурация подготовки несовместима с manifest; задайте новый путь splits')
    validate_manifest(manifest)
    return manifest


def resource_pools(config):
    """Разделить MUSAN/RIR по исходным записям, сохраняя фрагменты вместе."""
    rng = random.Random(config['protocol']['split_seed'])
    result = {}
    for kind, root_name in [('noise', 'musan'), ('rir', 'rir')]:
        if kind == 'rir' and not config['augmentation']['reverb']:
            continue
        root = Path(config['paths'][root_name])
        paths = sorted(root.rglob('*.wav')) if root.is_dir() else []
        if kind == 'noise':
            paths = [path for path in paths if path.relative_to(root).parts[0] in config['augmentation']['noise_categories']]
            if any(len(path.relative_to(root).parts) not in {3, 4} for path in paths):
                raise ValueError('Ожидается MUSAN category/subset/file.wav или musan_split category/subset/source/chunk.wav')
        if not paths:
            raise FileNotFoundError(f'Нет аудиоресурсов {kind}: {root}')
        # source_id обозначает исходную запись, а не отдельный фрагмент musan_split.
        resources = []
        groups = defaultdict(list)
        for path in paths:
            relative = path.relative_to(root)
            source = relative.parent if kind == 'noise' and len(relative.parts) == 4 else relative.with_suffix('')
            resource = {'path': str(path.resolve()), 'source_id': source.as_posix(), **inspect_audio(
                path, config['protocol']['sample_rate'], config['augmentation']['minimum_rms'])}
            resources.append(resource)
            groups[resource['source_id']].append(resource)
        if len({r['sha256'] for r in resources}) != len(resources):
            raise ValueError(f'Дублирующиеся исходные ресурсы: {kind}')
        # Сначала делим источники 80/10/10, затем раскрываем их фрагменты.
        # Иначе перекрывающиеся фрагменты одной записи могут попасть в разные split.
        sources = sorted(groups)
        rng.shuffle(sources)
        first = int(len(sources) * config['augmentation']['resource_fractions'][0])
        second = first + int(len(sources) * config['augmentation']['resource_fractions'][1])
        pools = {split: [resource for source in selected for resource in groups[source]]
                 for split, selected in zip(['train', 'validation', 'test'],
                                            [sources[:first], sources[first:second], sources[second:]])}
        if any(not pool for pool in pools.values()):
            raise ValueError(f'Недостаточно файлов для разделения ресурсов: {kind}')
        result[kind] = pools
    return result


def make_splits(config):
    """Создать новый manifest и quality_report; существующий каталог защищён."""
    output = Path(config['paths']['splits'])
    if output.exists():
        raise FileExistsError(f'Split уже существует: {output}; используйте его или новый путь')
    dev = scan_corpus(config['paths']['dev'], config)
    test = scan_corpus(config['paths']['test'], config)
    if len({r['speaker'] for r in test}) != config['protocol']['official_test_speakers']:
        raise ValueError('Число test-дикторов не соответствует официальному verification-test')
    # Делим по дикторам: новые записи знакомого диктора не заменяют независимую Validation.
    speakers = sorted({r['speaker'] for r in dev})
    random.Random(config['protocol']['split_seed']).shuffle(speakers)
    count = math.ceil(len(speakers) * config['protocol']['validation_fraction'])
    validation_speakers = set(speakers[:count])
    records = {'train': [r for r in dev if r['speaker'] not in validation_speakers],
               'validation': [r for r in dev if r['speaker'] in validation_speakers], 'test': test}
    manifest = {'version': 1, 'preparation': {key: config[key] for key in ['paths', 'protocol', 'augmentation']},
                'records': records, 'resources': resource_pools(config),
                'official_trials_sha256': file_hash(config['paths']['trials']),
                'trials': {'test': read_trials(config['paths']['trials'], test),
                           'validation': validation_trials(records['validation'], config['protocol']['validation_pairs_per_class'], config['protocol']['split_seed'])},
                'conditions': conditions(config), 'plans': {}}
    # Для каждой записи один фиксированный noise/offset/RIR, одинаковый для всех losses.
    for split, split_records in records.items():
        plans = {}
        for record in split_records:
            seed = int(digest([config['augmentation']['seed'], split, record['id']])[:16], 16)
            rng = random.Random(seed)
            noise = rng.choice(manifest['resources']['noise'][split])
            plan = {'seed': seed, 'noise': noise['path'], 'noise_sha256': noise['sha256'],
                    'offset': rng.randrange(noise['samples'])}
            if 'rir' in manifest['resources']:
                rir = rng.choice(manifest['resources']['rir'][split])
                plan.update(rir=rir['path'], rir_sha256=rir['sha256'])
            plans[record['id']] = plan
        manifest['plans'][split] = plans
    validate_manifest(manifest)
    manifest['fingerprint'] = digest(manifest)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'manifest.json', manifest)
    report = {split: {'utterances': len(items), 'speakers': len({r['speaker'] for r in items}),
                      'samples': sum(r['samples'] for r in items)} for split, items in records.items()}
    report['trials'] = {split: dict(Counter(t['label'] for t in trials)) for split, trials in manifest['trials'].items()}
    write_json(output / 'quality_report.json', report)
    print(report)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=str(Path(__file__).with_name('config.yaml')))
    args = parser.parse_args()
    make_splits(load_config(args.config))
