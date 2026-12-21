"""Этап 1: проверить реальное аудио и зафиксировать воспроизводимый протокол.

Manifest связывает записи, trials и планы искажений; последующие этапы читают
его вместо повторного случайного выбора данных. Исходные WAV не изменяются.
"""

import argparse
import json
import math
import random
import sqlite3
import time
from collections import Counter, defaultdict
from contextlib import closing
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
        # У небольших блоков запуск потоков BLAS дороже самой редукции.
        energy += float(np.sum(np.square(block)))
    rms = math.sqrt(energy / info.frames)
    if rms < minimum_rms:
        raise ValueError(f'Слишком тихая запись, RMS={rms:g}: {path}')
    return {'samples': info.frames, 'sample_rate': info.samplerate,
            'sha256': file_hash(path), 'rms': rms}


def index_corpus(root):
    """Собрать ID/дикторов без чтения аудио для ранней проверки протокола."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f'Корпус не найден: {root}')
    records = []
    for path in sorted(root.glob('*/*/*.wav')):
        identifier = path.relative_to(root).as_posix()
        speaker, video, filename = Path(identifier).parts
        if not speaker.startswith('id') or not speaker[2:].isdigit() or not video or not filename:
            raise ValueError(f'Некорректный идентификатор: {identifier}')
        records.append({'id': identifier, 'speaker': speaker, 'path': str(path.resolve())})
    if not records:
        raise ValueError(f'Не найдены WAV по шаблону id/video/record.wav: {root}')
    return records


def file_stamp(path):
    """Дешёвая проверка изменений: размер, timestamps, inode и файловая система."""
    stat = Path(path).stat()
    return json.dumps([stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino, stat.st_dev])


def inspect_records(records, config, label):
    """Сохранять результат каждого WAV; повторный запуск использует неизменённые файлы."""
    started = last_report = time.monotonic()
    print(f'{label}: проверка аудио 0/{len(records)}', flush=True)
    # Кеш рядом с каталогами manifest переживает ошибку подготовки и смену имени split.
    # Версия относится к формату/правилам проверки, а не к комментариям в Python.
    cache_path = Path(config['paths']['splits']).parent / 'audio_checks.sqlite3'
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    parameters = digest({'version': 1, 'sample_rate': config['protocol']['sample_rate'],
                         'minimum_rms': config['augmentation']['minimum_rms']})
    inspected, reused = [], 0
    with closing(sqlite3.connect(cache_path, timeout=30)) as cache:
        cache.execute('PRAGMA journal_mode=WAL')
        cache.execute('PRAGMA synchronous=NORMAL')
        cache.execute('CREATE TABLE IF NOT EXISTS audio_checks ('
                      'path TEXT, parameters TEXT, stamp TEXT, result TEXT, PRIMARY KEY(path, parameters))')
        cache.commit()
        for completed, record in enumerate(records, 1):
            audio_path = str(Path(record['path']).resolve())
            stamp = file_stamp(audio_path)
            saved = cache.execute('SELECT stamp, result FROM audio_checks WHERE path=? AND parameters=?',
                                  (audio_path, parameters)).fetchone()
            if saved is not None and saved[0] == stamp:
                info = json.loads(saved[1])
                reused += 1
            else:
                info = inspect_audio(audio_path, config['protocol']['sample_rate'],
                                     config['augmentation']['minimum_rms'])
                if file_stamp(audio_path) != stamp:
                    raise ValueError(f'Файл изменился во время проверки: {audio_path}')
                cache.execute('INSERT OR REPLACE INTO audio_checks VALUES (?, ?, ?, ?)',
                              (audio_path, parameters, stamp, json.dumps(info, allow_nan=False)))
                # Отдельная короткая транзакция на файл сохраняется и при исключении далее.
                # WAL/NORMAL избегает отдельного fsync на каждом из сотен тысяч файлов.
                cache.commit()
            inspected.append({**record, **info})
            now = time.monotonic()
            if completed % 1000 == 0 or completed == len(records) or now - last_report >= 10:
                print(f'{label}: {completed}/{len(records)}, из кеша {reused}, '
                      f'прошло {now - started:.1f} с', flush=True)
                last_report = now
    return inspected


def duplicate_audio_summary(records):
    """Повторы содержимого внутри split диагностируются, а не удаляются."""
    by_hash = defaultdict(list)
    for record in records:
        by_hash[record['sha256']].append(record)
    groups = [items for items in by_hash.values() if len(items) > 1]
    return {'groups': len(groups), 'extra_files': sum(len(items) - 1 for items in groups),
            'speaker_conflicts': sum(len({item.get('speaker') for item in items}) > 1 for items in groups),
            'examples': [[item['path'] for item in items[:5]] for items in groups[:5]]}


def scan_corpus(root, config):
    """Проиндексировать и проверить WAV корпуса; make_splits разделяет эти этапы."""
    return inspect_records(index_corpus(root), config, Path(root).name)


def trial_summary(trials):
    """Посчитать повторы без удаления строк и без перестановки сторон пары."""
    oriented = Counter((trial['label'], trial['left'], trial['right']) for trial in trials)
    unordered = defaultdict(set)
    for label, left, right in oriented:
        unordered[(label, *sorted((left, right)))].add((left, right))
    return {'rows': len(trials), 'exact_duplicates': sum(count - 1 for count in oriented.values()),
            'reversed_pairs': sum(len(directions) > 1 for directions in unordered.values()),
            'self_pairs': sum(trial['left'] == trial['right'] for trial in trials)}


def read_trials(path, records):
    """Проверить ID/метки и сохранить все строки официального протокола в исходном порядке."""
    by_id = {record['id']: record for record in records}
    trials = []
    with Path(path).open(encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            parts = line.split()
            if len(parts) != 3 or parts[0] not in {'0', '1'}:
                raise ValueError(f'Некорректный trial, строка {number}: {path}')
            label, left, right = int(parts[0]), parts[1], parts[2]
            if left not in by_id or right not in by_id:
                raise ValueError(f'Trial с неизвестной записью: строка {number}')
            if label != int(by_id[left]['speaker'] == by_id[right]['speaker']):
                raise ValueError(f'Метка trial не соответствует дикторам: строка {number}')
            # Официальный список задаёт также кратность и направление сравнения.
            # Повторы, обратные пары и положительные самопары не удаляем.
            trials.append({'label': label, 'left': left, 'right': right})
    if {trial['label'] for trial in trials} != {0, 1}:
        raise ValueError('Trial-протокол должен содержать оба класса')
    print(f'Официальные trials проверены, все строки сохранены: {trial_summary(trials)}', flush=True)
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
    positive_capacity = sum(len(items) * (len(items) - 1) // 2 for items in grouped.values())
    total = len(records)
    negative_capacity = total * (total - 1) // 2 - positive_capacity
    if pairs_per_class > min(positive_capacity, negative_capacity):
        raise ValueError('Недостаточно уникальных validation pairs для заданного pairs_per_class')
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
        if len(set(ids)) != len(ids):
            raise ValueError(f'Дублирующиеся ID записей: {split}')
        if all_ids.intersection(ids) or all_speakers.intersection(speakers):
            raise ValueError(f'Утечка ID/дикторов между split: {split}')
        overlap = all_hashes.intersection(hashes)
        if overlap:
            examples = [record['path'] for record in records if record['sha256'] in overlap][:5]
            raise ValueError(f'Одинаковое аудио между выборками: {split}; примеры: {examples}')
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
            if (split == 'validation' and trial['left'] == trial['right']) or trial['label'] != int(speakers[trial['left']] == speakers[trial['right']]):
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


def partition_resources(resources, config, rng):
    """Делить источники целиком: все фрагменты исходной записи остаются вместе."""
    # Связываем источники с одинаковыми WAV; связь может идти через разные фрагменты.
    # Весь связанный набор должен оказаться в одном split, без удаления копий.
    parent = {resource['source_id']: resource['source_id'] for resource in resources}

    def find(source):
        while parent[source] != source:
            parent[source] = parent[parent[source]]
            source = parent[source]
        return source

    by_hash = {}
    for resource in resources:
        checksum = resource.get('sha256')
        if checksum is not None:
            source = resource['source_id']
            other = by_hash.setdefault(checksum, source)
            left, right = find(source), find(other)
            parent[max(left, right)] = min(left, right)
    groups = defaultdict(list)
    for resource in resources:
        groups[find(resource['source_id'])].append(resource)
    sources = sorted(groups)
    rng.shuffle(sources)
    first = int(len(sources) * config['augmentation']['resource_fractions'][0])
    second = first + int(len(sources) * config['augmentation']['resource_fractions'][1])
    pools = {split: [resource for source in selected for resource in groups[source]]
             for split, selected in zip(['train', 'validation', 'test'],
                                        [sources[:first], sources[first:second], sources[second:]])}
    if any(not pool for pool in pools.values()):
        raise ValueError('Недостаточно файлов исходных записей для разделения ресурсов')
    return pools


def index_resources(config):
    """Проверить наличие, структуру и число источников MUSAN/RIR до чтения WAV."""
    result = {}
    rng = random.Random(config['protocol']['split_seed'])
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
        resources = []
        for path in paths:
            relative = path.relative_to(root)
            source = relative.parent if kind == 'noise' and len(relative.parts) == 4 else relative.with_suffix('')
            resources.append({'path': str(path.resolve()), 'source_id': source.as_posix()})
        partition_resources(resources, config, rng)
        result[kind] = resources
    return result


def resource_pools(config, indexed=None):
    """Прочитать ресурсы и разделить по источникам, сохраняя фрагменты вместе."""
    indexed = index_resources(config) if indexed is None else indexed
    rng = random.Random(config['protocol']['split_seed'])
    result = {}
    for kind, records in indexed.items():
        resources = inspect_records(records, config, kind)
        result[kind] = partition_resources(resources, config, rng)
    return result


def make_splits(config):
    """Создать новый manifest и quality_report; существующий каталог защищён."""
    output = Path(config['paths']['splits'])
    if output.exists():
        raise FileExistsError(f'Split уже существует: {output}; используйте его или новый путь')
    print('Предварительная проверка ID, trials и структуры ресурсов без чтения аудио', flush=True)
    dev = index_corpus(config['paths']['dev'])
    test = index_corpus(config['paths']['test'])
    if len({r['speaker'] for r in test}) != config['protocol']['official_test_speakers']:
        raise ValueError('Число test-дикторов не соответствует официальному verification-test')
    if {r['speaker'] for r in dev}.intersection(r['speaker'] for r in test):
        raise ValueError('Утечка дикторов между dev и test')
    official_trials = read_trials(config['paths']['trials'], test)
    # Делим по дикторам: новые записи знакомого диктора не заменяют независимую Validation.
    speakers = sorted({r['speaker'] for r in dev})
    random.Random(config['protocol']['split_seed']).shuffle(speakers)
    count = math.ceil(len(speakers) * config['protocol']['validation_fraction'])
    validation_speakers = set(speakers[:count])
    validation_records = [r for r in dev if r['speaker'] in validation_speakers]
    generated_trials = validation_trials(validation_records, config['protocol']['validation_pairs_per_class'],
                                        config['protocol']['split_seed'])
    indexed_resources = index_resources(config)
    print('Предварительная проверка пройдена; начинаем чтение WAV и SHA256', flush=True)
    dev = inspect_records(dev, config, 'VoxCeleb dev')
    test = inspect_records(test, config, 'VoxCeleb test')
    records = {'train': [r for r in dev if r['speaker'] not in validation_speakers],
               'validation': [r for r in dev if r['speaker'] in validation_speakers], 'test': test}
    manifest = {'version': 1, 'preparation': {key: config[key] for key in ['paths', 'protocol', 'augmentation']},
                'records': records, 'resources': {},
                'official_trials_sha256': file_hash(config['paths']['trials']),
                'trials': {'test': official_trials, 'validation': generated_trials},
                'conditions': conditions(config)}
    # Между выборками копии аудио недопустимы; внутри split они остаются в отчёте.
    validate_manifest(manifest)
    manifest['resources'] = resource_pools(config, indexed_resources)
    manifest['plans'] = {}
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
    report['official_trial_summary'] = trial_summary(official_trials)
    report['duplicate_audio'] = {split: duplicate_audio_summary(items) for split, items in records.items()}
    report['duplicate_resources'] = {kind: duplicate_audio_summary(
        [resource for items in pools.values() for resource in items])
        for kind, pools in manifest['resources'].items()}
    write_json(output / 'quality_report.json', report)
    print(report)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=str(Path(__file__).with_name('config.yaml')))
    args = parser.parse_args()
    make_splits(load_config(args.config))
