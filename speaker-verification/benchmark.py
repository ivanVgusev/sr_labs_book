"""Короткий замер реального извлечения и вычислительной части обучения MLP.

Manifest не требуется. Замер использует небольшую выборку настоящих WAV,
штатные аугментации/ResNet и временный кеш на диске назначения. Полученные
оценки не являются гарантированным сроком; серия MLP измеряется без Validation.
"""

import argparse
import json
import math
import os
import random
import tempfile
import time
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from augmentation import make_views
from extract_embeddings import load_resnet
from losses import compute_loss, configurations
from make_splits import index_corpus, inspect_records
from model import EnhancementMLP
from project import ROOT, choose_device, conditions, load_config, seed_everything, write_json


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def sample_inputs(config, count):
    """Выбрать речь по всему dev/test и ограниченный набор ресурсов без полного сканирования WAV."""
    rng = random.Random(config['protocol']['split_seed'])
    dev = index_corpus(config['paths']['dev'])
    test = index_corpus(config['paths']['test'])
    all_records = dev + test
    selected = rng.sample(all_records, min(count, len(all_records)))
    records = inspect_records(selected, config, 'Подготовка выборки замера')
    candidates = []
    root = Path(config['paths']['musan'])
    for category in config['augmentation']['noise_categories']:
        candidates.extend(islice((root / category).rglob('*.wav'), 32))
    if not candidates:
        raise FileNotFoundError(f'Нет шума MUSAN: {root}')
    noise = inspect_records([{'path': str(path.resolve())} for path in rng.sample(candidates, min(4, len(candidates)))],
                            config, 'Шумы замера')
    responses = []
    if config['augmentation']['reverb']:
        candidates = list(islice(Path(config['paths']['rir']).rglob('*.wav'), 32))
        if not candidates:
            raise FileNotFoundError('Нет RIR для замера')
        responses = inspect_records([{'path': str(path.resolve())} for path in rng.sample(candidates, min(4, len(candidates)))],
                                    config, 'RIR замера')
    plans = []
    for record in records:
        resource = rng.choice(noise)
        plan = {'noise': resource['path'], 'noise_sha256': resource['sha256'],
                'offset': rng.randrange(resource['samples'])}
        if responses:
            response = rng.choice(responses)
            plan.update(rir=response['path'], rir_sha256=response['sha256'])
        plans.append(plan)
    speakers = sorted({record['speaker'] for record in dev})
    random.Random(config['protocol']['split_seed']).shuffle(speakers)
    validation_count = math.ceil(len(speakers) * config['protocol']['validation_fraction'])
    validation_speakers = set(speakers[:validation_count])
    counts = {'all_records': len(all_records),
              'train_records': sum(record['speaker'] not in validation_speakers for record in dev)}
    return records, plans, counts


def measure_extraction(config, records, plans, model, device, budget_seconds):
    """Измерить полный путь views -> GPU -> mmap -> flush/fsync в отдельном временном каталоге."""
    names = conditions(config)
    directory = Path(config['paths']['embeddings']).parent
    directory.mkdir(parents=True, exist_ok=True)
    # Прогрев CUDA/свёрток исключён из измерения устойчивой скорости.
    with torch.inference_mode():
        audio = next(make_views(records[0], plans[0], config))[1]
        waveform = torch.from_numpy(audio.copy()).unsqueeze(0).to(device)
        for _ in range(3):
            model(waveform)
    synchronize(device)
    durations = []
    with tempfile.TemporaryDirectory(prefix='benchmark-', dir=directory) as temporary:
        temporary = Path(temporary)
        shape = (len(records), len(names), config['resnet']['dimension'])
        embeddings = np.lib.format.open_memmap(temporary / 'embeddings.npy', mode='w+', dtype=np.float32, shape=shape)
        started = time.perf_counter()
        with (temporary / 'augmentation.jsonl').open('w') as journal, torch.inference_mode():
            for index, (record, plan) in enumerate(zip(records, plans)):
                before = time.perf_counter()
                view_metadata = {}
                for name, audio, metadata in make_views(record, plan, config):
                    waveform = torch.from_numpy(audio.copy()).unsqueeze(0).to(device)
                    embedding = model(waveform).float()
                    if (embedding.shape != (1, shape[-1]) or not torch.isfinite(embedding).all()
                            or (embedding.norm(dim=-1) <= 1e-12).any()):
                        raise ValueError(f'Некорректный эмбеддинг: {record["id"]}, {name}')
                    embeddings[index, names.index(name)] = F.normalize(embedding, dim=-1).cpu().numpy()[0]
                    view_metadata[name] = metadata
                embeddings.flush()
                journal.write(json.dumps({'id': record['id'], 'views': view_metadata}) + '\n')
                journal.flush()
                os.fsync(journal.fileno())
                write_json(temporary / 'progress.json', {'completed': index + 1}, replace=index > 0)
                synchronize(device)
                durations.append(time.perf_counter() - before)
                print(f'Извлечение: {index + 1}/{len(records)}, '
                      f'WAV {record["samples"] / config["protocol"]["sample_rate"]:.1f} с, '
                      f'все {len(names)} условий за {durations[-1]:.3f} с', flush=True)
                if time.perf_counter() - started >= budget_seconds:
                    break
        del embeddings
    return {'measured_records': len(durations), 'conditions_per_record': len(names),
            'seconds_per_record': float(np.mean(durations)), 'record_seconds': durations,
            'audio_seconds': [record['samples'] / config['protocol']['sample_rate']
                              for record in records[:len(durations)]]}


def measure_training(config, device, batches):
    """Замерить AdamW с настоящими losses на искусственных парах: без чтения кеша и Validation."""
    dimension = config['resnet']['dimension']
    noisy = F.normalize(torch.randn(config['training']['batch_size'], dimension), dim=-1)
    clean = F.normalize(torch.randn_like(noisy), dim=-1)
    if device.type == 'cuda':
        noisy, clean = noisy.pin_memory(), clean.pin_memory()
    timings = {}
    for name in configurations(config):
        model = EnhancementMLP(dimension, **config['model']).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config['training']['learning_rate'],
                                     weight_decay=config['training']['weight_decay'])

        def step():
            optimizer.zero_grad(set_to_none=True)
            loss = compute_loss(model(noisy.to(device)), clean.to(device), name, config['loss']['epsilon'])
            if not torch.isfinite(loss):
                raise ValueError('Неконечная loss в замере')
            loss.backward()
            if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all()
                   for parameter in model.parameters()):
                raise ValueError('Неконечный градиент в замере')
            optimizer.step()
            return loss.item()

        for _ in range(5):
            step()
        synchronize(device)
        started = time.perf_counter()
        for _ in range(batches):
            step()
        synchronize(device)
        timings[name] = (time.perf_counter() - started) / batches
        print(f'MLP {name}: {timings[name]:.4f} с/батч (без DataLoader, Validation и checkpoint)', flush=True)
    return timings


def benchmark(config, utterances=20, batches=30, budget_seconds=120, device_name='cuda'):
    if utterances < 1 or batches < 1 or not math.isfinite(budget_seconds) or budget_seconds <= 0:
        raise ValueError('Число записей, батчей и бюджет времени должны быть положительными')
    if config['resnet']['maximum_seconds'] is not None:
        raise ValueError('Замер использует полные записи; maximum_seconds должен быть null')
    seed_everything(config['protocol']['split_seed'])
    device = choose_device(device_name)
    print(f'Устройство: {device}; GPU: '
          f'{torch.cuda.get_device_name(device) if device.type == "cuda" else "нет"}', flush=True)
    records, plans, counts = sample_inputs(config, utterances)
    model = load_resnet(config, device)
    extraction = measure_extraction(config, records, plans, model, device, budget_seconds)
    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    training = measure_training(config, device, batches)
    pairs = counts['train_records'] * (len(conditions(config)) - 1)
    batches_per_epoch = math.ceil(pairs / config['training']['batch_size'])
    estimates = {'extraction_all_records_hours': extraction['seconds_per_record'] * counts['all_records'] / 3600,
                 'mlp_compute_epoch_seconds': {name: seconds * batches_per_epoch for name, seconds in training.items()}}
    estimates['mlp_compute_full_series_hours'] = (sum(estimates['mlp_compute_epoch_seconds'].values())
                                                * config['training']['epochs'] * len(config['training']['seeds']) / 3600)
    result = {'device': str(device), 'counts': counts, 'extraction': extraction,
              'training_batch_seconds': training, 'estimates': estimates}
    print('\nРезультаты замера:\n' + json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    print('Оценка извлечения основана на небольшой выборке и текущей нагрузке/кеше ОС. '
          'Ресурсы MUSAN/RIR выбраны из ограниченного набора. Это не гарантированный срок. '
          'Время MLP учитывает только вычислительную часть: чтение кеша, Validation, '
          'checkpoint и финальная оценка не измерены. Общий срок пока не установлен.', flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(ROOT / 'config.yaml'))
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='cuda')
    parser.add_argument('--utterances', type=int, default=20)
    parser.add_argument('--batches', type=int, default=30)
    parser.add_argument('--seconds', type=float, default=120,
                        help='Мягкий лимит извлечения, проверяется между записями; не лимит всей команды')
    args = parser.parse_args()
    benchmark(load_config(args.config), args.utterances, args.batches, args.seconds, args.device)
