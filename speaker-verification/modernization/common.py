"""Общий ввод, оценка и состояние экспериментов на готовых эмбеддингах."""

import csv
import fcntl
import io
import os
import socket
import statistics
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PIPELINE = HERE.parent
sys.path.insert(0, str(PIPELINE))

from dataset import EmbeddingStore
from evaluate import transform_embeddings, verification_metrics
from model import EnhancementMLP
from project import code_version, digest, file_hash, read_json, write_json


@contextmanager
def locked(directory, name):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f'.{name}.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'Уже запущен процесс для {directory.name}/{name}') from error
        yield


class Heartbeat:
    """Обновлять время жизни независимо от прогресса вычислений."""

    def __init__(self, path, interval):
        self.path = path
        self.interval = interval
        self.started = time.time()
        self.progress_at = self.started
        self.stage = 'подготовка'
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.error = None
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def _write(self, state='running', error=None, announce=True):
        now = time.time()
        with self.lock:
            status = {'state': state, 'stage': self.stage, 'pid': os.getpid(),
                      'host': socket.gethostname(), 'updated_at': now,
                      'progress_at': self.progress_at, 'interval_seconds': self.interval,
                      'started_at': self.started}
            if error is not None:
                status['error'] = error
            write_json(self.path, status, replace=True)
        if announce:
            print(f'[{state}] {status["stage"]} | {now - self.started:.0f} c, '
                  f'без смены этапа {now - status["progress_at"]:.0f} c', flush=True)

    def _loop(self):
        while not self.stop.wait(self.interval):
            try:
                self._write()
            except Exception as error:
                self.error = error
                print(f'Ошибка записи heartbeat: {error}', file=sys.stderr, flush=True)
                return

    def update(self, stage, announce=True):
        if self.error is not None:
            raise RuntimeError('Не удалось записать heartbeat') from self.error
        with self.lock:
            self.stage = stage
            self.progress_at = time.time()
        self._write(announce=announce)

    def __enter__(self):
        self._write()
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.stop.set()
        self.thread.join()
        if exc is not None:
            state = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
            try:
                self._write(state, str(exc) or exc_type.__name__)
            except Exception as error:
                print(f'Не удалось записать состояние {state}: {error}', file=sys.stderr)
        elif self.error is not None:
            raise RuntimeError('Не удалось записать heartbeat') from self.error
        else:
            self._write('completed')


def status(directory):
    paths = sorted(directory.glob('*/heartbeat.json'))
    if not paths:
        print(f'Записи heartbeat пока нет: {directory}')
    for path in paths:
        record = read_json(path)
        state = record['state']
        now = time.time()
        age = max(0, now - record['updated_at'])
        if state == 'running':
            if age > max(10, 3 * record['interval_seconds']):
                state = 'stale'
            if record['host'] == socket.gethostname():
                try:
                    os.kill(record['pid'], 0)
                except ProcessLookupError:
                    state = 'stopped'
                except PermissionError:
                    pass
        print(f'{path.parent.name}: {state} | {record["stage"]} | heartbeat {age:.0f} c назад | '
              f'прогресс {max(0, now - record["progress_at"]):.0f} c назад')
        if record.get('error'):
            print(record['error'])


def checked_name(value):
    if not value or value in {'.', '..'} or Path(value).name != value:
        raise ValueError(f'Ожидается имя каталога: {value!r}')
    return value


def store_signature(store, split):
    return {'cache': store.fingerprint, 'extraction': store.metadata['signature'],
            'manifest': store.manifest['fingerprint'],
            'trials': digest(store.manifest['trials'][split]) if split != 'train' else None}


class Run:
    def __init__(self, config, args, device):
        self.config = config
        self.args = args
        self.device = device
        self.seeds = sorted(args.seeds or config['training']['seeds'])
        self.results = Path(config['paths']['results']) / args.output_name
        self.checkpoints = Path(config['paths']['checkpoints']) / args.output_name
        self.source = Path(config['paths']['checkpoints']) / args.source_experiment
        self.batch = config['training']['validation_batch_size']
        self.stores = {}
        self.source_info = {}

    def store(self, split, beat):
        if split not in self.stores:
            beat.update(f'[{split}] проверка кеша ResNet')
            try:
                self.stores[split] = EmbeddingStore(self.config, split)
            except FileNotFoundError as error:
                raise FileNotFoundError(f'Нужен готовый кеш ResNet для {split}: {error.filename}') from error
        return self.stores[split]

    def source_path(self, seed):
        return self.source / f'vmf_seed{seed}' / 'best.pt'

    def source_model(self, seed, validation, train=None):
        path = self.source_path(seed)
        if read_json(path.parent / 'status.json')['state'] != 'completed':
            raise ValueError(f'Исходный запуск не завершён: {path.parent}')
        checksum = file_hash(path)
        if seed in self.source_info and self.source_info[seed] != checksum:
            raise ValueError(f'Исходный checkpoint изменился во время прогона: {path}')
        checkpoint = torch.load(path, weights_only=True, map_location='cpu')
        source_config = dict(checkpoint['config'])
        source_config['resnet'] = dict(source_config['resnet'],
                                       source_training_verified=self.config['resnet']['source_training_verified'])
        if (source_config != self.config or checkpoint['loss_name'] != 'vmf' or checkpoint['seed'] != seed
                or checkpoint['code_version'] != code_version()
                or checkpoint['manifest'] != validation.manifest['fingerprint']
                or checkpoint['extraction'] != validation.metadata['signature']
                or checkpoint['data']['validation'] != validation.fingerprint
                or (train is not None and checkpoint['data']['train'] != train.fingerprint)):
            raise ValueError(f'Исходный checkpoint несовместим с конфигурацией или кешем: {path}')
        self.source_info[seed] = checksum
        model = EnhancementMLP(self.config['resnet']['dimension'], **self.config['model'])
        model.load_state_dict(checkpoint['model'], strict=True)
        return model.to(self.device)

    def model(self, weights):
        model = EnhancementMLP(self.config['resnet']['dimension'], **self.config['model'])
        model.load_state_dict(weights, strict=True)
        return model.to(self.device)


def runtime_signature(device):
    return {'device': str(device), 'torch': str(torch.__version__), 'numpy': np.__version__,
            'cuda': torch.version.cuda if device.type == 'cuda' else None,
            'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None}


def ensure_compatible_caches(*stores):
    first = stores[0]
    for store in stores[1:]:
        if (store.manifest['fingerprint'] != first.manifest['fingerprint']
                or store.metadata['signature'] != first.metadata['signature']):
            raise ValueError('Кеши получены на разных данных или с разными настройками ResNet')


class Trials:
    def __init__(self, store, split):
        indices = {identifier: index for index, identifier in enumerate(store.ids)}
        trials = store.manifest['trials'][split]
        self.left = np.array([indices[trial['left']] for trial in trials])
        self.right = np.array([indices[trial['right']] for trial in trials])
        self.labels = np.array([trial['label'] for trial in trials])

    def eer(self, left, right):
        scores = np.empty(len(self.left), dtype=np.float64)
        for start in range(0, len(scores), 4096):
            batch = slice(start, start + 4096)
            scores[batch] = (left[self.left[batch]] * right[self.right[batch]]).sum(axis=1)
        return 100 * verification_metrics(self.labels, scores)['eer']


def test_metrics(run, store, transform, beat, label):
    trials = Trials(store, 'test')
    clean = transform(store.condition('clean'))
    metrics = {'clean': trials.eer(clean, clean)}
    for condition in store.conditions:
        if condition != 'clean':
            beat.update(f'{label} / Test / {condition}', announce=False)
            values = transform(store.condition(condition))
            metrics[condition] = trials.eer(values, values)
            metrics[f'clean_{condition}'] = trials.eer(clean, values)
    return metrics


def embed(run, model, values):
    return transform_embeddings(model, values, run.device, run.batch)


def cached_value(path, signature, calculate):
    if path.exists():
        saved = read_json(path)
        if saved['signature'] != signature:
            raise ValueError(f'Сохранённый этап несовместим: {path}. Задайте другое --output-name.')
        return saved['value']
    value = calculate()
    write_json(path, {'signature': signature, 'value': value})
    return value


def atomic_csv(path, rows):
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        stream.write(buffer.getvalue())
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def report(directory, evaluations, reference=None):
    rows = []
    summary = []
    for method, by_seed in evaluations.items():
        for seed, metrics in by_seed.items():
            rows.extend({'method': method, 'seed': seed, 'condition': condition, 'eer_percent': value}
                        for condition, value in metrics.items())
        for condition in next(iter(by_seed.values())):
            values = [metrics[condition] for metrics in by_seed.values()]
            mean = statistics.mean(values)
            baseline = evaluations['baseline'][None][condition]
            compared = evaluations[reference] if reference else None
            delta = baseline - mean
            summary.append({'method': method, 'condition': condition, 'seeds': len(values),
                            'eer_mean_percent': mean, 'eer_std_pp': statistics.stdev(values) if len(values) > 1 else None,
                            'reduction_vs_baseline_pp': delta,
                            'reduction_vs_baseline_percent': 100 * delta / baseline if baseline else None,
                            'reduction_vs_control_pp': (statistics.mean(compared[seed][condition] - metric[condition]
                                                                        for seed, metric in by_seed.items())
                                                        if compared and method != 'baseline' else None)})
    atomic_csv(directory / 'individual.csv', rows)
    atomic_csv(directory / 'summary.csv', summary)
    for row in summary:
        if row['condition'] == 'clean':
            print(f'{row["method"]}: Cleaned EER {row["eer_mean_percent"]:.4f}%', flush=True)
    print(f'Результаты: {directory / "summary.csv"}', flush=True)
