"""Извлечение x-vector с отдельным кешем и возобновлением после сбоя."""

import fcntl
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
PIPELINE = ROOT.parent / 'speaker-verification'
sys.path.insert(0, str(PIPELINE))

from augmentation import make_views
from make_splits import load_manifest
from project import conditions, file_hash, read_json, require_space, seed_everything, write_json

REPO_ID = 'speechbrain/spkrec-xvect-voxceleb'
MODEL_FILES = ('hyperparams.yaml', 'embedding_model.ckpt', 'mean_var_norm_emb.ckpt',
               'classifier.ckpt', 'label_encoder.txt')
DIMENSION = 512


def load_experiment_manifest(config):
    preparation_paths = config.get('xvector', {}).get('preparation_paths')
    if preparation_paths is None:
        return load_manifest(config)
    preparation_config = dict(config)
    preparation_config['paths'] = dict(preparation_paths)
    return load_manifest(preparation_config)


def prepare_model():
    """Скачать один снимок модели и зафиксировать его commit и хеши файлов."""
    from huggingface_hub import snapshot_download

    directory = ROOT / 'models'
    directory.mkdir(parents=True, exist_ok=True)
    metadata_path = directory / 'model.json'
    saved = read_json(metadata_path) if metadata_path.exists() else None
    revision = saved['revision'] if saved else 'main'
    snapshot = Path(snapshot_download(repo_id=REPO_ID, revision=revision,
                                      cache_dir=directory / 'hub', allow_patterns=list(MODEL_FILES)))
    commit = snapshot.name
    if not re.fullmatch(r'[0-9a-f]{40}', commit):
        raise ValueError(f'Неожиданная ревизия модели: {commit}')
    hashes = {name: file_hash(snapshot / name) for name in MODEL_FILES}
    metadata = {'repo_id': REPO_ID, 'revision': commit, 'files': hashes}
    if saved is not None and saved != metadata:
        raise ValueError('Файлы предобученной модели изменились')
    if saved is None:
        write_json(metadata_path, metadata)
    return snapshot, metadata


def load_encoder(snapshot, device):
    """Загрузить локальный снимок SpeechBrain без повторного выбора ревизии."""
    from speechbrain.inference.speaker import EncoderClassifier

    encoder = EncoderClassifier.from_hparams(source=str(snapshot),
                                             savedir=str(ROOT / 'models' / 'speechbrain'),
                                             run_opts={'device': str(device)})
    return encoder.eval()


def embedding(encoder, audio, device):
    waveform = torch.from_numpy(np.asarray(audio, dtype=np.float32).copy()).unsqueeze(0).to(device)
    with torch.inference_mode():
        value = encoder.encode_batch(waveform).float().reshape(1, -1)
        if value.shape != (1, DIMENSION) or not torch.isfinite(value).all():
            raise ValueError(f'Некорректная форма или значения x-vector: {tuple(value.shape)}')
        if (value.norm(dim=-1) <= 1e-12).any():
            raise ValueError('Нулевой x-vector')
        return F.normalize(value, dim=-1).cpu().numpy()[0]


def extraction_signature(config, manifest, model_metadata):
    import speechbrain
    import torchaudio

    return {'manifest': manifest['fingerprint'], 'model': model_metadata,
            'augmentation': config['augmentation'], 'sample_rate': config['protocol']['sample_rate'],
            'extract_sha256': file_hash(__file__),
            'augmentation_sha256': file_hash(PIPELINE / 'augmentation.py'),
            'speechbrain': speechbrain.__version__, 'torchaudio': torchaudio.__version__,
            'normalization': 'l2_per_utterance', 'dimension': DIMENSION}


class XVectorStore:
    """Проверенный кеш с интерфейсом для существующего обучения и оценки."""

    def __init__(self, config, split, model_metadata):
        self.manifest = load_experiment_manifest(config)
        directory = Path(config['paths']['embeddings']) / split
        self.metadata = read_json(directory / 'metadata.json')
        expected = extraction_signature(config, self.manifest, model_metadata)
        if self.metadata['signature'] != expected:
            raise ValueError(f'Кеш не соответствует конфигурации: {directory}')
        for name, key in [('embeddings.npy', 'embeddings_sha256'),
                          ('augmentation.jsonl', 'augmentation_sha256')]:
            if file_hash(directory / name) != self.metadata[key]:
                raise ValueError(f'Повреждён кеш: {directory / name}')
        self.embeddings = np.load(directory / 'embeddings.npy', mmap_mode='r')
        self.ids = self.metadata['ids']
        self.conditions = self.metadata['conditions']
        self.fingerprint = self.metadata['embeddings_sha256']
        records = self.manifest['records'][split]
        expected_shape = (len(records), len(conditions(config)), DIMENSION)
        if self.ids != [record['id'] for record in records] or self.conditions != conditions(config):
            raise ValueError(f'Нарушен порядок записей или условий: {directory}')
        if self.embeddings.shape != expected_shape:
            raise ValueError(f'Неверная форма кеша: {directory}')
        for start in range(0, len(self.ids), 1024):
            block = self.embeddings[start:start + 1024]
            if not np.isfinite(block).all() or not np.allclose(np.linalg.norm(block, axis=-1), 1., atol=1e-5):
                raise ValueError(f'Некорректные эмбеддинги: {directory}')

    def condition(self, name):
        return self.embeddings[:, self.conditions.index(name), :]


def extract_split(config, split, snapshot, model_metadata, device):
    """Повторять только последнюю неподтверждённую запись."""
    if split not in {'train', 'validation', 'test'}:
        raise ValueError(f'Неизвестный split: {split}')
    manifest = load_experiment_manifest(config)
    signature = extraction_signature(config, manifest, model_metadata)
    directory = Path(config['paths']['embeddings']) / split
    directory.parent.mkdir(parents=True, exist_ok=True)
    lock_path = directory.parent / f'.{split}.lock'
    with lock_path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'Другой процесс извлекает {split}') from error
        if (directory / 'metadata.json').exists():
            XVectorStore(config, split, model_metadata)
            print(f'Кеш уже готов: {directory}', flush=True)
            return
        records = manifest['records'][split]
        names = conditions(config)
        shape = (len(records), len(names), DIMENSION)
        progress_path = directory / 'progress.json'
        if directory.exists():
            if not progress_path.exists():
                if any(directory.iterdir()):
                    raise ValueError(f'Нет прогресса для существующего кеша: {directory}')
                write_json(progress_path, {'signature': signature, 'completed': 0})
            progress = read_json(progress_path)
            if progress['signature'] != signature:
                raise ValueError(f'Незавершённый кеш несовместим: {directory}')
            completed = progress['completed']
            if not isinstance(completed, int) or not 0 <= completed <= len(records):
                raise ValueError(f'Неверный счётчик прогресса: {directory}')
            embeddings_path = directory / 'embeddings.npy'
            if completed == 0 and not embeddings_path.exists():
                output = np.lib.format.open_memmap(embeddings_path, mode='w+', dtype=np.float32, shape=shape)
            else:
                output = np.load(embeddings_path, mmap_mode='r+')
            if output.shape != shape or output.dtype != np.float32:
                raise ValueError(f'Неверная форма незавершённого кеша: {directory}')
        else:
            require_space(directory.parent, int(np.prod(shape)) * 4 + 16 * 1024 * 1024)
            directory.mkdir()
            write_json(progress_path, {'signature': signature, 'completed': 0})
            completed = 0
            output = np.lib.format.open_memmap(directory / 'embeddings.npy', mode='w+', dtype=np.float32, shape=shape)
        journal_path = directory / 'augmentation.jsonl'
        previous = journal_path.read_text().splitlines()[:completed] if journal_path.exists() else []
        if len(previous) != completed:
            raise ValueError(f'Журнал короче подтверждённого прогресса: {journal_path}')
        seed_everything(config['protocol']['split_seed'])
        encoder = load_encoder(snapshot, device)
        started = time.monotonic()
        with journal_path.open('w') as journal:
            for line in previous:
                journal.write(line + '\n')
            journal.flush()
            os.fsync(journal.fileno())
            for index in range(completed, len(records)):
                record = records[index]
                view_metadata = {}
                for name, audio, metadata in make_views(record, manifest['plans'][split][record['id']], config):
                    output[index, names.index(name)] = embedding(encoder, audio, device)
                    view_metadata[name] = metadata
                if set(view_metadata) != set(names):
                    raise ValueError(f'Неполный набор условий: {record["id"]}')
                output.flush()
                journal.write(json.dumps({'id': record['id'], 'views': view_metadata}, allow_nan=False) + '\n')
                journal.flush()
                os.fsync(journal.fileno())
                write_json(progress_path, {'signature': signature, 'completed': index + 1}, replace=True)
                if (index + 1) % 100 == 0 or index + 1 == len(records):
                    processed = index + 1 - completed
                    elapsed = time.monotonic() - started
                    remaining_hours = (len(records) - index - 1) * elapsed / max(processed, 1) / 3600
                    print(f'{split}: {index + 1}/{len(records)}, оценка остатка {remaining_hours:.1f} ч', flush=True)
        write_json(directory / 'metadata.json',
                   {'signature': signature, 'ids': [record['id'] for record in records],
                    'conditions': names, 'shape': list(shape),
                    'embeddings_sha256': file_hash(directory / 'embeddings.npy'),
                    'augmentation_sha256': file_hash(journal_path)})
        print(f'Кеш сохранён: {directory}', flush=True)
