"""Чтение проверенного кеша и формирование пар degraded/clean для MLP.

Оси embeddings.npy: [запись, условие искажения, координата эмбеддинга].
Порядок ID и условий берётся из metadata, а не угадывается по индексу.
"""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from make_splits import load_manifest
from project import conditions, file_hash, read_json


class EmbeddingStore:
    """Проверенный mmap-кеш: массив читается с диска без полной загрузки в RAM."""
    def __init__(self, config, split):
        self.manifest = load_manifest(config)
        directory = Path(config['paths']['embeddings']) / split
        self.metadata = read_json(directory / 'metadata.json')
        from extract_embeddings import extraction_signature
        if self.metadata['signature'] != extraction_signature(config, self.manifest):
            raise ValueError(f'Кеш не соответствует конфигурации: {directory}')
        for name, key in [('embeddings.npy', 'embeddings_sha256'), ('augmentation.jsonl', 'augmentation_sha256')]:
            if file_hash(directory / name) != self.metadata[key]:
                raise ValueError(f'Повреждён кеш: {directory / name}')
        self.embeddings = np.load(directory / 'embeddings.npy', mmap_mode='r')
        self.ids = self.metadata['ids']
        self.conditions = self.metadata['conditions']
        if self.conditions != conditions(config) or self.conditions != self.manifest['conditions']:
            raise ValueError('Условия извлечения не соответствуют manifest/config')
        expected_ids = [record['id'] for record in self.manifest['records'][split]]
        if self.ids != expected_ids or len(set(self.ids)) != len(self.ids):
            raise ValueError('Нарушено соответствие ID между кешем и manifest')
        if list(self.embeddings.shape) != self.metadata['shape'] or self.embeddings.shape != (len(self.ids), len(self.conditions), config['resnet']['dimension']):
            raise ValueError('Неверная размерность кеша')
        for start in range(0, len(self.ids), 1024):
            block = self.embeddings[start:start + 1024]
            if not np.isfinite(block).all() or not np.allclose(np.linalg.norm(block, axis=-1), 1., atol=1e-5):
                raise ValueError('В кеше нарушена нормализация или есть NaN/Inf')
        self.fingerprint = self.metadata['embeddings_sha256']

    def condition(self, name):
        return self.embeddings[:, self.conditions.index(name), :]


class EmbeddingPairs(Dataset):
    """Все degraded views одной записи обучаются на её собственном clean-векторе."""
    def __init__(self, store):
        self.store = store
        self.views = [name for name in store.conditions if name != 'clean']
        if not self.views:
            raise ValueError('Отсутствуют degraded-эмбеддинги')

    def __len__(self):
        return len(self.store.ids) * len(self.views)

    def __getitem__(self, index):
        # Линейный индекс разворачивается в запись и вариант искажения этой же записи.
        record_index, condition_index = divmod(index, len(self.views))
        noisy = self.store.condition(self.views[condition_index])[record_index]
        clean = self.store.condition('clean')[record_index]
        return torch.from_numpy(noisy.copy()), torch.from_numpy(clean.copy())
