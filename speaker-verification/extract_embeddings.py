"""Этап 2: превратить WAV в кеш нормализованных векторов ResNet.

ResNet заморожена. Для каждой записи сохраняются clean и все degraded views.
Во время обучения MLP используются эти векторы, повторный проход WAV не нужен.
"""

import argparse
import fcntl
import importlib
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from augmentation import make_views
from make_splits import load_manifest
from project import ROOT, choose_device, code_version, conditions, digest, file_hash, load_config, read_json, require_space, seed_everything, write_json


def load_resnet(config, device):
    """Загрузить именно lab4 ResNet с полным совпадением весов и отключить обучение."""
    path = Path(config['paths']['weights'])
    if not path.is_file():
        raise FileNotFoundError(f'Нет весов ResNet: {path}')
    laboratory = ROOT.parent / 'lab4'
    if 'ResNetBlocks' in sys.modules and Path(sys.modules['ResNetBlocks'].__file__).parent != laboratory:
        raise RuntimeError('Уже импортирована другая ResNetBlocks; запустите в отдельном процессе')
    sys.path.insert(0, str(laboratory))
    module = importlib.import_module('ResNetSE34V2')
    model = module.MainModel(nOut=config['resnet']['dimension'], encoder_type=config['resnet']['encoder'],
                             n_mels=config['resnet']['n_mels'])
    weights = torch.load(path, weights_only=True, map_location='cpu')
    state = {key[6:]: value for key, value in weights.items() if key.startswith('__S__.')}
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False).to(device)


def extraction_signature(config, manifest):
    """Описать всё, что влияет на численные значения кешированных эмбеддингов."""
    laboratory = ROOT.parent / 'lab4'
    return {'manifest': manifest['fingerprint'], 'resnet': {key: value for key, value in config['resnet'].items() if key != 'source_training_verified'},
            'weights_sha256': file_hash(config['paths']['weights']),
            'sources': {name: file_hash(laboratory / name) for name in ['ResNetSE34V2.py', 'ResNetBlocks.py', 'preproc.py']},
            'implementation': {name: file_hash(ROOT / name) for name in ['augmentation.py', 'extract_embeddings.py', 'project.py']},
            'torch': torch.__version__, 'torchaudio': importlib.import_module('torchaudio').__version__,
            'sample_rate': config['protocol']['sample_rate'], 'augmentation': config['augmentation'],
            'normalization': 'l2_per_utterance', 'dtype': 'float32', 'method': 'full_utterance'}


def _extract_split(config, split, resume=False, device_name=None):
    """Использовать готовый кеш или дописать его с последней подтверждённой записи."""
    manifest = load_manifest(config)
    if config['resnet']['maximum_seconds'] is not None:
        raise ValueError('Этот протокол использует полную запись; maximum_seconds должен быть null')
    signature = extraction_signature(config, manifest)
    directory = Path(config['paths']['embeddings']) / split
    metadata_path = directory / 'metadata.json'
    if metadata_path.exists():
        saved = read_json(metadata_path)
        if saved['signature'] != signature:
            raise ValueError(f'Несовместимый кеш {directory}; задайте новый путь embeddings')
        from dataset import EmbeddingStore
        EmbeddingStore(config, split)
        print(f'Используется готовый кеш: {directory}')
        return
    records = manifest['records'][split]
    names = conditions(config)
    # Одна строка содержит все условия одной записи, последняя ось имеет размер 512.
    shape = (len(records), len(names), config['resnet']['dimension'])
    progress_path = directory / 'progress.json'
    if directory.exists():
        if not resume or not progress_path.exists():
            raise FileExistsError(f'Незавершённый кеш: {directory}; используйте --resume или новый путь')
        progress = read_json(progress_path)
        if progress['signature'] != signature:
            raise ValueError('Незавершённый кеш имеет другую конфигурацию')
        completed = progress['completed']
        embeddings = np.load(directory / 'embeddings.npy', mmap_mode='r+')
    else:
        require_space(directory.parent, int(np.prod(shape)) * 4 + 16 * 1024 * 1024)
        directory.mkdir()
        completed = 0
        embeddings = np.lib.format.open_memmap(directory / 'embeddings.npy', mode='w+', dtype=np.float32, shape=shape)
        write_json(progress_path, {'signature': signature, 'completed': 0})
    seed_everything(config['protocol']['split_seed'])
    device = choose_device(device_name or config['training']['device'])
    model = load_resnet(config, device)
    metadata_file = directory / 'augmentation.jsonl'
    # При возобновлении восстанавливаем журнал только для подтверждённого префикса
    existing = metadata_file.read_text().splitlines()[:completed] if metadata_file.exists() else []
    with metadata_file.open('w', encoding='utf-8') as journal:
        for line in existing:
            journal.write(line + '\n')
        import json
        with torch.inference_mode():
            for index in range(completed, len(records)):
                record = records[index]
                view_metadata = {}
                for name, audio, metadata in make_views(record, manifest['plans'][split][record['id']], config):
                    waveform = torch.from_numpy(audio.copy()).unsqueeze(0).to(device)
                    embedding = model(waveform).float()
                    if embedding.shape != (1, shape[-1]) or not torch.isfinite(embedding).all() or (embedding.norm(dim=-1) <= 1e-12).any():
                        raise ValueError(f'Некорректный эмбеддинг: {record["id"]}, {name}')
                    embeddings[index, names.index(name)] = F.normalize(embedding, dim=-1).cpu().numpy()[0]
                    view_metadata[name] = metadata
                # Сначала сохраняем векторы и журнал, затем подтверждаем прогресс записи.
                # При сбое незавершённая запись будет вычислена повторно целиком.
                embeddings.flush()
                journal.write(json.dumps({'id': record['id'], 'views': view_metadata}) + '\n')
                journal.flush()
                os.fsync(journal.fileno())
                write_json(progress_path, {'signature': signature, 'completed': index + 1}, replace=True)
                if (index + 1) % 100 == 0:
                    print(f'{split}: {index + 1}/{len(records)}')
    # metadata.json появляется только у полностью готового кеша.
    write_json(metadata_path, {'signature': signature, 'ids': [record['id'] for record in records],
                               'conditions': names, 'shape': list(shape),
                               'embeddings_sha256': file_hash(directory / 'embeddings.npy'),
                               'augmentation_sha256': file_hash(metadata_file), 'code_version': code_version(),
                               'device': str(device)})
    print(f'Кеш сохранён: {directory}')


def extract_split(config, split, resume=False, device_name=None):
    """Заблокировать выбранный split от параллельной записи и запустить извлечение."""
    if split not in {'train', 'validation', 'test'}:
        raise ValueError('Неизвестный split')
    directory = Path(config['paths']['embeddings'])
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f'.{split}.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'Другой процесс извлекает {split}') from error
        return _extract_split(config, split, resume, device_name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=str(ROOT / 'config.yaml'))
    parser.add_argument('--split', choices=['train', 'validation', 'test', 'all'], default='all')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--device', choices=['cpu', 'cuda', 'auto'])
    args = parser.parse_args()
    config = load_config(args.config)
    for split in (['train', 'validation', 'test'] if args.split == 'all' else [args.split]):
        extract_split(config, split, args.resume, args.device)
