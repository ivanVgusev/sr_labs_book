"""Общие правила pipeline: конфигурация, воспроизводимость и целостность файлов.

Пути разрешаются относительно YAML. Хеши связывают код, данные и артефакты,
чтобы повторный запуск не смешивал результаты разных конфигураций.
"""

import hashlib
import importlib.util
import json
import math
import os
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def read_json(path):
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream)


def write_json(path, value, replace=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace:
        raise FileExistsError(f'Артефакт уже существует: {path}')
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def load_config(path=ROOT / 'config.yaml'):
    """Разрешить пути из YAML/common и отклонить параметры вне принятого протокола."""
    path = Path(path).resolve()
    with path.open(encoding='utf-8') as stream:
        config = yaml.safe_load(stream)
    required = {'paths', 'protocol', 'augmentation', 'resnet', 'model', 'loss', 'training'}
    if not isinstance(config, dict) or not required.issubset(config):
        raise ValueError(f'Отсутствуют обязательные разделы конфигурации: {required}')
    for key, value in config['paths'].items():
        if value.startswith('common:'):
            specification = importlib.util.spec_from_file_location('voxceleb_paths', ROOT.parent / 'common' / 'voxceleb_paths.py')
            module = importlib.util.module_from_spec(specification)
            specification.loader.exec_module(module)
            value = str(getattr(module, value.split(':', 1)[1]))
        config['paths'][key] = str((path.parent / value).resolve())
    if config['resnet']['dimension'] != 512:
        raise ValueError('Выбранные лабораторные веса рассчитаны на 512 признаков')
    if config['protocol']['sample_rate'] != 16000 or config['resnet']['n_mels'] != 64 or config['resnet']['encoder'] != 'ASP':
        raise ValueError('Выбранная ResNet требует 16 kHz, 64 mel-полосы и ASP')
    if not 0 < config['protocol']['validation_fraction'] < 1:
        raise ValueError('validation_fraction должна лежать между 0 и 1')
    if len(set(config['training']['seeds'])) < 3:
        raise ValueError('Требуется минимум три разных training seeds')
    if len(set(config['training']['seeds'])) != len(config['training']['seeds']):
        raise ValueError('Training seeds не должны повторяться')
    if any(not isinstance(seed, int) or not 0 <= seed < 2**32 for seed in config['training']['seeds']):
        raise ValueError('Seeds должны быть целыми числами в [0, 2**32)')
    snrs = config['augmentation']['snr_db']
    if not snrs or len(set(snrs)) != len(snrs) or not all(math.isfinite(value) for value in snrs):
        raise ValueError('Требуются различные конечные SNR')
    if len(set(conditions(config))) != len(conditions(config)):
        raise ValueError('Значения SNR образуют одинаковые имена условий; увеличьте различие значений')
    if not math.isfinite(config['training']['learning_rate']) or config['training']['learning_rate'] <= 0:
        raise ValueError('learning_rate должен быть конечным и положительным')
    if not math.isfinite(config['loss']['epsilon']) or config['loss']['epsilon'] <= 0 or any(not math.isfinite(a) or a <= 0 for a in config['loss']['alphas']):
        raise ValueError('Некорректные epsilon или alpha')
    alpha_names = [f'alpha_{alpha:g}' for alpha in config['loss']['alphas']]
    if len(set(alpha_names)) != len(alpha_names):
        raise ValueError('Значения alpha образуют одинаковые имена запусков')
    fractions = config['augmentation']['resource_fractions']
    if len(fractions) != 3 or min(fractions) <= 0 or not np.isclose(sum(fractions), 1):
        raise ValueError('Требуются три положительные доли ресурсов с суммой 1')
    for name in ['batch_size', 'epochs', 'patience', 'validation_batch_size']:
        if config['training'][name] < 1:
            raise ValueError(f'{name} должен быть положительным')
    return config


def code_version():
    """Хешировать Python-файлы целиком: комментарии тоже меняют версию артефактов."""
    return digest({path.name: file_hash(path) for path in sorted(ROOT.glob('*.py'))})


def choose_device(name):
    if name not in {'auto', 'cpu', 'cuda'}:
        raise ValueError('device: допустимы auto, cpu, cuda')
    if name == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA недоступна; проверьте сборку PyTorch и драйвер')
    return torch.device('cuda' if name != 'cpu' and torch.cuda.is_available() else 'cpu')


def seed_everything(seed):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def require_space(directory, needed):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(directory).free
    if free < needed:
        raise OSError(f'Недостаточно места в {directory}: нужно {needed}, доступно {free} байт')


def conditions(config):
    """Задать единый порядок clean/degraded условий для кеша, обучения и оценки."""
    names = ['clean'] + [f'noise_{snr:g}' for snr in config['augmentation']['snr_db']]
    if config['augmentation']['reverb']:
        names.append('reverb')
        if config['augmentation']['combined_reverb_noise']:
            names += [f'reverb_noise_{snr:g}' for snr in config['augmentation']['snr_db']]
    return names
