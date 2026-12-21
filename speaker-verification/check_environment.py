"""Предварительная проверка сервера перед подготовкой реальных данных.

Проверяет устройство и настоящий forward ResNet, показывает наличие путей.
Полную проверку содержимого корпусов выполняет make_splits.py, не этот скрипт.
"""

import argparse
import os
import platform
import shutil
from pathlib import Path

import torch
import torchaudio

from extract_embeddings import load_resnet
from project import ROOT, choose_device, load_config, seed_everything


def check_environment(config, device_name=None):
    """Проверить выполнение на устройстве; наличие каталога ещё не означает валидность WAV."""
    seed_everything(config['protocol']['split_seed'])
    device = choose_device(device_name or config['training']['device'])
    print(f'Python {platform.python_version()}, PyTorch {torch.__version__}, torchaudio {torchaudio.__version__}')
    print(f'Device: {device}; CUDA runtime: {torch.version.cuda}')
    print(f'RAM total: {os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30:.2f} GiB')
    if device.type == 'cuda':
        properties = torch.cuda.get_device_properties(device)
        print(f'GPU: {properties.name}; VRAM: {properties.total_memory / 2**30:.2f} GiB')
        free, total = torch.cuda.mem_get_info(device)
        print(f'VRAM free: {free / 2**30:.2f} / {total / 2**30:.2f} GiB')
        print(f'Compute capability: {properties.major}.{properties.minor}; build architectures: {torch.cuda.get_arch_list()}')
        # Реальное вычисление обнаруживает несовместимую с Pascal CUDA-сборку
        matrix = torch.ones(32, 32, device=device)
        torch.mm(matrix, matrix).sum().item()
    model = load_resnet(config, device)
    with torch.inference_mode():
        output = model(torch.zeros(1, 32240, device=device))
    if output.shape != (1, 512) or not torch.isfinite(output).all():
        raise ValueError('ResNet не прошла проверку forward')
    print('ResNet: strict load и forward успешны')
    for key in ['dev', 'test', 'trials', 'musan', 'rir']:
        print(f'{key}: {config["paths"][key]}, exists={Path(config["paths"][key]).exists()}')
    print(f'Свободно на диске: {shutil.disk_usage(ROOT).free / 2**30:.2f} GiB')
    print('До полного запуска проверьте RAM и место для распакованного корпуса; batch size не изменяется автоматически')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=str(ROOT / 'config.yaml'))
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'])
    args = parser.parse_args()
    check_environment(load_config(args.config), args.device)
