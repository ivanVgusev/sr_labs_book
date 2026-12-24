"""Запуск экспериментов по модернизации vMF MLP."""

import argparse
import os
import signal
from contextlib import ExitStack
from pathlib import Path

import torch

from centroid import run_centroid
from common import PIPELINE, Heartbeat, Run, checked_name, locked, status
from project import choose_device, load_config
from shrink import run_shrink


def stop(signum, frame):
    raise KeyboardInterrupt('получен SIGTERM')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['shrink', 'centroid', 'all', 'status'])
    parser.add_argument('--config', type=Path, default=PIPELINE / 'config.yaml')
    parser.add_argument('--source-experiment', default='vox1-alpha-v1')
    parser.add_argument('--output-name', default='modernization-v1')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--heartbeat-seconds', type=int, default=30)
    parser.add_argument('--cpu-threads', type=int, default=2)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--samples-per-epoch', type=int, default=20000)
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    args = parser.parse_args()
    if args.heartbeat_seconds < 1 or args.cpu_threads < 1:
        parser.error('Интервал heartbeat и число CPU потоков должны быть положительными')
    if args.epochs < 1 or args.samples_per_epoch < 1 or not 0 < args.learning_rate < float('inf'):
        parser.error('Число эпох, размер выборки и скорость обучения должны быть положительными')
    return args


def run_stage(run, name, action, lock_name):
    directory = run.results / name
    with ExitStack() as stack:
        stack.enter_context(locked(run.results, lock_name))
        if lock_name == 'training' and run.checkpoints != run.results:
            stack.enter_context(locked(run.checkpoints, lock_name))
        beat = stack.enter_context(Heartbeat(directory / 'heartbeat.json', run.args.heartbeat_seconds))
        action(run, directory, beat)


def execute(args):
    checked_name(args.output_name)
    checked_name(args.source_experiment)
    if args.output_name == args.source_experiment:
        raise ValueError('Для новых результатов нужно отдельное имя --output-name')
    config = load_config(args.config)
    if args.stage == 'status':
        status(Path(config['paths']['results']) / args.output_name)
        return
    if args.seeds and (len(set(args.seeds)) != len(args.seeds)
                      or not set(args.seeds).issubset(config['training']['seeds'])):
        raise ValueError('Укажите разные seed из конфигурации исходного эксперимента')
    if not config['resnet']['source_training_verified']:
        raise ValueError('Перед Test требуется подтверждение происхождения лабораторных весов')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(args.cpu_threads)
    if args.stage in {'shrink', 'all'}:
        device_name = 'cpu' if args.device == 'auto' else args.device
        run_stage(Run(config, args, choose_device(device_name)), 'shrink', run_shrink, 'shrink')
    if args.stage in {'centroid', 'all'}:
        run_stage(Run(config, args, choose_device(args.device)), 'centroid', run_centroid, 'training')


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, stop)
    try:
        execute(parse_args())
    except KeyboardInterrupt:
        raise SystemExit('Прогон прерван. Повторите ту же команду для продолжения.') from None
