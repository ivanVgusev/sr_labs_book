"""Запуск экспериментов по модернизации vMF MLP."""

import argparse
import csv
import os
import signal
import sys
from contextlib import ExitStack
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modernization.aam import run_aam
from modernization.centroid import run_centroid
from modernization.common import PIPELINE, Heartbeat, Run, atomic_csv, checked_name, locked, status
from project import choose_device, load_config
from modernization.shrink import run_shrink


def stop(signum, frame):
    raise KeyboardInterrupt('получен SIGTERM')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['shrink', 'centroid', 'aam', 'all', 'status'])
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
    parser.add_argument('--aam-weight', type=float, default=0.1)
    args = parser.parse_args()
    if args.heartbeat_seconds < 1 or args.cpu_threads < 1:
        parser.error('Интервал heartbeat и число CPU потоков должны быть положительными')
    if args.epochs < 1 or args.samples_per_epoch < 1 or not 0 < args.learning_rate < float('inf'):
        parser.error('Число эпох, размер выборки и скорость обучения должны быть положительными')
    if not 0 < args.aam_weight < float('inf'):
        parser.error('Вес AAM-Softmax должен быть конечным и положительным')
    return args


def run_stage(run, name, action):
    directory = run.results / name
    with Heartbeat(directory / 'heartbeat.json', run.args.heartbeat_seconds) as beat:
        action(run, directory, beat)


def compare(run):
    with Heartbeat(run.results / 'comparison' / 'heartbeat.json', run.args.heartbeat_seconds) as beat:
        beat.update('Сборка comparison.csv')
        with locked(run.results, 'comparison'):
            rows = []
            for name in ('shrink', 'centroid', 'aam'):
                with (run.results / name / 'summary.csv').open(encoding='utf-8', newline='') as stream:
                    rows.extend({'experiment': name, **row} for row in csv.DictReader(stream))
            destination = run.results / 'comparison.csv'
            atomic_csv(destination, rows)
            print(f'Общее сравнение: {destination}', flush=True)


def execute(args):
    checked_name(args.output_name)
    checked_name(args.source_experiment)
    if args.output_name == args.source_experiment:
        raise ValueError('Для новых результатов нужно отдельное имя --output-name')
    config = load_config(args.config)
    results = Path(config['paths']['results']) / args.output_name
    if args.stage == 'status':
        status(results)
        return
    if args.seeds and (len(set(args.seeds)) != len(args.seeds)
                      or not set(args.seeds).issubset(config['training']['seeds'])):
        raise ValueError('Укажите разные seed из конфигурации исходного эксперимента')
    if not config['resnet']['source_training_verified']:
        raise ValueError('Перед Test требуется подтверждение происхождения лабораторных весов')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(args.cpu_threads)
    needs_shrink = args.stage in {'shrink', 'all'}
    needs_training = args.stage in {'centroid', 'aam', 'all'}
    # all удерживает блокировки входных таблиц до публикации сравнения.
    with ExitStack() as stack:
        if needs_shrink:
            stack.enter_context(locked(results, 'shrink'))
        if needs_training:
            stack.enter_context(locked(results, 'training'))
            run = Run(config, args, choose_device(args.device))
            if run.checkpoints != results:
                stack.enter_context(locked(run.checkpoints, 'training'))
        if needs_shrink:
            device_name = 'cpu' if args.device == 'auto' else args.device
            run_stage(Run(config, args, choose_device(device_name)), 'shrink', run_shrink)
        if args.stage in {'centroid', 'all'}:
            run_stage(run, 'centroid', run_centroid)
        if args.stage in {'aam', 'all'}:
            run_stage(run, 'aam', run_aam)
        if args.stage == 'all':
            compare(run)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, stop)
    try:
        execute(parse_args())
    except KeyboardInterrupt:
        print('Прогон прерван. Повторите ту же команду для продолжения.', file=sys.stderr)
        raise SystemExit(130) from None
