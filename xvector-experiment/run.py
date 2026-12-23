"""Один запуск полного x-vector эксперимента с безопасным повтором после сбоя."""

import argparse
import fcntl
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
PIPELINE = ROOT.parent / 'speaker-verification'
sys.path.insert(0, str(PIPELINE))

from evaluate import evaluate_model, write_summary
from losses import configurations
from model import EnhancementMLP
from project import choose_device, code_version, digest, file_hash, load_config, read_json, write_json
from train import train_run

from extract import DIMENSION, XVectorStore, extract_split, prepare_model


def experiment_config(config_path, model_metadata, snapshot):
    config = load_config(config_path)
    if config['protocol']['sample_rate'] != 16000 or config['resnet']['dimension'] != DIMENSION:
        raise ValueError('x-vector требует 16 kHz и 512-мерные эмбеддинги')
    preparation_paths = dict(config['paths'])
    config['paths']['embeddings'] = str(ROOT / 'cache')
    config['paths']['checkpoints'] = str(ROOT / 'checkpoints')
    config['paths']['results'] = str(ROOT / 'results')
    config['paths']['weights'] = str(snapshot / 'embedding_model.ckpt')
    config['resnet']['backend'] = 'speechbrain_xvector'
    config['loss']['alphas'] = [0.25]
    config['xvector'] = {'model': model_metadata, 'preparation_paths': preparation_paths,
                         'run_sha256': file_hash(__file__),
                         'extract_sha256': file_hash(ROOT / 'extract.py')}
    return config


def evaluate(config, experiment, model_metadata, device):
    test_store = XVectorStore(config, 'test', model_metadata)
    trials = test_store.manifest['trials']['test']
    expected_runs = [(name, seed) for name in configurations(config) for seed in config['training']['seeds']]
    checkpoints = {}
    for name, seed in expected_runs:
        run = Path(config['paths']['checkpoints']) / experiment / f'{name}_seed{seed}'
        path = run / 'best.pt'
        if not path.is_file() or not (run / 'status.json').is_file():
            raise FileNotFoundError(f'Нет завершённого запуска: {run}')
        if read_json(run / 'status.json')['state'] != 'completed':
            raise ValueError(f'Запуск не завершён: {run}')
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if checkpoint['config'] != config or checkpoint['loss_name'] != name or checkpoint['seed'] != seed:
            raise ValueError(f'Checkpoint несовместим с конфигурацией: {run}')
        if checkpoint['manifest'] != test_store.manifest['fingerprint'] or checkpoint['code_version'] != code_version():
            raise ValueError(f'Checkpoint относится к другой версии данных или кода: {run}')
        if checkpoint['extraction'] != test_store.metadata['signature']:
            raise ValueError(f'Checkpoint относится к другому извлечению эмбеддингов: {run}')
        checkpoints[f'{name}_seed{seed}'] = file_hash(path)
    signature = {'config': config, 'experiment': experiment, 'test_embeddings': test_store.fingerprint,
                 'manifest': test_store.manifest['fingerprint'], 'trials': digest(trials),
                 'checkpoints': checkpoints, 'mixed': True, 'code': code_version()}
    directory = Path(config['paths']['results']) / experiment
    destination = directory / 'evaluation.json'
    if destination.exists():
        saved = read_json(destination)
        if saved['signature'] != signature:
            raise ValueError(f'Существующая оценка несовместима: {destination}')
        write_summary(config, saved, directory)
        print(f'Оценка уже готова: {destination}', flush=True)
        return
    batch_size = config['training']['validation_batch_size']
    results = {'baseline': evaluate_model(test_store, None, trials, device, batch_size, mixed=True)}
    for name, seed in expected_runs:
        run_name = f'{name}_seed{seed}'
        path = Path(config['paths']['checkpoints']) / experiment / run_name / 'best.pt'
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        model = EnhancementMLP(DIMENSION, **config['model']).to(device)
        model.load_state_dict(checkpoint['model'], strict=True)
        results[run_name] = evaluate_model(test_store, model, trials, device, batch_size, mixed=True)
        print(f'Test оценён: {run_name}', flush=True)
    saved = {'signature': signature, 'results': results}
    write_json(destination, saved)
    write_summary(config, saved, directory)
    print(f'Результаты сохранены: {directory}', flush=True)


def write_comparison(config, experiment):
    import pandas as pd

    directory = Path(config['paths']['results']) / experiment
    xvector_summary = directory / 'summary.csv'
    strong_summary = PIPELINE / 'results' / 'vox1-alpha-v1' / 'summary.csv'
    if not strong_summary.is_file():
        print(f'Сводка ResNet не найдена: {strong_summary}', flush=True)
        return
    tables = []
    for backbone, path in [('resnet_se34v2', strong_summary), ('xvector', xvector_summary)]:
        table = pd.read_csv(path)
        table.insert(0, 'backbone', backbone)
        tables.append(table)
    combined = pd.concat(tables, ignore_index=True)
    destination = directory / 'comparison.csv'
    content = combined.to_csv(index=False)
    if destination.exists() and destination.read_text() != content:
        raise ValueError(f'Существующее сравнение отличается: {destination}')
    if not destination.exists():
        temporary = destination.with_suffix('.tmp')
        temporary.write_text(content)
        os.replace(temporary, destination)
    columns = ['backbone', 'model', 'clean_mean_percent', 'noise_5_mean_percent', 'noise_0_mean_percent']
    print(combined[columns].to_string(index=False), flush=True)
    print(f'Сравнение сохранено: {destination}', flush=True)


def run_all(config, experiment, snapshot, model_metadata, device):
    for split in ('train', 'validation'):
        extract_split(config, split, snapshot, model_metadata, device)
    train_store = XVectorStore(config, 'train', model_metadata)
    validation_store = XVectorStore(config, 'validation', model_metadata)
    for name in configurations(config):
        for seed in config['training']['seeds']:
            train_run(config, experiment, name, seed, train_store, validation_store, resume=True)
    extract_split(config, 'test', snapshot, model_metadata, device)
    evaluate(config, experiment, model_metadata, device)
    write_comparison(config, experiment)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=str(PIPELINE / 'config.yaml'))
    parser.add_argument('--experiment', default='xvector-alpha-v1')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='cuda')
    args = parser.parse_args()
    if Path(args.experiment).name != args.experiment or args.experiment in {'', '.', '..'}:
        parser.error('experiment должен быть именем каталога')
    device = choose_device(args.device)
    snapshot, model_metadata = prepare_model()
    config = experiment_config(args.config, model_metadata, snapshot)
    print(f'Эксперимент: {args.experiment}; модель: {model_metadata["revision"]}; устройство: {device}', flush=True)
    lock_path = ROOT / f'.{args.experiment}.lock'
    with lock_path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'Эксперимент уже запущен: {args.experiment}') from error
        run_all(config, args.experiment, snapshot, model_metadata, device)


if __name__ == '__main__':
    main()
