"""Дополнить готовый x-vector эксперимент alpha 0.5 и 0.75 без повторного обучения."""

import argparse
import copy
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
from project import choose_device, code_version, digest, file_hash, read_json, write_json
from train import train_run

from extract import DIMENSION, MODEL_FILES, REPO_ID, XVectorStore
from run import experiment_config, write_comparison

CHECKPOINT_EXPERIMENT = 'xvector-alpha-v1'
RESULT_EXPERIMENT = 'xvector-alpha-full-v1'
FULL_ALPHAS = [0.25, 0.5, 0.75]


def cached_model():
    """Использовать закреплённые веса без обращения к сети и проверки TLS."""
    from huggingface_hub import snapshot_download

    metadata = read_json(ROOT / 'models' / 'model.json')
    if metadata['repo_id'] != REPO_ID:
        raise ValueError('Закреплена другая предобученная модель')
    snapshot = Path(snapshot_download(repo_id=REPO_ID, revision=metadata['revision'],
                                      cache_dir=ROOT / 'models' / 'hub',
                                      allow_patterns=list(MODEL_FILES), local_files_only=True))
    if snapshot.name != metadata['revision']:
        raise ValueError('Ревизия локальной модели не совпадает с закреплённой')
    for name in MODEL_FILES:
        if file_hash(snapshot / name) != metadata['files'][name]:
            raise ValueError(f'Файл модели изменился: {name}')
    return snapshot, metadata


def checked_checkpoint(config, experiment, name, seed, store):
    run = Path(config['paths']['checkpoints']) / experiment / f'{name}_seed{seed}'
    path = run / 'best.pt'
    if not path.is_file() or not (run / 'status.json').is_file():
        raise FileNotFoundError(f'Нет завершённого запуска: {run}')
    if read_json(run / 'status.json')['state'] != 'completed':
        raise ValueError(f'Запуск не завершён: {run}')
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if (read_json(run / 'config.json') != config or checkpoint['config'] != config
            or checkpoint['loss_name'] != name or checkpoint['seed'] != seed):
        raise ValueError(f'Checkpoint несовместим с конфигурацией: {run}')
    if (checkpoint['manifest'] != store.manifest['fingerprint']
            or checkpoint['extraction'] != store.metadata['signature']
            or checkpoint['code_version'] != code_version()):
        raise ValueError(f'Checkpoint относится к другой версии данных или кода: {run}')
    return path, checkpoint


def evaluate_full(old_config, full_config, model_metadata, device):
    test_store = XVectorStore(full_config, 'test', model_metadata)
    trials = test_store.manifest['trials']['test']
    run_specs = []
    hashes = {}
    for name in configurations(full_config):
        config = old_config if name in configurations(old_config) else full_config
        for seed in full_config['training']['seeds']:
            path, _ = checked_checkpoint(config, CHECKPOINT_EXPERIMENT, name, seed, test_store)
            run_specs.append((name, seed, path))
            hashes[f'{name}_seed{seed}'] = file_hash(path)
    signature = {'old_config': old_config, 'full_config': full_config,
                 'model': model_metadata, 'test_embeddings': test_store.fingerprint,
                 'manifest': test_store.manifest['fingerprint'], 'trials': digest(trials),
                 'checkpoints': hashes, 'mixed': True, 'code': code_version(),
                 'evaluation_code': file_hash(__file__)}
    directory = Path(full_config['paths']['results']) / RESULT_EXPERIMENT
    destination = directory / 'evaluation.json'
    if destination.exists():
        saved = read_json(destination)
        if saved['signature'] != signature:
            raise ValueError(f'Существующая полная оценка несовместима: {destination}')
        write_summary(full_config, saved, directory)
        print(f'Полная оценка уже готова: {destination}', flush=True)
        return
    batch_size = full_config['training']['validation_batch_size']
    results = {'baseline': evaluate_model(test_store, None, trials, device, batch_size, mixed=True)}
    for name, seed, path in run_specs:
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        model = EnhancementMLP(DIMENSION, **full_config['model']).to(device)
        model.load_state_dict(checkpoint['model'], strict=True)
        key = f'{name}_seed{seed}'
        results[key] = evaluate_model(test_store, model, trials, device, batch_size, mixed=True)
        print(f'Test оценён: {key}', flush=True)
    saved = {'signature': signature, 'results': results}
    write_json(destination, saved)
    write_summary(full_config, saved, directory)
    print(f'Полные результаты сохранены: {directory}', flush=True)


def run_full(config_path, device):
    snapshot, model_metadata = cached_model()
    old_config = experiment_config(config_path, model_metadata, snapshot)
    full_config = copy.deepcopy(old_config)
    full_config['loss']['alphas'] = FULL_ALPHAS
    train_store = XVectorStore(full_config, 'train', model_metadata)
    validation_store = XVectorStore(full_config, 'validation', model_metadata)
    for name in configurations(old_config):
        for seed in old_config['training']['seeds']:
            checked_checkpoint(old_config, CHECKPOINT_EXPERIMENT, name, seed, train_store)
    for name in ('alpha_0.5', 'alpha_0.75'):
        for seed in full_config['training']['seeds']:
            train_run(full_config, CHECKPOINT_EXPERIMENT, name, seed,
                      train_store, validation_store, resume=True)
    evaluate_full(old_config, full_config, model_metadata, device)
    write_comparison(full_config, RESULT_EXPERIMENT)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=str(PIPELINE / 'config.yaml'))
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='cuda')
    args = parser.parse_args()
    device = choose_device(args.device)
    lock_path = ROOT / f'.{CHECKPOINT_EXPERIMENT}.lock'
    with lock_path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('Другой x-vector запуск уже работает') from error
        run_full(args.config, device)


if __name__ == '__main__':
    main()
