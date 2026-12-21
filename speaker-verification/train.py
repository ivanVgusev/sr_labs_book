"""Этап 3: обучить MLP восстанавливать clean-эмбеддинг из degraded-эмбеддинга.

Один train_run соответствует одной паре loss/seed. Точка входа последовательно
перебирает всю серию; Validation выбирает лучший checkpoint, Test не читается.
"""

import argparse
import fcntl
import os
import platform
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import EmbeddingPairs, EmbeddingStore
from evaluate import evaluate_model
from losses import compute_loss, configurations
from model import EnhancementMLP
from project import ROOT, choose_device, code_version, load_config, read_json, require_space, seed_everything, write_json


def save_checkpoint(path, checkpoint):
    """Заменить checkpoint атомарно: сбой записи не должен повредить старый файл."""
    temporary = path.with_suffix('.tmp')
    torch.save(checkpoint, temporary)
    with temporary.open('rb') as stream:
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def validate_resume(checkpoint, config, data_signature, extraction):
    """Проверять совместимость и для продолжаемых, и для уже завершённых запусков."""
    if (checkpoint['config'] != config or checkpoint['data'] != data_signature
            or checkpoint['code_version'] != code_version() or checkpoint['extraction'] != extraction):
        raise ValueError('Невозможно возобновить: изменились код, данные или конфигурация')


def train_run(config, experiment, loss_name, seed, train_store, validation_store, resume=False):
    """Обучить одну MLP; resume восстанавливает последнюю завершённую эпоху."""
    if Path(experiment).name != experiment or not experiment or experiment in {'.', '..'}:
        raise ValueError('experiment должен быть именем каталога')
    if loss_name not in configurations(config) or seed not in config['training']['seeds']:
        raise ValueError('Loss/seed отсутствуют в конфигурации')
    if train_store.metadata['signature'] != validation_store.metadata['signature']:
        raise ValueError('Train/Validation получены разными extraction-конфигурациями')
    data_signature = {'train': train_store.fingerprint, 'validation': validation_store.fingerprint}
    run = Path(config['paths']['checkpoints']) / experiment / f'{loss_name}_seed{seed}'
    if run.exists() and not resume:
        raise FileExistsError(f'Запуск уже существует: {run}; используйте --resume или новый experiment')
    run.mkdir(parents=True, exist_ok=True)
    with (run / 'run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'Другой процесс уже использует запуск: {run}') from error
        config_path = run / 'config.json'
        if config_path.exists():
            if read_json(config_path) != config:
                raise ValueError(f'Конфигурация запуска отличается: {run}')
        else:
            write_json(config_path, config)
        status_path = run / 'status.json'
        if resume and status_path.exists() and read_json(status_path)['state'] == 'completed':
            checkpoint = torch.load(run / 'last.pt', map_location='cpu', weights_only=True)
            validate_resume(checkpoint, config, data_signature, train_store.metadata['signature'])
            if not (run / 'best.pt').is_file():
                raise FileNotFoundError(f'Нет best.pt завершённого запуска: {run}')
            print(f'Завершённый запуск пропущен: {run.name}')
            return
        seed_everything(seed)
        device = choose_device(config['training']['device'])
        model = EnhancementMLP(config['resnet']['dimension'], **config['model']).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config['training']['learning_rate'], weight_decay=config['training']['weight_decay'])
        history, best_eer, best_epoch, stale, first_epoch = [], float('inf'), -1, 0, 0
        best_model = None
        last_path = run / 'last.pt'
        # Resume допустим только при тех же коде, данных и конфигурации.
        # Восстанавливаем также optimizer и счётчик early stopping, а не только веса MLP.
        if resume and last_path.exists():
            checkpoint = torch.load(last_path, map_location='cpu', weights_only=True)
            validate_resume(checkpoint, config, data_signature, train_store.metadata['signature'])
            model.load_state_dict(checkpoint['model'], strict=True)
            optimizer.load_state_dict(checkpoint['optimizer'])
            history = checkpoint['history']
            best_eer, best_epoch, stale = checkpoint['best_eer'], checkpoint['best_epoch'], checkpoint['stale']
            first_epoch = checkpoint['epoch'] + 1
            best_model = checkpoint['best_model']
            recovered_best = dict(checkpoint, model=best_model, epoch=best_epoch)
            save_checkpoint(run / 'best.pt', recovered_best)
        elif resume and (run / 'best.pt').exists():
            raise ValueError('Есть best.pt без last.pt; требуется проверка целостности запуска')
        dataset = EmbeddingPairs(train_store)
        validation_conditions = [f'noise_{snr:g}' for snr in config['augmentation']['snr_db']]
        write_json(run / 'environment.json', {'python': platform.python_version(), 'torch': torch.__version__,
                   'cuda': torch.version.cuda, 'device': str(device),
                   'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None}, replace=resume)
        write_json(status_path, {'state': 'running'}, replace=resume)
        try:
            for epoch in range(first_epoch, config['training']['epochs']):
                if stale >= config['training']['patience']:
                    break
                # Seed зависит от номера эпохи, поэтому её повтор после сбоя воспроизводим.
                generator = torch.Generator().manual_seed(seed + epoch)
                loader = DataLoader(dataset, batch_size=config['training']['batch_size'], shuffle=True,
                                    num_workers=config['training']['workers'], generator=generator,
                                    pin_memory=device.type == 'cuda')
                model.train()
                total_loss = 0.
                for noisy, clean in loader:
                    noisy, clean = noisy.to(device), clean.to(device)
                    optimizer.zero_grad(set_to_none=True)
                    loss = compute_loss(model(noisy), clean, loss_name, config['loss']['epsilon'])
                    if not torch.isfinite(loss):
                        raise ValueError('Неконечная training loss')
                    loss.backward()
                    if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all() for parameter in model.parameters()):
                        raise ValueError('NaN/Inf в градиентах')
                    optimizer.step()
                    total_loss += loss.item() * len(noisy)
                validation = evaluate_model(validation_store, model, validation_store.manifest['trials']['validation'],
                                            device, config['training']['validation_batch_size'])
                # Лучшую модель выбираем по среднему EER noise-only SNR на Validation.
                # Отрицательный log-loss допустим; критерием остановки служит EER, не loss.
                validation_eer = float(np.mean([validation[name]['eer'] for name in validation_conditions]))
                with torch.inference_mode():
                    validation_loss = 0.
                    validation_pairs = EmbeddingPairs(validation_store)
                    for noisy, clean in DataLoader(validation_pairs, batch_size=config['training']['batch_size']):
                        validation_loss += compute_loss(model(noisy.to(device)), clean.to(device), loss_name,
                                                        config['loss']['epsilon']).item() * len(noisy)
                improved = validation_eer < best_eer
                if improved:
                    best_eer, best_epoch, stale = validation_eer, epoch, 0
                    best_model = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                else:
                    stale += 1
                history.append({'epoch': epoch, 'train_loss': total_loss / len(dataset),
                                'validation_loss': validation_loss / len(validation_pairs),
                                'validation_eer': validation_eer,
                                'conditions': {name: metrics['eer'] for name, metrics in validation.items()}})
                checkpoint = {'model': model.state_dict(), 'best_model': best_model, 'optimizer': optimizer.state_dict(), 'config': config,
                              'seed': seed, 'loss_name': loss_name, 'epoch': epoch, 'best_epoch': best_epoch,
                              'best_eer': best_eer, 'stale': stale, 'history': history, 'data': data_signature,
                              'manifest': train_store.manifest['fingerprint'], 'extraction': train_store.metadata['signature'],
                              'code_version': code_version()}
                require_space(run, 150 * 1024 * 1024)
                # last.pt нужен для продолжения, best.pt для финальной оценки.
                save_checkpoint(last_path, checkpoint)
                if improved:
                    save_checkpoint(run / 'best.pt', checkpoint)
                write_json(run / 'history.json', history, replace=epoch > 0 or resume)
                print(f'{run.name}: epoch={epoch + 1}, loss={history[-1]["train_loss"]:.6g}, val_EER={validation_eer * 100:.3f}%')
        except (KeyboardInterrupt, RuntimeError, MemoryError, OSError, ValueError) as error:
            write_json(status_path, {'state': 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                                    'message': str(error), 'last_completed_epoch': history[-1]['epoch'] if history else -1}, replace=True)
            print(f'Запуск остановлен. Сохранённые checkpoint остаются в {run}; продолжение через --resume')
            raise
        write_json(status_path, {'state': 'completed', 'best_epoch': best_epoch, 'best_eer': best_eer}, replace=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=str(ROOT / 'config.yaml'))
    parser.add_argument('--experiment', required=True)
    parser.add_argument('--loss', default='all')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    config = load_config(args.config)
    train_store, validation_store = EmbeddingStore(config, 'train'), EmbeddingStore(config, 'validation')
    for name in (configurations(config) if args.loss == 'all' else [args.loss]):
        for seed in (config['training']['seeds'] if args.seed is None else [args.seed]):
            train_run(config, args.experiment, name, seed, train_store, validation_store, args.resume)
