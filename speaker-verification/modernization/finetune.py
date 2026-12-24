"""Короткое дообучение из готового vMF checkpoint с контролем на том же бюджете."""

import numpy as np
import torch
from torch import nn

from modernization.common import (HERE, Trials, cached_value, embed, ensure_compatible_caches, file_hash,
                    report, runtime_signature, store_signature, test_metrics)
from losses import vmf_pl_loss
from project import require_space, seed_everything
from train import save_checkpoint


class TrainingData:
    def __init__(self, store):
        records = store.manifest['records']['train']
        if store.ids != [record['id'] for record in records]:
            raise ValueError('Порядок записей Train отличается от manifest')
        speakers = sorted({record['speaker'] for record in records})
        numbers = {speaker: index for index, speaker in enumerate(speakers)}
        self.speakers = speakers
        self.labels = np.array([numbers[record['speaker']] for record in records], dtype=np.int64)
        self.clean = store.condition('clean')
        self.embeddings = store.embeddings
        self.degraded = [index for index, name in enumerate(store.conditions) if name != 'clean']
        if not self.degraded:
            raise ValueError('В Train отсутствуют искажённые эмбеддинги')

    def batches(self, seed, epoch, samples, batch_size):
        generator = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
        rows = generator.choice(len(self.labels), size=min(samples, len(self.labels)), replace=False)
        views = generator.choice(self.degraded, size=len(rows))
        for start in range(0, len(rows), batch_size):
            batch = slice(start, start + batch_size)
            yield rows[batch], views[batch]


class Reconstruction(nn.Module):
    """Контрольная функция потерь из статьи."""

    def __init__(self, epsilon):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, model, noisy, clean, rows, labels):
        return vmf_pl_loss(model(noisy), clean, self.epsilon)


def configure_model(model):
    """Обучать последнюю проекцию MLP, сохраняя исходные признаки остальных слоёв."""
    model.requires_grad_(False)
    model.blocks[-1].layers[-1].requires_grad_(True)


def training_epoch(run, data, model, objective, optimizer, seed, epoch, role, beat):
    model.train()
    objective.train()
    samples = min(run.args.samples_per_epoch, len(data.labels))
    batch_size = run.config['training']['batch_size']
    total = 0.0
    progress = 0
    for step, (rows, views) in enumerate(data.batches(seed, epoch, samples, batch_size), start=1):
        noisy = torch.from_numpy(data.embeddings[rows, views]).to(run.device)
        clean = torch.from_numpy(data.clean[rows]).to(run.device)
        labels = torch.from_numpy(data.labels[rows]).to(run.device)
        optimizer.zero_grad(set_to_none=True)
        loss = objective(model, noisy, clean, rows, labels)
        if not torch.isfinite(loss):
            raise ValueError(f'Неконечный loss: {role}, seed {seed}, эпоха {epoch}, шаг {step}')
        loss.backward()
        gradients = [p.grad for group in optimizer.param_groups for p in group['params'] if p.grad is not None]
        if not gradients or not torch.stack([torch.isfinite(grad).all() for grad in gradients]).all():
            raise ValueError(f'Некорректный градиент: {role}, seed {seed}, эпоха {epoch}, шаг {step}')
        optimizer.step()
        total += loss.item() * len(rows)
        progress += len(rows)
        if step == 1 or step % 20 == 0:
            beat.update(f'{role} / seed {seed} / эпоха {epoch} / Train {progress}/{samples}', announce=False)
    return total / samples


def fit(run, data, train, validation, seed, role, create_objective, method_signature, beat):
    path = run.checkpoints / role / f'seed{seed}' / 'state.pt'
    beat.update(f'{role} / seed {seed} / проверка checkpoint')
    seed_everything(seed)
    model = run.source_model(seed, validation, train)
    signature = {
        'method': method_signature, 'role': role, 'seed': seed, 'source': run.source_info[seed],
        'train': store_signature(train, 'train'), 'validation': store_signature(validation, 'validation'),
        'code': file_hash(__file__), 'common': file_hash(HERE / 'common.py'),
        'runtime': runtime_signature(run.device), 'cpu_threads': run.args.cpu_threads,
        'epochs': run.args.epochs, 'samples_per_epoch': run.args.samples_per_epoch,
        'batch_size': run.config['training']['batch_size'], 'validation_batch_size': run.batch,
        'learning_rate': run.args.learning_rate, 'weight_decay': run.config['training']['weight_decay'],
        'epsilon': run.config['loss']['epsilon'],
    }
    state = torch.load(path, weights_only=True, map_location='cpu') if path.exists() else None
    if state is not None:
        if state['signature'] != signature:
            raise ValueError(f'Checkpoint несовместим: {path}. Задайте другое --output-name.')
        if state['epoch'] == run.args.epochs:
            print(f'Готовый checkpoint: {role}, seed {seed}', flush=True)
            return path

    configure_model(model)
    objective = create_objective().to(run.device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad] + list(objective.parameters()),
        lr=run.args.learning_rate, weight_decay=run.config['training']['weight_decay'],
    )
    trials = Trials(validation, 'validation')
    clean_validation = validation.condition('clean')

    def clean_eer():
        corrected = embed(run, model, clean_validation)
        return trials.eer(corrected, corrected)

    def commit(epoch, history, best_epoch, best_eer, best_model):
        save_checkpoint(path, {'signature': signature, 'epoch': epoch, 'history': history,
                               'model': model.state_dict(), 'objective': objective.state_dict(),
                               'optimizer': optimizer.state_dict(), 'best_epoch': best_epoch,
                               'best_eer_percent': best_eer, 'best_model': best_model})

    def snapshot():
        return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if state is not None:
        model.load_state_dict(state['model'], strict=True)
        objective.load_state_dict(state['objective'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        start = state['epoch']
        history = state['history']
        best_epoch, best_eer, best_model = state['best_epoch'], state['best_eer_percent'], state['best_model']
        beat.update(f'{role} / seed {seed} / возобновление после эпохи {start}')
    else:
        require_space(path.parent, 64 * 1024 * 1024)
        start = best_epoch = 0
        best_eer = clean_eer()
        best_model = snapshot()
        history = [{'epoch': 0, 'validation_clean_eer_percent': best_eer}]
        commit(0, history, best_epoch, best_eer, best_model)

    for epoch in range(start + 1, run.args.epochs + 1):
        seed_everything((seed + epoch) % 2**32)
        beat.update(f'{role} / seed {seed} / эпоха {epoch}/{run.args.epochs} / Train')
        loss = training_epoch(run, data, model, objective, optimizer, seed, epoch, role, beat)
        beat.update(f'{role} / seed {seed} / эпоха {epoch}/{run.args.epochs} / Validation')
        eer = clean_eer()
        if eer < best_eer:
            best_epoch, best_eer, best_model = epoch, eer, snapshot()
        history.append({'epoch': epoch, 'loss': loss, 'validation_clean_eer_percent': eer})
        commit(epoch, history, best_epoch, best_eer, best_model)
        print(f'{role}, seed {seed}, эпоха {epoch}: loss={loss:.5f}, '
              f'Validation clean EER={eer:.4f}%, лучший checkpoint на эпохе {best_epoch}', flush=True)
    return path


def run_finetune(run, directory, beat, method, make_variant, method_signature):
    train = run.store('train', beat)
    validation = run.store('validation', beat)
    ensure_compatible_caches(train, validation)
    data = TrainingData(train)
    checkpoints = {'vmf_control': {}, method: {}}
    for seed in run.seeds:
        checkpoints['vmf_control'][seed] = fit(
            run, data, train, validation, seed, 'vmf_control',
            lambda: Reconstruction(run.config['loss']['epsilon']), {'loss': 'vmf'}, beat)
        checkpoints[method][seed] = fit(
            run, data, train, validation, seed, method, lambda: make_variant(data), method_signature, beat)

    test = run.store('test', beat)
    ensure_compatible_caches(validation, test)
    signature = {'test': store_signature(test, 'test'), 'code': file_hash(__file__),
                 'common': file_hash(HERE / 'common.py'), 'runtime': runtime_signature(run.device),
                 'batch_size': run.batch}
    beat.update('Test / лабораторная база')
    baseline = cached_value(directory / 'test_baseline.json', signature,
                            lambda: test_metrics(run, test, lambda x: x, beat, 'baseline'))
    results = {'baseline': {None: baseline}, 'vmf_initial': {},
               'vmf_control': {}, method: {}}
    for seed in run.seeds:
        beat.update(f'Test / исходный vMF / seed {seed}')
        source = run.source_model(seed, validation, train)
        source_checksum = run.source_info[seed]
        results['vmf_initial'][seed] = cached_value(
            directory / f'test_vmf_initial_seed{seed}.json', dict(signature, checkpoint=source_checksum),
            lambda: test_metrics(run, test, lambda x: embed(run, source, x), beat, 'vmf_initial'))
        for role, by_seed in checkpoints.items():
            path = by_seed[seed]
            beat.update(f'Test / {role} / seed {seed}')
            checksum = file_hash(path)

            def measure():
                state = torch.load(path, weights_only=True, map_location='cpu')
                model = run.model(state['best_model'])
                return test_metrics(run, test, lambda x: embed(run, model, x), beat, role)

            results[role][seed] = cached_value(
                directory / f'test_{role}_seed{seed}.json', dict(signature, checkpoint=checksum), measure)
    report(directory, results, reference='vmf_control')
