"""Этап 4: сравнить исходную ResNet и обученные MLP на официальных Test trials.

Trial задаёт пару записей и метку диктора. Cosine scores преобразуются в EER,
ROC и AUC; результаты сохраняются отдельно от обучающих checkpoint.
"""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from dataset import EmbeddingStore
from losses import configurations
from model import EnhancementMLP
from project import ROOT, choose_device, code_version, digest, file_hash, load_config, read_json, write_json


def verification_metrics(labels, scores):
    """Получить EER в долях и ROC/AUC; больший score означает same speaker."""
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=np.float64)
    if labels.ndim != 1 or scores.shape != labels.shape or not len(labels):
        raise ValueError('Ожидаются непустые одномерные labels/scores одинаковой длины')
    if set(labels.tolist()) != {0, 1} or not np.isfinite(scores).all():
        raise ValueError('Нужны оба класса 0=different, 1=same и конечные scores')
    order = np.argsort(-scores, kind='stable')
    sorted_scores, sorted_labels = scores[order], labels[order]
    # Одинаковые scores меняют решение одновременно, чтобы ROC не зависела от порядка ties.
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(scores) - 1]
    true_positive = np.r_[0, np.cumsum(sorted_labels)[ends]]
    false_positive = np.r_[0, np.cumsum(1 - sorted_labels)[ends]]
    far = false_positive / np.sum(labels == 0)
    frr = 1 - true_positive / np.sum(labels == 1)
    thresholds = np.r_[np.nextafter(sorted_scores[0], np.inf), sorted_scores[ends]]
    difference = far - frr
    upper = np.flatnonzero(difference >= 0)[0]
    lower = max(0, upper - 1)
    weight = 0. if upper == lower else -difference[lower] / (difference[upper] - difference[lower])
    eer = float(far[lower] + weight * (far[upper] - far[lower]))
    threshold = float(thresholds[lower] + weight * (thresholds[upper] - thresholds[lower]))
    # При совпадающих scores EER интерполируется по ROC и может не достигаться одним порогом
    return {'eer': eer, 'threshold': threshold, 'auc': float(np.trapz(1 - frr, far)),
            'far': far.tolist(), 'frr': frr.tolist(), 'thresholds': thresholds.tolist()}


def trial_scores(ids, left_embeddings, right_embeddings, trials):
    """Сопоставить trial-ID строкам кеша и посчитать cosine для каждой пары."""
    if len(set(ids)) != len(ids):
        raise ValueError('Повторяющиеся ID эмбеддингов')
    by_id = {identifier: index for index, identifier in enumerate(ids)}
    if left_embeddings.shape != right_embeddings.shape or left_embeddings.shape[0] != len(ids):
        raise ValueError('Формы эмбеддингов не соответствуют trial-протоколу')
    for value in [left_embeddings, right_embeddings]:
        if not np.isfinite(value).all() or not np.allclose(np.linalg.norm(value, axis=-1), 1., atol=1e-5):
            raise ValueError('Для cosine scoring требуются конечные единичные векторы')
    try:
        left = np.array([by_id[trial['left']] for trial in trials])
        right = np.array([by_id[trial['right']] for trial in trials])
    except KeyError as error:
        raise ValueError(f'Trial ID отсутствует в кеше: {error}') from error
    scores = np.sum(left_embeddings[left] * right_embeddings[right], axis=-1)
    labels = np.array([trial['label'] for trial in trials])
    return labels, scores


def transform_embeddings(model, embeddings, device, batch_size):
    """Применить MLP батчами; model=None означает исходный baseline ResNet."""
    if model is None:
        return np.asarray(embeddings)
    transformed = np.empty(embeddings.shape, dtype=np.float32)
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(embeddings), batch_size):
            batch = torch.from_numpy(embeddings[start:start + batch_size].copy()).to(device)
            transformed[start:start + batch_size] = model(batch).cpu().numpy()
    return transformed


def evaluate_model(store, model, trials, device, batch_size, mixed=False):
    """Оценить одинаковые trials для clean, degraded и при mixed для clean/degraded."""
    output = {}
    clean = transform_embeddings(model, store.condition('clean'), device, batch_size)
    for condition in store.conditions:
        enhanced = clean if condition == 'clean' else transform_embeddings(model, store.condition(condition), device, batch_size)
        labels, scores = trial_scores(store.ids, enhanced, enhanced, trials)
        output[condition] = {**verification_metrics(labels, scores), 'scores': scores.tolist(), 'labels': labels.tolist()}
        if mixed and condition != 'clean':
            labels, scores = trial_scores(store.ids, clean, enhanced, trials)
            output[f'clean_{condition}'] = {**verification_metrics(labels, scores), 'scores': scores.tolist(), 'labels': labels.tolist()}
    return output


def evaluate_experiment(config, experiment, mixed=True, device_name=None):
    """Проверить всю серию checkpoint и оценить Test либо вернуть совместимую оценку."""
    if Path(experiment).name != experiment or not experiment or experiment in {'.', '..'}:
        raise ValueError('experiment должен быть именем каталога')
    if not config['resnet']['source_training_verified']:
        raise ValueError('Перед финальным Test подтвердите training provenance ResNet и установите source_training_verified: true')
    store = EmbeddingStore(config, 'test')
    trials = store.manifest['trials']['test']
    device = choose_device(device_name or config['training']['device'])
    expected_runs = [(name, seed) for name in configurations(config) for seed in config['training']['seeds']]
    results = {}
    checkpoints = {}
    for name, seed in expected_runs:
        run = Path(config['paths']['checkpoints']) / experiment / f'{name}_seed{seed}'
        path = run / 'best.pt'
        if not path.is_file() or not (run / 'status.json').is_file():
            raise FileNotFoundError(f'Нет завершённого запуска: {run}')
        if read_json(run / 'status.json')['state'] != 'completed':
            raise ValueError(f'Запуск не завершён: {run}')
        checkpoints[f'{name}_seed{seed}'] = file_hash(path)
    signature = {'config': config, 'experiment': experiment, 'test_embeddings': store.fingerprint,
                 'manifest': store.manifest['fingerprint'], 'trials': digest(trials), 'mixed': mixed,
                 'checkpoints': checkpoints, 'code': code_version()}
    directory = Path(config['paths']['results']) / experiment
    destination = directory / 'evaluation.json'
    if destination.exists():
        saved = read_json(destination)
        if saved['signature'] != signature:
            raise ValueError('Существующая оценка несовместима; используйте новый experiment/results path')
        write_summary(config, saved, directory)
        print(f'Используется сохранённая оценка: {destination}')
        return saved
    # Baseline проходит те же trials/условия без MLP, затем оцениваем все loss/seed.
    results['baseline'] = evaluate_model(store, None, trials, device, config['training']['validation_batch_size'], mixed)
    for name, seed in expected_runs:
        run_name = f'{name}_seed{seed}'
        run = Path(config['paths']['checkpoints']) / experiment / run_name
        checkpoint = torch.load(run / 'best.pt', map_location='cpu', weights_only=True)
        run_config = read_json(run / 'config.json')
        # Подтверждение provenance не меняет обучение и может быть добавлено перед финальной оценкой
        expected_config = dict(config)
        expected_config['resnet'] = dict(config['resnet'], source_training_verified=run_config['resnet']['source_training_verified'])
        if run_config != expected_config or checkpoint['config'] != run_config or checkpoint['loss_name'] != name or checkpoint['seed'] != seed:
            raise ValueError(f'Checkpoint несовместим с конфигурацией: {run}')
        if checkpoint['manifest'] != store.manifest['fingerprint'] or checkpoint['code_version'] != code_version() or checkpoint['extraction'] != store.metadata['signature']:
            raise ValueError(f'Checkpoint относится к другой версии данных/кода: {run}')
        model = EnhancementMLP(config['resnet']['dimension'], **config['model']).to(device)
        model.load_state_dict(checkpoint['model'], strict=True)
        results[run_name] = evaluate_model(store, model, trials, device, config['training']['validation_batch_size'], mixed)
    saved = {'signature': signature, 'results': results}
    write_json(destination, saved)
    write_summary(config, saved, directory)
    return saved


def write_summary(config, saved, directory):
    """Сохранить EER в процентах по seeds и сводку mean/std для каждого условия."""
    import pandas as pd
    rows, individual = [], []
    results = saved['results']
    conditions = list(results['baseline'])
    for name in ['baseline'] + configurations(config):
        row = {'model': name}
        for condition in conditions:
            values = [results['baseline'][condition]['eer']] if name == 'baseline' else [results[f'{name}_seed{seed}'][condition]['eer'] for seed in config['training']['seeds']]
            row[f'{condition}_mean_percent'] = 100 * float(np.mean(values))
            row[f'{condition}_std_percent'] = 0. if name == 'baseline' else 100 * float(np.std(values, ddof=1))
            for index, value in enumerate(values):
                individual.append({'model': name, 'seed': None if name == 'baseline' else config['training']['seeds'][index], 'condition': condition, 'eer_percent': value * 100})
            if name != 'baseline':
                reference = np.array([results[f'vmf_seed{seed}'][condition]['eer'] for seed in config['training']['seeds']])
                row[f'{condition}_delta_vmf_pp'] = 100 * float(np.mean(values) - reference.mean())
                row[f'{condition}_relative_vmf_percent'] = None if reference.mean() == 0 else 100 * float((np.mean(values) - reference.mean()) / reference.mean())
                baseline = results['baseline'][condition]['eer']
                row[f'{condition}_relative_baseline_percent'] = None if baseline == 0 else 100 * float((np.mean(values) - baseline) / baseline)
        rows.append(row)
    directory = Path(directory)
    for filename, values in [('summary.csv', rows), ('individual.csv', individual)]:
        path = directory / filename
        content = pd.DataFrame(values).to_csv(index=False)
        if path.exists():
            if path.read_text() != content:
                raise ValueError(f'Сохранённая таблица отличается от оценки: {path}')
        else:
            temporary = path.with_suffix('.tmp')
            temporary.write_text(content)
            os.replace(temporary, path)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=str(ROOT / 'config.yaml'))
    parser.add_argument('--experiment', required=True)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'])
    parser.add_argument('--no-mixed', action='store_true')
    args = parser.parse_args()
    evaluate_experiment(load_config(args.config), args.experiment, not args.no_mixed, args.device)
