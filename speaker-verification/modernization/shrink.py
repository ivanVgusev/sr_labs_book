"""Подобрать долю поправки готового vMF MLP на clean Validation."""

import statistics

import numpy as np

from modernization.common import (HERE, Trials, cached_value, embed, ensure_compatible_caches, file_hash,
                    report, runtime_signature, store_signature, test_metrics)

WEIGHTS = (0.0, 0.1, 0.25, 0.5, 1.0)


def blend(base, enhanced, weight):
    if weight == 0:
        return base
    if weight == 1:
        return enhanced
    blended = (1 - weight) * base + weight * enhanced
    norms = np.linalg.norm(blended, axis=-1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 1e-12).any():
        raise ValueError('Нельзя нормализовать смешанный эмбеддинг')
    return blended / norms


def run_shrink(run, directory, beat):
    validation = run.store('validation', beat)
    clean = validation.condition('clean')
    trials = Trials(validation, 'validation')
    signature = {'validation': store_signature(validation, 'validation'),
                 'method': file_hash(__file__), 'runtime': runtime_signature(run.device),
                 'common': file_hash(HERE / 'common.py'),
                 'weights': list(WEIGHTS), 'batch_size': run.batch}
    rows_by_seed = {}

    def validation_grid(model):
        enhanced = embed(run, model, clean)
        rows = []
        for weight in WEIGHTS:
            values = blend(clean, enhanced, weight)
            rows.append({'weight': weight, 'eer_percent': trials.eer(values, values)})
        return rows

    for seed in run.seeds:
        beat.update(f'Вес MLP / Validation / seed {seed}')
        model = run.source_model(seed, validation)
        rows_by_seed[seed] = cached_value(
            directory / f'validation_seed{seed}.json',
            dict(signature, source=run.source_info[seed]), lambda: validation_grid(model))

    def select():
        means = [{'weight': weight, 'eer_percent': statistics.mean(rows[index]['eer_percent']
                                                                   for rows in rows_by_seed.values())}
                 for index, weight in enumerate(WEIGHTS)]
        return {'weight': min(means, key=lambda row: row['eer_percent'])['weight'], 'validation': means}

    selected = cached_value(directory / 'selection.json',
                            dict(signature, sources={str(seed): run.source_info[seed] for seed in run.seeds}),
                            select)['weight']
    print(f'Validation выбрал вес w={selected:g}', flush=True)

    test = run.store('test', beat)
    ensure_compatible_caches(validation, test)
    test_signature = dict(signature, test=store_signature(test, 'test'))
    beat.update('Вес MLP / Test / baseline')
    baseline = cached_value(directory / 'test_baseline.json', test_signature,
                            lambda: test_metrics(run, test, lambda x: x, beat, 'baseline'))
    full, shrunk = {}, {}
    for seed in run.seeds:
        beat.update(f'Вес MLP / Test / seed {seed}')
        model = run.source_model(seed, validation)
        key = dict(test_signature, source=run.source_info[seed])
        full[seed] = cached_value(directory / f'test_vmf_seed{seed}.json', key,
                                  lambda: test_metrics(run, test, lambda x: embed(run, model, x), beat, 'vmf'))
        if selected in (0, 1):
            shrunk[seed] = baseline if selected == 0 else full[seed]
        else:
            shrunk[seed] = cached_value(
                directory / f'test_shrink_seed{seed}.json', dict(key, selected=selected),
                lambda: test_metrics(run, test, lambda x: blend(x, embed(run, model, x), selected), beat, 'shrink'))
    report(directory, {'baseline': {None: baseline}, 'vmf': full, 'shrink': shrunk}, reference='vmf')
