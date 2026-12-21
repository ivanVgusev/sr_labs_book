"""Цели обучения одинаковых MLP: MSE, логарифмическая vMF-PL и степенная loss.

Все функции сравнивают нормализованные prediction/target формы [batch, 512].
Численные масштабы разных losses различаются, сравнивать модели нужно по EER.
"""

import math

import torch


def squared_distance(prediction, target):
    """Вернуть сумму квадратов по координатам отдельно для каждого примера."""
    if prediction.shape != target.shape or prediction.ndim != 2 or prediction.numel() == 0:
        raise ValueError('Ожидаются непустые prediction/target одинаковой формы [batch, dimension]')
    if prediction.dtype not in {torch.float32, torch.float64} or target.dtype != prediction.dtype:
        raise ValueError('Loss требует одинаковые float32 или float64 тензоры')
    for value in [prediction, target]:
        if not torch.isfinite(value).all():
            raise ValueError('NaN/Inf в loss')
        if not torch.allclose(value.norm(dim=-1), torch.ones_like(value[:, 0]), atol=1e-5, rtol=1e-5):
            raise ValueError('Loss требует нормализованные эмбеддинги')
    return (prediction - target).square().sum(dim=-1)


def mse_loss(prediction, target):
    """Стандартная MSE: усреднение по batch и координатам, без скрытого множителя."""
    return squared_distance(prediction, target).mean() / prediction.shape[-1]


def generalized_values(distance, alpha=0., epsilon=1e-6):
    """Вычислить ((d+eps)^alpha-1)/alpha; при alpha=0 использовать log(d+eps)."""
    if not math.isfinite(alpha) or alpha < 0 or not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError('Требуются конечные alpha>=0 и epsilon>0')
    if distance.dtype not in {torch.float32, torch.float64}:
        raise ValueError('Расстояние должно иметь тип float32 или float64')
    if not torch.isfinite(distance).all() or (distance < 0).any():
        raise ValueError('Расстояния должны быть конечными и неотрицательными')
    logarithm = (distance + epsilon).log()
    if not torch.isfinite(logarithm).all():
        raise ValueError('epsilon не представим в рабочем dtype или логарифм неконечен')
    if alpha == 0:
        return logarithm
    exponent = alpha * logarithm
    # expm1 устраняет вычитание близких чисел; exp сохраняет точность backward при отрицательных z
    numerator = torch.where(exponent.abs() <= 0.5, torch.expm1(exponent), torch.exp(exponent) - 1.)
    values = numerator / alpha
    if not torch.isfinite(values).all():
        raise ValueError('Переполнение Generalized Loss')
    return values


def generalized_loss(prediction, target, alpha, epsilon=1e-6):
    return generalized_values(squared_distance(prediction, target), alpha, epsilon).mean()


def vmf_pl_loss(prediction, target, epsilon=1e-6):
    """Логарифмическая цель опубликованной аппроксимации, а не точный vMF likelihood."""
    return generalized_loss(prediction, target, 0., epsilon)


def compute_loss(prediction, target, name, epsilon):
    if name == 'mse':
        return mse_loss(prediction, target)
    if name == 'vmf':
        return vmf_pl_loss(prediction, target, epsilon)
    if name.startswith('alpha_'):
        return generalized_loss(prediction, target, float(name.split('_')[1]), epsilon)
    raise ValueError(f'Неизвестная loss: {name}')


def configurations(config):
    """Порядок общей серии: MSE, vMF-PL, затем настроенные значения alpha."""
    return ['mse', 'vmf'] + [f'alpha_{alpha:g}' for alpha in config['loss']['alphas']]
