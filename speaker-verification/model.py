"""Обучаемая часть: residual MLP над 512-мерными векторами замороженной ResNet.

Вход и выход имеют одинаковую размерность. Остаточные связи корректируют
эмбеддинг, L2-нормализация сохраняет единичную длину для losses и cosine scoring.
"""

import torch
from torch import nn
from torch.nn import functional as F


class ResidualBlock(nn.Module):
    """Скорректировать вход через LN -> Linear -> SiLU -> Linear и прибавить его обратно."""
    def __init__(self, dimension, hidden_dimension):
        super().__init__()
        self.layers = nn.Sequential(nn.LayerNorm(dimension), nn.Linear(dimension, hidden_dimension),
                                    nn.SiLU(), nn.Linear(hidden_dimension, dimension))

    def forward(self, embedding):
        return embedding + self.layers(embedding)


class EnhancementMLP(nn.Module):
    """Три residual-блока по умолчанию с нормализованным 512-мерным выходом."""
    def __init__(self, dimension=512, blocks=3, hidden_multiplier=2, normalization_epsilon=1e-12):
        super().__init__()
        self.dimension = dimension
        self.normalization_epsilon = normalization_epsilon
        self.blocks = nn.Sequential(*[ResidualBlock(dimension, dimension * hidden_multiplier) for _ in range(blocks)])

    def forward(self, embedding):
        if embedding.ndim != 2 or embedding.shape[1] != self.dimension:
            raise ValueError(f'Ожидается batch с размерностью {self.dimension}')
        if not torch.isfinite(embedding).all():
            raise ValueError('NaN/Inf на входе MLP')
        prediction = self.blocks(embedding)
        if not torch.isfinite(prediction).all() or (prediction.norm(dim=-1) <= self.normalization_epsilon).any():
            raise ValueError('Некорректный выход MLP до нормализации')
        return F.normalize(prediction, dim=-1, eps=self.normalization_epsilon)
