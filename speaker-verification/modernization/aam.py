"""vMF с дополнительной классификацией диктора на чистых и шумных векторах."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from modernization.common import file_hash
from modernization.finetune import Reconstruction, run_finetune
from losses import vmf_pl_loss

MARGIN = 0.2
SCALE = 30.0


class AngularMargin(nn.Module):
    def __init__(self, dimension, speakers):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(speakers, dimension))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, vectors, labels):
        # Меняем угол только для правильного класса.
        cosine = F.linear(F.normalize(vectors), F.normalize(self.weight)).clamp(-1, 1)
        index = labels[:, None]
        positive = cosine.gather(1, index)
        sine = (1 - positive.square()).clamp_min(1e-7).sqrt()
        shifted = positive * math.cos(MARGIN) - sine * math.sin(MARGIN)
        cutoff = math.cos(math.pi - MARGIN)
        shifted = torch.where(positive > cutoff, shifted, positive - math.sin(MARGIN) * MARGIN)
        logits = cosine.scatter(1, index, shifted) * SCALE
        return F.cross_entropy(logits, labels)


class SpeakerLoss(Reconstruction):
    def __init__(self, epsilon, dimension, speakers, weight):
        super().__init__(epsilon)
        self.angular = AngularMargin(dimension, speakers)
        self.weight = weight

    def forward(self, model, noisy, clean, rows, labels):
        features = model(torch.cat((noisy, clean)))
        corrected_noisy, _ = features.chunk(2)
        reconstruction = vmf_pl_loss(corrected_noisy, clean, self.epsilon)
        classification = self.angular(features, labels.repeat(2))
        return reconstruction + self.weight * classification


def run_aam(run, directory, beat):
    weight = run.args.aam_weight

    def objective(data):
        return SpeakerLoss(run.config['loss']['epsilon'], data.clean.shape[1], len(data.speakers), weight)

    run_finetune(run, directory, beat, 'aam', objective,
                 {'loss': 'vmf_aam', 'aam_weight': weight, 'margin': MARGIN,
                  'scale': SCALE, 'code': file_hash(__file__)})
