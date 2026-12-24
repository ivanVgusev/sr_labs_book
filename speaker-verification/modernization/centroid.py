"""Обучать MLP на смеси чистой записи и остальных записей того же диктора."""

import numpy as np
import torch
from torch.nn.functional import normalize

from modernization.common import file_hash
from modernization.finetune import Reconstruction, run_finetune
from losses import vmf_pl_loss


class SpeakerTargets:
    def __init__(self, data):
        self.data = data
        self.sums = None
        self.counts = np.bincount(data.labels)

    def others(self, rows):
        if self.sums is None:
            data = self.data
            self.sums = np.zeros((len(data.speakers), data.clean.shape[1]), dtype=np.float64)
            for start in range(0, len(data.labels), 4096):
                batch = slice(start, start + 4096)
                np.add.at(self.sums, data.labels[batch], data.clean[batch])
        labels = self.data.labels[rows]
        clean = self.data.clean[rows]
        counts = self.counts[labels, None] - 1
        sums = self.sums[labels] - clean
        return np.divide(sums, counts, out=clean.copy(), where=counts > 0)


class CentroidLoss(Reconstruction):
    def __init__(self, epsilon, targets):
        super().__init__(epsilon)
        self.targets = targets

    def forward(self, model, noisy, clean, rows, labels):
        others = torch.from_numpy(self.targets.others(rows)).to(clean.device)
        target = normalize((clean + others) * 0.5, dim=-1)
        return vmf_pl_loss(model(noisy), target, self.epsilon)


def run_centroid(run, directory, beat):
    targets = None

    def objective(data):
        nonlocal targets
        if targets is None:
            targets = SpeakerTargets(data)
        return CentroidLoss(run.config['loss']['epsilon'], targets)

    run_finetune(run, directory, beat, 'centroid', objective,
                 {'loss': 'vmf_centroid', 'centroid_weight': 0.5, 'code': file_hash(__file__)})
