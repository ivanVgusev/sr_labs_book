"""Обучать MLP на смеси чистой записи и остальных записей того же диктора."""

from collections import defaultdict

import numpy as np
import torch

from modernization.common import file_hash
from modernization.finetune import Reconstruction, run_finetune
from losses import vmf_pl_loss


class SpeakerTargets:
    def __init__(self, data, records):
        self.data = data
        self.counts = np.bincount(data.labels)
        dimension = data.clean.shape[1]
        self.sums = np.zeros((len(data.speakers), dimension), dtype=np.float64)
        for start in range(0, len(data.labels), 4096):
            batch = slice(start, start + 4096)
            np.add.at(self.sums, data.labels[batch], data.clean[batch])

        by_audio = defaultdict(list)
        for row, (speaker, record) in enumerate(zip(data.labels, records, strict=True)):
            by_audio[speaker, record['sha256']].append(row)
        copies = [rows for rows in by_audio.values() if len(rows) > 1]
        self.copy_group = np.full(len(data.labels), -1, dtype=np.int64)
        self.copy_sizes = np.array([len(rows) for rows in copies], dtype=np.int64)
        self.copy_sums = np.empty((len(copies), dimension), dtype=np.float64)
        for group, rows in enumerate(copies):
            self.copy_group[rows] = group
            self.copy_sums[group] = data.clean[rows].sum(axis=0, dtype=np.float64)

    def others(self, rows):
        labels = self.data.labels[rows]
        clean = self.data.clean[rows]
        counts = self.counts[labels, None] - 1
        sums = self.sums[labels] - clean
        groups = self.copy_group[rows]
        repeated = groups >= 0
        if repeated.any():
            groups = groups[repeated]
            speakers = labels[repeated]
            counts[repeated] = self.counts[speakers, None] - self.copy_sizes[groups, None]
            sums[repeated] = self.sums[speakers] - self.copy_sums[groups]
        return np.divide(sums, counts, out=clean.copy(), where=counts > 0)


class CentroidLoss(Reconstruction):
    def __init__(self, epsilon, targets):
        super().__init__(epsilon)
        self.targets = targets

    def forward(self, model, noisy, clean, rows, labels):
        others = torch.from_numpy(self.targets.others(rows)).to(clean.device)
        mixed = (clean + others) * 0.5
        norm = mixed.norm(dim=-1, keepdim=True)
        epsilon = 1e-8
        target = torch.where(norm > epsilon, mixed / norm.clamp_min(epsilon), clean)
        return vmf_pl_loss(model(noisy), target, self.epsilon)


def run_centroid(run, directory, beat):
    targets = None

    def objective(data):
        nonlocal targets
        if targets is None:
            records = run.store('train', beat).manifest['records']['train']
            targets = SpeakerTargets(data, records)
        return CentroidLoss(run.config['loss']['epsilon'], targets)

    run_finetune(run, directory, beat, 'centroid', objective,
                 {'loss': 'vmf_centroid', 'centroid_weight': 0.5, 'code': file_hash(__file__)})
