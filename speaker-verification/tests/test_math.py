import numpy as np
import pytest
import torch
from torch.nn import functional as F

from evaluate import trial_scores, verification_metrics
from losses import generalized_loss, generalized_values, mse_loss, vmf_pl_loss
from model import EnhancementMLP


@pytest.mark.parametrize('alpha', [0., 1e-12, 1e-8, 0.25, 0.5, 0.75, 1.])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_loss_values_and_gradients(alpha, dtype):
    distance = torch.tensor([0., 1e-16, 1e-8, 1e-4, 0.1, 1., 4.], dtype=dtype, requires_grad=True)
    values = generalized_values(distance, alpha)
    gradient, = torch.autograd.grad(values.sum(), distance)
    assert torch.isfinite(values).all()
    assert torch.allclose(gradient, (distance + 1e-6).pow(alpha - 1), atol=1e-8, rtol=2e-6)
    if alpha == 1:
        assert torch.allclose(values, distance + 1e-6 - 1, atol=3e-7)
    if alpha <= 1e-12:
        assert torch.allclose(values, (distance + 1e-6).log(), atol=3e-6)


@pytest.mark.parametrize('alpha', [0., 1e-8, 0.25, 0.5, 0.75, 1.])
def test_gradcheck(alpha):
    distance = torch.tensor([0.001, 0.1, 1., 4.], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda value: generalized_values(value, alpha), (distance,), eps=1e-7)


def test_known_values_and_mse_equivalence():
    prediction = torch.tensor([[1., 0.], [0., 1.]], requires_grad=True)
    target = torch.tensor([[1., 0.], [1., 0.]])
    assert mse_loss(prediction, target).item() == 0.5
    assert torch.allclose(generalized_loss(prediction, target, 1), 2 * mse_loss(prediction, target) + 1e-6 - 1, atol=1e-6)
    assert torch.allclose(vmf_pl_loss(prediction, target), torch.tensor([1e-6, 2 + 1e-6]).log().mean())
    vmf_pl_loss(prediction, target).backward()
    assert torch.equal(prediction.grad[0], torch.zeros(2))
    with pytest.raises(ValueError):
        vmf_pl_loss(prediction * 2, target)
    with pytest.raises(ValueError):
        generalized_values(torch.tensor([-1.]), 0.5)


def test_mlp_forward_backward():
    model = EnhancementMLP()
    embedding = F.normalize(torch.randn(4, 512), dim=-1)
    prediction = model(embedding)
    assert prediction.shape == embedding.shape
    assert torch.allclose(prediction.norm(dim=-1), torch.ones(4), atol=1e-6)
    vmf_pl_loss(prediction, embedding).backward()
    assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())


@pytest.mark.parametrize('labels,scores,eer', [([1, 1, 0, 0], [.9, .8, .2, .1], 0.), ([1, 1, 0, 0], [.1, .2, .8, .9], 1.), ([1, 1, 0, 0], [.5, .5, .5, .5], .5), ([1, 0, 1, 0], [.9, .8, .7, .6], .5)])
def test_eer(labels, scores, eer):
    assert verification_metrics(labels, scores)['eer'] == pytest.approx(eer)


def test_score_id_mapping():
    ids = ['a', 'b', 'c']
    embeddings = np.array([[1., 0.], [0., 1.], [1., 0.]])
    trials = [{'label': 1, 'left': 'a', 'right': 'c'}, {'label': 0, 'left': 'b', 'right': 'a'}]
    labels, scores = trial_scores(ids, embeddings, embeddings, trials)
    assert labels.tolist() == [1, 0]
    assert scores.tolist() == [1., 0.]
