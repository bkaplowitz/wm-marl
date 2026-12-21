"""Value and first-order gradient parity with the unfused training losses."""

import pytest
import torch

from majepa.models.predictive import BINS, select
from majepa.training.losses import _sigreg, mean, representation, twohot, twohot_target


@pytest.fixture(params=["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def device(request):
    return request.param


def check_loss(actual, expected, *inputs):
    def result(loss):
        return (loss, *torch.autograd.grad(loss, inputs))

    for a, b in zip(result(actual), result(expected), strict=True):
        # Check signed zeros too, including rows masked out of the loss.
        torch.testing.assert_close(a.view(torch.int32), b.view(torch.int32), rtol=0, atol=0)


def test_twohot_matches_separate_nll_gradients(device):
    key = torch.Generator(device=device).manual_seed(12)
    logits = torch.randn(2, 3, BINS, device=device, generator=key, requires_grad=True)
    target = torch.tensor([[-1e12, 0.0, 1e12], [-2.3, 0.1, 5.9]], device=device)
    scale = torch.tensor([[0.0, 1.0, 0.2], [0.7, -0.2, 0.0]], device=device)
    indices, w = twohot_target(target)
    lo, hi = indices.unbind(-1)
    logp = logits.log_softmax(-1)
    ref = -((1 - w) * select(logp, lo) + w * select(logp, hi))
    check_loss((twohot(logits, (indices, w)) * scale).sum(), (ref * scale).sum(), logits)


@pytest.mark.parametrize(
    "dyn,rep,zeros", [(0.37, 0.13, False), (0.0, 0.7, False), (0.8, 0.0, False), (1, 0.1, True)]
)
def test_split_kl_matches_separately_detached_losses(device, dyn, rep, zeros):
    key = torch.Generator(device=device).manual_seed(31)
    pred, target = torch.randn(2, 5, 13, device=device, generator=key).unbind()
    q, p = torch.randn(2, 5, 8, 7, device=device, generator=key).softmax(-1).unbind()
    q[0] = p[0]  # Below the joint KL floor.
    if zeros:
        # The model smooths probabilities. Preserve log's singularities for raw inputs.
        q[2, 0, 0] = p[3, 0, 0] = 0
    pred.requires_grad_()
    q.requires_grad_()
    p.requires_grad_()
    valid = torch.tensor([True, False, True, True, True], device=device)
    loss, metrics = representation(
        pred, target, None, q, p, valid, prediction="ema", dyn_weight=dyn, rep_weight=rep
    )

    def floor(a, b):
        kl = (a * (a.log() - b.log())).sum((-1, -2))
        return mean(kl.clamp_min(1), valid)

    ref = mean((pred - target).square().mean(-1), valid)
    ref = ref + dyn * floor(q.detach(), p) + rep * floor(q, p.detach())
    for name, unused in (("dynamics", q), ("representation", p)):
        grad = torch.autograd.grad(metrics[name], unused, allow_unused=True, retain_graph=True)
        assert grad == (None,)
    check_loss(loss, ref, pred, q, p)


def test_sigreg_matches_masked_characteristic_function(device):
    key = torch.Generator(device=device).manual_seed(55)
    x = torch.randn(3, 11, 7, generator=key, device=device, requires_grad=True)
    live = torch.rand(3, 11, generator=key, device=device) > 0.3
    live[0] = False
    count = live.sum(1, dtype=torch.float32)
    t = torch.arange(1, 17, device=device) * (3 / 16)
    normal = (-0.5 * t.square()).exp()
    weights = normal * torch.where(t == 3, 3 / 16, 6 / 16)
    phase = x[..., None] * t
    mask = live[..., None, None]
    n = count.clamp_min(1)[:, None, None]
    re = (phase.cos() * mask).sum(1) / n
    im = (phase.sin() * mask).sum(1) / n
    error = (((re - normal).square() + im.square()) @ weights).mean(-1)
    check_loss(_sigreg(x, live, count), mean(error * count, count > 0), x)
