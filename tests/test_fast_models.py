"""Exact replay sampling, recurrent gradients and rollout roots."""

import pytest
import torch

from majepa.config import Config
from majepa.models import predictive as model
from majepa.models.layers import Conditioned, Init


def test_categorical_draw_passes_the_straight_through_gradient():
    probs = torch.tensor([[[0.2, 0.8], [0.6, 0.4]]], requires_grad=True)
    noise = torch.tensor([[[0.1, 1.0], [1.0, 0.5]]])
    sample = model._draw(probs, noise)
    assert torch.equal(sample, torch.tensor([[1.0, 0.0, 0.0, 1.0]]))
    grad = torch.tensor([[0.1, -0.2, 0.3, -0.4]])
    sample.backward(grad)
    assert torch.equal(probs.grad, grad.view_as(probs))


def test_replay_weight_matches_per_step_autocast_before_and_after_update():
    layer = Conditioned(Init(5, 1), (8, 4), 1, 16)
    rng = torch.Generator().manual_seed(13)
    inputs = torch.randn(5, 3, 8, generator=rng)
    context = torch.randn(5, 3, 16, generator=rng)
    grad = torch.randn(5, 3, 16, generator=rng)

    def project(reuse):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            cached = None
            if reuse:
                cached = layer.replay_weight()
                assert cached.dtype == torch.bfloat16 and not cached.requires_grad
            y = torch.stack([layer(x, c, cached) for x, c in zip(inputs, context)])
        return y, torch.autograd.grad(y, layer.weight, grad)[0]

    assert layer.replay_weight() is None
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        assert layer.replay_weight() is None
    for _ in range(2):
        expected = project(False)
        actual = project(True)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        with torch.no_grad():
            layer.weight.add_(actual[1], alpha=-0.1)


@pytest.mark.parametrize("burn", [0, 2])
def test_roots_match_full_replay_and_generator_after_partial_reset(burn):
    c = Config(hidden=8, embed=16, factors=3, classes=4, depth=1, burn=burn, length=4)
    world = model.World(c, (5,), 4, seed=19)
    shape = (c.sequence, 2, 3)
    rng = torch.Generator().manual_seed(9)
    batch = dict(
        obs=torch.randn(*shape, 5, generator=rng),
        action=torch.randint(1, 4, shape, generator=rng),
        avail_actions=torch.ones(*shape, 4, dtype=torch.bool),
        is_first=torch.zeros(c.sequence, 2, 1, dtype=torch.bool),
    )
    batch["is_first"][burn + 1, 0] = True
    other = rng.clone_state()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        full = model.observe(c, world, batch, rng)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        roots = model.observe(c, world, batch, other, roots_only=True)
    expected = {k: full[k][burn:-1] for k in ("h", "z")}
    torch.testing.assert_close(roots, expected, rtol=0, atol=0)
    assert torch.equal(other.get_state(), rng.get_state())
