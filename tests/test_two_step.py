"""Two-step replay uses imagined latents and the next recorded joint action."""

from dataclasses import replace

import pytest
import torch
from torch.testing import assert_close

from majepa.config import Config
from majepa.models import predictive as model
from majepa.training.world import world_loss


@pytest.fixture
def example():
    c = Config(
        hidden=8,
        embed=16,
        factors=3,
        classes=4,
        width=8,
        heads=2,
        depth=1,
        burn=1,
        length=3,
        batch_size=4,
        prediction="ema",
        dyn_weight=1.0,
        replay_weighting="one_step",
        two_step=True,
    )
    world, actor, critic = model.initialize(c, (5,), 4, seed=7)
    # A distinct encoder makes accidental use of the online target detectable.
    target = model.initialize(c, (5,), 4, seed=8)[0].encoder
    shape = (c.sequence, c.batch_size, 3)
    flags = torch.zeros(*shape[:2], 1, dtype=torch.bool)
    batch = dict(
        obs=torch.randn(*shape, 5, generator=torch.Generator().manual_seed(3)),
        action=torch.arange(c.sequence).view(-1, 1, 1).expand(shape).int(),
        agent_mask=torch.ones(*shape, 1, dtype=torch.bool),
        avail_actions=torch.ones(*shape, 4, dtype=torch.bool),
        logp=torch.zeros(shape),
        rewards=torch.zeros(*shape, 1),
        is_first=flags.clone(),
        terminated=flags.clone(),
        truncated=flags.clone(),
    )
    # Only column zero has a valid two-step path after burn-in. Agent 1 dies
    # on the final arrival (still a target), agent 2 before the second action.
    batch["is_first"][-2, 1] = True
    batch["terminated"][-2, 2] = True
    batch["truncated"][-2, 3] = True
    batch["agent_mask"][-1, 0, 1] = False
    batch["agent_mask"][-2:, 0, 2] = False
    batch["obs"][~batch["agent_mask"][..., 0]] = 0
    return c, world, critic, actor, target, batch


def test_self_fed_second_step_and_masked_ema_objective(example):
    c, world, _, _, target, batch = example
    baseline, metrics = world_loss(replace(c, two_step=False), *example[1:], torch.Generator())
    obs = batch["obs"].requires_grad_()
    predictions, latents = [], []
    with world.predict.register_forward_hook(lambda m, args, out: predictions.append(out)):
        with world.latent.register_forward_pre_hook(lambda m, args: latents.append(args[0])):
            loss, actual = world_loss(*example, torch.Generator())

    first, second = predictions
    z = latents[-1].reshape(1, c.batch_size, 3, c.factors, c.classes)
    assert ((z == 0) | (z == 1)).all() and (z.sum(-1) == 1).all()
    post = model.observe(c, world, batch, torch.Generator())
    token = post["action"][-1:]
    h = model.advance(world, (post["h"][-2:-1], z.flatten(-2)), token)
    expected, _ = model.predict(c, world, h, token, batch["agent_mask"][-2:-1, ..., 0])
    assert_close(second[0, 0], expected[0, 0])
    # The second prediction must depend on the first through the sampled prior,
    # with no path from the real observations at t+1 and t+2.
    grad, obs_grad = torch.autograd.grad(
        second[0, 0, :2].square().mean(), (first, obs), retain_graph=True
    )
    assert grad[0, 0].norm() > 0 and not grad[1:].any()
    assert obs_grad[-3, 0].norm() > 0 and not obs_grad[-2:].any()

    mse = (second[0, 0, :2] - target(batch["obs"][-1, 0, :2])).square().mean()
    assert_close(actual["mse_two_step"], mse)
    for key in ("mse", "dynamics", "representation", "reward", "availability", "replay_value"):
        assert_close(actual[key], metrics[key])
    assert_close(loss, baseline + 0.5 * (mse - metrics["mse"]))
    loss.backward()
    assert all(p.grad is None for p in target.parameters())


def test_no_two_step_paths_keeps_full_one_step_weight(example):
    c, *args = example
    args[-1]["is_first"][-1, 0] = True
    loss, metrics = world_loss(c, *args, torch.Generator())
    baseline, _ = world_loss(replace(c, two_step=False), *args, torch.Generator())
    assert metrics["mse_two_step"] == 0
    assert_close(loss, baseline)
