"""Reproducibility, boundary semantics and gradient flow through the actual learner."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from majepa.config import Config
from majepa.models.predictive import BINS, initialize
from majepa.training.imagination import imagined_mask, sample_imagination_actions
from majepa.training.learner import Learner
from majepa.training.losses import (
    decode,
    importance,
    one_step_importance,
    representation,
    returns,
    twohot,
)
from majepa.training.world import transitions, world_loss


def test_symmetric_heads_are_exactly_zero_and_twohot_handles_extremes():
    half = torch.linspace(-1.0, 1.0, BINS // 2)
    logits = torch.cat([half, torch.zeros(1), half.flip(0)])
    batch = torch.stack((logits, torch.zeros_like(logits)))
    np.testing.assert_array_equal(decode(batch), 0.0)
    targets = torch.tensor([-1e12, -1.0, 0.0, 1.0, 1e12], dtype=torch.float32)
    losses = twohot(torch.zeros((5, BINS)), targets)
    np.testing.assert_allclose(losses, np.log(BINS), rtol=1e-6)
    logits = torch.zeros(5, BINS, requires_grad=True)
    twohot(logits, targets).sum().backward()
    grad = logits.grad
    assert grad.isfinite().all()
    np.testing.assert_array_equal(grad.argmin(-1)[torch.tensor([0, 2, 4])], [0, 127, 254])


def test_timeout_bootstraps_terminal_stops_and_packed_reset_never_leaks():
    data = dict(
        terminated=torch.tensor([0, 0, 0, 1, 0], dtype=torch.bool),
        truncated=torch.tensor([0, 1, 0, 0, 0], dtype=torch.bool),
        is_first=torch.tensor([1, 0, 1, 0, 1], dtype=torch.bool),
    )
    valid = transitions(data)
    np.testing.assert_array_equal(valid, [1, 0, 1, 0])
    result = returns(
        Config(gamma=0.9),
        torch.tensor([2.0, 100.0, 3.0, 200.0]),
        torch.tensor([1.0, 4.0, 5.0, 6.0, 8.0]),
        data["terminated"][1:],
        data["truncated"][1:],
        valid,
    )
    np.testing.assert_allclose(result, [5.6, 4.0, 3.0, 6.0])
    weights = importance(torch.log(torch.tensor([2.0, 100.0, 3.0, 100.0])), ~valid, valid)
    np.testing.assert_allclose(weights, [2.0, 1.0, 3.0, 1.0])


def test_one_step_importance_handles_underflow_and_empty_batches():
    # Both valid ratios would underflow before normalization in probability space.
    log_ratio = torch.tensor([[-1000.0, 500.0], [500.0, -1001.0]], requires_grad=True)
    valid = torch.eye(2, dtype=torch.bool)
    weights = one_step_importance(log_ratio, valid)
    expected = torch.diag(2 * torch.sigmoid(torch.tensor([1.0, -1.0])))
    torch.testing.assert_close(weights, expected)
    assert not weights.requires_grad
    empty = one_step_importance(log_ratio, torch.zeros_like(valid))
    torch.testing.assert_close(empty, torch.zeros_like(weights))


def test_replay_weighting_preserves_delayed_credit_and_excludes_reset_joins():
    c = Config(
        hidden=16,
        embed=32,
        width=16,
        heads=2,
        depth=1,
        factors=2,
        classes=2,
        burn=0,
        length=5,
        batch_size=1,
        gamma=0.9,
        lam=0.8,
        prediction="ema",
    )
    world, actor, critic = initialize(c, (3,), 3, 17)
    bias = critic.out[-1].bias
    with torch.no_grad():
        # Symmetric logits give a zero bootstrap and distinct losses for each target.
        bias.copy_(-0.2 * (torch.arange(BINS) - BINS // 2).abs())
        actor[-1].weight.zero_()
    shape = (5, 1, 2)
    batch = dict(
        obs=torch.ones(*shape, 3),
        agent_mask=torch.ones(*shape, 1, dtype=torch.bool),
        avail_actions=torch.tensor([False, True, True]).repeat(*shape, 1),
        action=torch.ones(shape, dtype=torch.int32),
        logp=torch.zeros(shape),
        rewards=torch.tensor([0.0, 0.0, 1.0, 100.0, 0.0]).view(5, 1, 1, 1).expand(*shape, 1),
        is_first=torch.tensor([1, 0, 0, 1, 0], dtype=torch.bool).view(5, 1, 1),
        terminated=torch.tensor([0, 0, 1, 0, 1], dtype=torch.bool).view(5, 1, 1),
        truncated=torch.zeros(5, 1, 1, dtype=torch.bool),
    )
    # Agent 1 dies on arrival at row 1. Its last live action counts, but
    # a stale log probability on its subsequent no-op must have no effect.
    batch["agent_mask"][1:3, 0, 1] = False
    batch["avail_actions"][1:3, 0, 1] = torch.tensor([True, False, False])
    batch["action"][2, 0, 1] = 0
    batch["logp"][2, 0, 1] = -10
    batch["logp"][-1] = np.log(0.125)

    def check(config, weights):
        loss, metrics = world_loss(
            config, world, critic, actor, world.encoder, batch, torch.Generator().manual_seed(3)
        )
        # Only departures 0, 1 and 3 count. Reward 1 propagates one step back.
        targets = torch.tensor([c.gamma * c.lam, 1.0, 0.0])
        expected = (twohot(bias.expand(3, -1), targets) * torch.tensor(weights)).mean()
        torch.testing.assert_close(metrics["replay_value"], expected.detach())
        grad, actor_grad = torch.autograd.grad(loss, (bias, actor[-1].bias), allow_unused=True)
        assert actor_grad is None
        torch.testing.assert_close(grad, torch.autograd.grad(expected, bias)[0])

    # Each live agent assigns probability 1/2. The final joint ratio is capped at four.
    assert c.replay_weighting == "cumulative"
    check(c, [1 / 8, 1 / 2, 4])
    # Clipped single-step ratios [1/4, 1/2, 4] average 19/12 over valid departures.
    check(replace(c, replay_weighting="one_step"), [3 / 19, 6 / 19, 48 / 19])
    uniform = replace(c, replay_weighting="uniform")
    check(uniform, [1, 1, 1])
    with torch.no_grad():
        actor[-1].bias[1] = -10
    check(uniform, [1, 1, 1])
    del batch["logp"]
    check(uniform, [1, 1, 1])


def test_smac_stop_and_noop_are_exclusive_and_death_is_absorbing():
    logits = torch.tensor([[100.0, -100.0], [-100.0, 100.0], [100.0, 100.0]])
    mask, live = imagined_mask(
        logits, torch.tensor([True, True, False]), torch.Generator().manual_seed(1)
    )
    np.testing.assert_array_equal(mask, [[0, 1, 0], [1, 0, 0], [1, 0, 0]])
    np.testing.assert_array_equal(live, [True, False, False])


def test_two_imagined_actions_are_distinct_and_correct_joint_proposal():
    probabilities = torch.tensor([[0.8, 0.2, 0.0], [0.6, 0.4, 0.0], [0, 0, 1]])
    probabilities = probabilities.expand(4096, -1, -1)
    logp = probabilities.log().masked_fill(probabilities == 0, -torch.inf)
    illegal = probabilities == 0
    first, second, weight = sample_imagination_actions(
        logp, illegal, torch.Generator().manual_seed(19)
    )
    assert torch.all(first[:, :2] != second[:, :2])
    torch.testing.assert_close(first[:, 2], torch.full((4096,), 2))
    torch.testing.assert_close(second[:, 2], torch.full((4096,), 2))
    torch.testing.assert_close(weight[:, 2], torch.zeros(4096))
    per_agent = torch.where(
        second[:, :2] == 0,
        torch.tensor([4.0, 1.5]),
        torch.tensor([0.25, 2 / 3]),
    )
    torch.testing.assert_close(weight[:, 0], per_agent.prod(-1))
    torch.testing.assert_close(weight[:, 1], weight[:, 0])
    assert torch.all(first[:, :2] < 2) and torch.all(second[:, :2] < 2)

    probabilities = torch.tensor([0.5, 0.3, 0.2]).expand(4096, 1, -1)
    logp = probabilities.log()
    first, second, weight = sample_imagination_actions(
        logp, torch.zeros_like(logp, dtype=torch.bool), torch.Generator().manual_seed(20)
    )
    marginal = torch.tensor([19 / 56, 3 / 8, 2 / 7])
    torch.testing.assert_close(
        torch.bincount(second.flatten(), minlength=3) / 4096,
        marginal,
        atol=0.025,
        rtol=0,
    )
    torch.testing.assert_close(
        weight.flatten(),
        (torch.tensor([0.5, 0.3, 0.2]) / marginal)[second.flatten()],
        atol=1e-6,
        rtol=1e-6,
    )


@pytest.mark.parametrize("samples", [0, 3])
def test_config_rejects_unsupported_imagined_action_sample_count(samples):
    with pytest.raises(ValueError, match="imag_action_samples must be 1 or 2"):
        Config(imag_action_samples=samples)


def test_embedding_targets_are_stopped_and_factor_mean_uses_the_joint_free_bit():
    q = torch.full((1, 4, 2), 0.5)
    e = torch.tensor([[0.2, 0.4]])

    def loss(pred, slow, online):
        return representation(pred, slow, online, q, q, torch.tensor([True]))

    pred, slow, online = (v.requires_grad_() for v in (-e, e.clone(), e.clone()))
    value, metrics = loss(pred, slow, online)
    value.backward()
    assert metrics["dynamics"] == 0.25 and metrics["representation"] == 1.0
    assert pred.grad.norm() > 0
    assert slow.grad is None and online.grad is None


@pytest.mark.parametrize("prediction", ["ema", "detached", "joint"])
def test_mse_target_and_gradients_include_death_but_exclude_resets(prediction):
    pred = torch.tensor([[3.0, 1.0], [2.0, -4.0], [99.0, 99.0]], requires_grad=True)
    online = torch.tensor([[4.0, -2.0], [0.0, 0.0], [1.0, 1.0]], requires_grad=True)
    slow = torch.tensor([[1.0, 3.0], [0.0, 0.0], [1.0, 1.0]], requires_grad=True)
    q = torch.full((3, 2, 2), 0.5)
    valid = torch.tensor([True, True, False])
    loss, _ = representation(
        pred,
        slow if prediction == "ema" else None,
        online,
        q,
        q,
        valid,
        prediction=prediction,
        dyn_weight=0.0,
        rep_weight=0.0,
    )
    loss.backward()
    target = slow if prediction == "ema" else online
    delta = (pred.detach() - target.detach()) * valid[:, None]
    torch.testing.assert_close(loss, delta[:2].square().mean())
    torch.testing.assert_close(pred.grad, delta / 2)
    assert slow.grad is None
    if prediction == "joint":
        torch.testing.assert_close(online.grad, -pred.grad)
    else:
        assert online.grad is None


@pytest.mark.parametrize("dyn,rep", [(None, 0.1), (0.3, 0), (0, 0.2), (0.4, 0.4), (0, 0)])
def test_kl_routes_scale_each_side_of_the_joint_kl_once(dyn, rep):
    q = torch.tensor([0.75, 0.25]).repeat(2, 3, 1).requires_grad_()
    p = q.detach().flip(-1).requires_grad_()
    # The first row's joint KL exceeds the free bit, but each factor alone falls below it.
    joint = (q[0] * (q[0].log() - p[0].log())).sum()
    assert 1 < joint < q.shape[-2]
    dq, dp = torch.autograd.grad(joint, (q, p))
    pred = torch.ones(2, 4, requires_grad=True)
    loss, _ = representation(
        pred,
        None,
        pred.detach(),
        q,
        p,
        torch.tensor([True, False]),
        prediction="detached",
        dyn_weight=dyn,
        rep_weight=rep,
    )
    loss.backward()
    torch.testing.assert_close(q.grad if q.grad is not None else torch.zeros_like(q), rep * dq)
    scale = 1 / q.shape[-2] if dyn is None else dyn
    torch.testing.assert_close(
        p.grad if p.grad is not None else torch.zeros_like(p), scale * dp
    )


@pytest.mark.parametrize(
    "obs_shape,bf16,prediction,dyn,rep",
    [
        (shape, bf16, "hybrid", None, 0.1)
        for shape in [(9,), (44, 44, 3)]
        for bf16 in [False, True]
    ]
    + [
        ((9,), True, "ema", 0.5, 0.1),
        ((9,), True, "detached", 1.0, 0.1),
        ((9,), True, "joint", 0.5, 0.1),
        ((9,), True, "joint", 0.1, 0.1),
        ((9,), True, "joint", 0.0, 0.0),
    ],
)
def test_update_reproducible_from_seed_and_updates_all_components(
    obs_shape, bf16, prediction, dyn, rep
):
    c = Config(
        prediction=prediction,
        dyn_weight=dyn,
        rep_weight=rep,
        hidden=16,
        embed=32,
        width=16,
        factors=4,
        classes=4,
        depth=1,
        heads=2,
        projections=8,
        length=4,
        burn=1,
        batch_size=1,
        horizon=2,
        epochs=2,
    )
    size = (c.sequence, c.batch_size, 2)
    rng = np.random.default_rng(0)
    flags = np.zeros((*size[:2], 1), bool)
    legal = np.ones((*size, 4), bool)
    if len(obs_shape) == 1:
        legal[..., 0] = False
    obs = rng.integers(0, 255, (*size, *obs_shape), dtype=np.uint8)
    batch = dict(
        obs=obs if len(obs_shape) == 3 else obs.astype(np.float32),
        agent_mask=np.ones((*size, 1), bool),
        avail_actions=legal,
        rewards=np.ones((*size, 1), np.float32),
        action=np.ones(size, np.int32),
        logp=-np.log(legal.sum(-1)).astype(np.float32),
        is_first=flags,
        truncated=flags,
        terminated=flags,
    )
    batch = {k: torch.from_numpy(v) for k, v in batch.items()}

    def run():
        learner = Learner(c, obs_shape, 4, 13, bf16=bf16)
        assert (learner.target is not None) == (prediction in ("hybrid", "ema"))
        modules = [learner.actor, learner.critic, learner.world]
        if learner.target is not None:
            modules.append(learner.target)
        before = [[p.detach().clone() for p in m.parameters()] for m in modules]
        for _ in range(2):
            metrics = learner.update(batch)
        assert ("mse" in metrics) == (prediction != "hybrid")
        assert ("kl_active" in metrics) == (dyn != 0 or rep != 0)
        assert torch.stack(list(metrics.values())).isfinite().all()
        assert all(v.dtype == torch.float32 for v in metrics.values())
        assert learner.step == 2
        for m, orig in zip(modules, before):
            assert any(not torch.equal(a, b) for a, b in zip(orig, m.parameters()))
        assert learner.world.action_token.shape == (4, c.hidden)
        assert (learner.world.legal is not None) == (len(obs_shape) == 1)
        assert learner.world_opt.param_groups[0]["eps"] == 1e-5
        for opt, expected in (
            (learner.world_opt, 2),
            (learner.actor_opt, 4),
            (learner.critic_opt, 6),
        ):
            assert all(s["step"] == expected for s in opt.state.values())
            assert all(t.dtype == torch.float32 for s in opt.state.values() for t in s.values())
        return [p.detach() for m in modules for p in m.parameters()]

    for x, y in zip(run(), run()):
        assert torch.equal(x, y)


def test_packed_windows_match_sequential_advantages_and_importance():
    # 64 replay rows give a non-power-of-two trace, including episode joins.
    c = Config()
    rng = torch.Generator().manual_seed(18)
    shape = (c.length - 1, 3, 1)
    reward = torch.rand(shape, generator=rng)
    values = torch.rand(c.length, 3, 5, generator=rng)
    logp = torch.randn(shape, generator=rng) * 0.1
    terminal = torch.rand(shape, generator=rng) < 0.1
    timeout = torch.rand(shape, generator=rng) < 0.1
    valid = torch.rand(shape, generator=rng) > 0.15
    adv, ratio = torch.zeros_like(values), torch.zeros(c.length, 3, 1)
    for i in reversed(range(c.length - 1)):
        discount = c.gamma * ~terminal[i]
        td = reward[i] + discount * values[i + 1] - values[i]
        adv[i] = valid[i] * (td + c.lam * discount * ~timeout[i] * adv[i + 1])
        ratio[i] = valid[i] * (logp[i] + ~(terminal[i] | timeout[i]) * ratio[i + 1])
    torch.testing.assert_close(
        returns(c, reward, values, terminal, timeout, valid), (adv + values)[:-1]
    )
    torch.testing.assert_close(
        importance(logp, terminal | timeout, valid), ratio[:-1].exp().clamp_max(4.0)
    )


def test_twohot_matches_direct_interpolation_and_backward():
    rng = torch.Generator().manual_seed(15)
    target = torch.randn(4, 7, 3, generator=rng) * 12
    logits = torch.randn(4, 7, 3, BINS, generator=rng, requires_grad=True)
    half = torch.linspace(0, 20, BINS // 2 + 1, dtype=torch.float64).expm1().float()
    bins = torch.cat((-half[1:].flip(0), half))
    hi = torch.searchsorted(bins, target)
    weight = (target - bins[hi - 1]) / (bins[hi] - bins[hi - 1])
    pair = logits.log_softmax(-1).gather(-1, torch.stack((hi - 1, hi), -1))
    ref = -((1 - weight) * pair[..., 0] + weight * pair[..., 1])
    actual = twohot(logits, target)
    torch.testing.assert_close(actual, ref)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), logits)[0], torch.autograd.grad(ref.sum(), logits)[0]
    )


def test_autocast_preserves_asymmetric_reward_and_value_tails():
    c = Config(hidden=16, embed=32, width=16, heads=2, depth=1, factors=2, classes=2)
    world, _, critic = initialize(c, (9,), 4, 3)
    for projection in (world.reward[-1], critic.out[-1]):
        x = torch.ones(2, projection.in_features, dtype=torch.bfloat16)
        with torch.no_grad():
            projection.bias[0] = -0.998047
            projection.bias[-1] = -0.998046
            reference = projection(x.float())
            with torch.autocast("cpu", dtype=torch.bfloat16):
                actual = projection(x)
                assert actual.dtype == torch.float32
                assert torch.equal(decode(actual), decode(reference))
                assert not torch.allclose(decode(reference.bfloat16()), decode(reference))
