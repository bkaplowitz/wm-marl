"""Causality, agent isolation and shared latent dynamics in MA-JEPA."""

from copy import deepcopy
from dataclasses import replace

import pytest
import torch
from torch.testing import assert_close

from majepa.config import Config
from majepa.models import predictive as model
from majepa.training.imagination import actor_loss, critic_loss, rollout
from majepa.training.losses import decode, mean, twohot, twohot_target
from majepa.training.world import world_loss


def generator(seed=7):
    return torch.Generator().manual_seed(seed)


@pytest.fixture(scope="module")
def example():
    c = Config(
        hidden=8,
        embed=16,
        factors=3,
        classes=4,
        width=8,
        heads=2,
        depth=2,
        horizon=2,
        batch_size=2,
        burn=0,
        length=3,
    )
    world, actor, critic = model.initialize(c, (5,), 4, seed=42)
    shape = (c.length, c.batch_size, 3)
    rng = generator(17)
    flags = torch.zeros((*shape[:2], 1), dtype=torch.bool)
    batch = dict(
        obs=torch.randn(*shape, 5, generator=rng),
        action=torch.randint(1, 4, shape, dtype=torch.int32, generator=rng),
        avail_actions=torch.ones(*shape, 4, dtype=torch.bool),
        agent_mask=torch.ones(*shape, 1, dtype=torch.bool),
        is_first=flags.clone(),
        terminated=flags,
        truncated=flags,
    )
    batch["is_first"][0] = True
    batch["avail_actions"][..., 0] = False
    return c, world, actor, critic, batch


def test_next_observation_only_changes_its_own_posterior(example):
    c, world, actor, _, batch = example
    changed = dict(batch, obs=batch["obs"].clone())
    changed["obs"][-1, :, 0].neg_()
    real, other = (model.observe(c, world, b, generator()) for b in (batch, changed))
    live = batch["agent_mask"][-2, ..., 0]

    def forecast(post):
        return model.predict(c, world, post["h"][-1], post["action"][-1], live)[0]

    assert torch.equal(forecast(real), forecast(other))
    assert not torch.allclose(real["probs"][-1, :, 0], other["probs"][-1, :, 0])
    assert torch.equal(real["probs"][:, :, 1:], other["probs"][:, :, 1:])

    state = torch.cat((real["h"], real["z"]), -1)
    legal = batch["avail_actions"]
    policy = model.policy(actor, state, legal)
    altered = state.clone()
    altered[..., 0, :].neg_()
    alternate = model.policy(actor, altered, legal)
    assert not torch.allclose(policy[..., 0, :], alternate[..., 0, :])
    assert torch.equal(policy[..., 1:, :], alternate[..., 1:, :])


def test_partial_reset_preserves_previous_row_and_other_worker(example):
    c, world, _, _, batch = example
    regular = model.observe(c, world, batch, generator())
    reset = dict(batch, is_first=batch["is_first"].clone())
    reset["is_first"][-1, 0] = True
    changed = model.observe(c, world, reset, generator())
    for name in ("h", "z"):
        assert torch.equal(changed[name][:-1], regular[name][:-1])
        assert torch.equal(changed[name][:, 1], regular[name][:, 1])
    assert not changed["h"][-1, 0].any()


def test_batched_context_matches_recurrent_execution(example):
    c, world, _, _, batch = example
    post = model.observe(c, world, batch, generator())
    for t in range(c.length):
        h = post["h"][t]
        if t:
            prev = post["h"][t - 1], post["z"][t - 1]
            assert_close(h, model.advance(world, prev, post["action"][t]))
        assert_close(post["probs"][t], model.read(c, world, world.encoder(batch["obs"][t]), h))


def test_joint_prediction_uses_actions_and_only_live_teammates(example):
    c, world, _, _, batch = example
    h = torch.randn(3, c.hidden, generator=generator())
    actions = model.onehot(batch["action"][1, 0], 4)
    live = torch.tensor([True, True, False])
    prediction, _ = model.predict(c, world, h, actions, live)
    # Hold the recurrent states fixed to isolate direct action conditioning.
    other_action = actions.clone()
    other_action[0, 1:] = torch.roll(actions[0, 1:], 1)
    alternate, _ = model.predict(c, world, h, other_action, live)
    assert not torch.allclose(prediction[0], alternate[0])
    assert not torch.allclose(prediction[1], alternate[1])
    altered = h.clone()
    altered[2].neg_()
    changed, _ = model.predict(c, world, altered, actions, live)
    assert torch.equal(prediction[:2], changed[:2])
    order = torch.tensor([2, 0, 1])
    reordered, _ = model.predict(c, world, h[order], actions[order], live[order])
    assert_close(prediction[order], reordered, atol=2e-5, rtol=2e-5)


def test_empty_team_attention_is_finite(example):
    c, world, _, _, batch = example
    h = torch.randn(3, c.hidden, generator=generator(), requires_grad=True)
    actions = model.onehot(batch["action"][1, 0], 4)
    prediction, _ = model.predict(c, world, h, actions, torch.zeros(3, dtype=torch.bool))
    assert prediction.isfinite().all()
    assert torch.autograd.grad(prediction.sum(), h)[0].isfinite().all()


@pytest.mark.parametrize("bf16", [False, True])
@torch.no_grad()
def test_imagined_embedding_enters_the_same_reader_as_real_observations(example, bf16):
    c, world, actor, critic, batch = example
    c = replace(c, burn=1, length=c.sequence - 1, imag_action_samples=1)
    dtype = torch.bfloat16 if bf16 else torch.float32
    rng = generator()
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
        data = rollout(c, world, actor, critic, batch, generator())
        # Replay the same draws, advancing from the full-precision posterior.
        post = model.observe(c, world, batch, rng)
        h, z = (post[k][c.burn : -1].flatten(0, 1) for k in ("h", "z"))
        state = torch.cat((h, z), -1)
        logp = model.policy(actor, state, data["legal"][0])
        action = model.categorical(logp, rng)
        token = model.onehot(action, 4)
        next_h = model.advance(world, (h, z), token)
        predicted, _ = model.predict(c, world, next_h, token, data["live"][0])
        next_z = model.sample(model.read(c, world, predicted, next_h), rng)
    assert torch.equal(data["action"][0], action)
    assert_close(data["state"][0], state.to(dtype), rtol=0, atol=0)
    assert_close(data["state"][1], torch.cat((next_h, next_z), -1).to(dtype), rtol=0, atol=0)


@pytest.mark.parametrize("predict_masks", [True, False])
def test_rollout_reuses_noop_fallback_and_ppo_weights(example, predict_masks):
    c, world, actor, critic, batch = example
    if not predict_masks:
        world = deepcopy(world)
        world.legal = None
    batch = deepcopy(batch)
    batch["avail_actions"][:, :, 0] = False
    batch["agent_mask"][:, :, -1] = False
    data = rollout(c, world, actor, critic, batch, generator())
    steps = 1 if predict_masks else c.horizon
    assert not batch["avail_actions"][:, :, 0].any()
    assert not data["legal"][:steps, :, 0].any()
    assert not data["action"][:steps, :, 0].any()
    assert not data["old"][:steps, :, 0].any()

    # Before any update the likelihood ratio is one. Only the actor excludes dead agents.
    logp = model.policy(actor, data["state"], data["legal"])
    entropy = -(logp.exp() * logp).sum(-1)
    expected = -mean(data["advantage"] + 0.01 * entropy, data["weight"] * data["live"])
    assert_close(actor_loss(actor, data), expected)
    loss = twohot(critic(data["state"], data["live"]), data["target"])
    assert_close(critic_loss(c, critic, data), mean(loss, data["weight"]))


def test_imagination_from_burn_in_keeps_valid_roots_and_masks_aligned(example):
    c, world, actor, critic, template = example
    c = replace(c, burn=4, length=64)
    batch = {k: v[torch.arange(c.sequence) % len(v)] for k, v in template.items()}
    batch["is_first"].zero_()
    batch["terminated"][0, 0] = True
    batch["truncated"][1, 0] = True
    batch["is_first"][3, 0] = True
    batch["agent_mask"][1, 1, 2] = False
    batch["avail_actions"][1, 1, 2] = torch.tensor([True, False, False, False])
    baseline = rollout(c, world, actor, critic, batch, generator())
    extended = replace(c, imagine_from_burn_in=True)
    data = rollout(extended, world, actor, critic, batch, generator())
    prefix = c.burn * c.batch_size
    assert baseline["state"].size(1) == 63 * c.batch_size
    assert data["state"].size(1) == 67 * c.batch_size
    for k in ("state", "legal", "live", "weight", "actor_weight"):
        assert torch.equal(data[k][0, prefix:], baseline[k][0])
    assert torch.equal(data["legal"][0], batch["avail_actions"][:-1].flatten(0, 1))
    assert data["weight"][0, :prefix, 0].tolist() == [0, 1, 0, 1, 0, 1, 1, 1]
    assert not data["weight"][:, [0, 2, 4]].any()
    assert not data["actor_weight"][:, 3, 2].any()


def test_burn_in_rollout_flag_leaves_replay_loss_and_gradients_unchanged(example):
    c, world, actor, critic, batch = example
    c = replace(
        c, burn=1, length=2, prediction="ema", dyn_weight=1, replay_weighting="one_step"
    )
    batch = dict(
        batch,
        rewards=torch.ones_like(batch["agent_mask"], dtype=torch.float32),
        logp=torch.zeros_like(batch["action"], dtype=torch.float32),
    )
    params = (*world.parameters(), *critic.parameters())

    def replay(config):
        rng = generator()
        loss, metrics = world_loss(config, world, critic, actor, world.encoder, batch, rng)
        return metrics, torch.autograd.grad(loss, params), rng.get_state()

    assert_close(replay(c), replay(replace(c, imagine_from_burn_in=True)), rtol=0, atol=0)


def test_dead_smac_observation_cannot_update_encoder_biases(example):
    _, world, *_ = example
    loss = world.encoder(torch.zeros(3, 5)).sum()
    assert loss == 0
    for grad in torch.autograd.grad(loss, world.encoder.parameters()):
        assert not grad.any()


@pytest.mark.parametrize("survives", [True, False])
def test_only_survivors_supervise_actions_beyond_stop(example, survives):
    c, world, actor, critic, batch = example
    c = replace(c, prediction="detached", replay_weighting="uniform")
    batch = deepcopy(batch)
    batch["rewards"] = torch.zeros_like(batch["agent_mask"], dtype=torch.float32)
    batch["agent_mask"][1:] = survives
    batch["avail_actions"][1:] = torch.tensor([not survives, survives, survives, False])
    loss, _ = world_loss(c, world, critic, actor, None, batch, generator())
    (grad,) = torch.autograd.grad(loss, world.legal[-1].bias)
    if survives:
        assert grad[0] < 0 and grad[1] < 0 and grad[2] > 0
    else:
        assert grad[0] > 0 and not grad[1:].any()


@pytest.mark.parametrize("team_dead", [False, True])
@torch.no_grad()
def test_both_imagined_actions_bootstrap_the_team_return(example, team_dead):
    class FixedHead(torch.nn.Module):
        def __init__(self, logits):
            super().__init__()
            self.logits = logits

        def forward(self, features):
            return self.logits.expand(*features.shape[:-1], -1)

    c, world, actor, critic, batch = example
    c = replace(c, horizon=1, gamma=0.8, imag_action_samples=2, deterministic_mask=True)
    world, critic = deepcopy(world), deepcopy(critic)
    agents, actions = batch["avail_actions"].shape[-2:]
    legal = torch.full((agents, actions - 1), -1.0)
    if not team_dead:
        legal[1:] = 1
    world.legal = FixedHead(legal)
    world.terminal = FixedHead(torch.zeros(1))
    rewards = torch.zeros(agents, model.BINS)
    rewards[0, model.BINS // 2 + 4] = 20
    world.reward = FixedHead(rewards)
    value = torch.zeros(model.BINS)
    value[model.BINS // 2 + 8] = 20
    critic.out = FixedHead(value)

    data = rollout(c, world, actor, critic, batch, generator())
    assert len(data["action"]) == 2
    assert (data["actor_weight"] > 0).all()
    expected = decode(rewards).mean()
    if not team_dead:
        expected += c.gamma * 0.5 * decode(value)
    assert_close(data["target"], twohot_target(expected.expand_as(data["action"])))


def test_team_death_stops_bootstrapping_and_future_loss_weights(example):
    c, world, actor, critic, batch = example
    c = replace(c, imag_action_samples=1)
    world = deepcopy(world)
    with torch.no_grad():
        # Force all living units to die in the first imagined transition.
        world.legal[-1].bias.fill_(-100.0)
        world.reward[-1].bias[130] = 20.0
    result = rollout(c, world, actor, critic, batch, generator())
    assert not result["live"][1:].any()
    assert not result["weight"][1:].any()
    # Include reward into death exactly once.
    expected = twohot_target(decode(world.reward[-1].bias))
    for actual, target in zip(result["target"], expected):
        assert_close(actual[0], target.expand_as(actual[0]), atol=2e-5, rtol=2e-5)


def test_actions_use_only_supplied_generator_and_obey_legal_mask(example):
    c, world, actor, _, batch = example
    shape = batch["action"].shape[1:]
    carry = model.initial(c, shape), torch.zeros(*shape, 4)
    legal = batch["avail_actions"][0].clone()
    legal[:, 0] = False
    args = c, world, actor, carry, batch["obs"][0], legal, batch["is_first"][0]
    before = torch.random.get_rng_state()
    first = model.act(*args, generator())
    second = model.act(*args, generator())
    assert torch.equal(before, torch.random.get_rng_state())
    assert_close(first, second, rtol=0, atol=0)
    action = first[1]
    assert not action[:, 0].any()
    assert (action[:, 1:] != 0).all()


def test_separate_attention_preserves_initial_outputs_and_routes_gradients(example):
    c, shared, actor, critic, batch = example
    split = replace(c, separate_attention=True)
    world, pi, value = model.initialize(split, (5,), 4, seed=42)
    expected = rollout(c, shared, actor, critic, batch, generator())
    actual = rollout(split, world, pi, value, batch, generator())
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    h = torch.randn(2, 3, c.hidden, generator=generator()).requires_grad_()
    action = model.onehot(batch["action"][1], 4)
    live = batch["agent_mask"][1, ..., 0]
    prediction, outcomes = model.predict(split, world, h, action, live)
    reference, features = model.predict(c, shared, h, action, live)
    assert torch.equal(reference, prediction) and torch.equal(features, outcomes)
    world.terminal(outcomes).sum().backward()
    assert all(p.grad is None for p in world.team.parameters())
    assert any(p.grad.norm() > 0 for p in world.outcome_team.parameters())
    assert h.grad.norm() > 0 and world.action_token.grad.norm() > 0
    world.zero_grad(set_to_none=True)
    pred, _ = model.predict(split, world, h, action, live)
    pred.square().mean().backward()
    assert all(p.grad is None for p in world.outcome_team.parameters())
    assert any(p.grad.norm() > 0 for p in world.team.parameters())
