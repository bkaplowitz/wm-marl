"""Replay losses. An action and reward in row t+1 belong to the transition out of t."""

import torch
from torch.nn import functional as F

from ..models.predictive import (
    critic_logits,
    observe,
    policy,
    predict,
    predict_two_step,
    read,
    select,
)
from .losses import (
    decode,
    embedding_std,
    importance,
    mean,
    one_step_importance,
    regularize,
    representation,
    returns,
    twohot,
)


def transitions(data):
    return ~(data["terminated"][:-1] | data["truncated"][:-1] | data["is_first"][1:])


def world_loss(c, world, critic, actor, target, batch, key):
    post = observe(c, world, batch, key)
    post = {k: v[c.burn :] for k, v in post.items()}
    data = {k: v[c.burn :] for k, v in batch.items()}
    alive = data["agent_mask"][..., 0]
    valid = transitions(data)
    active = valid & alive[:-1]
    h = post["h"][1:]
    pred, features = predict(c, world, h, post["action"][1:], alive[:-1])
    need_prior = c.two_step or c.dyn_weight != 0 or c.rep_weight != 0
    prior = read(c, world, pred, h) if need_prior else None
    second = None
    if c.two_step:
        # Both transitions must be real and the agent alive at each departure.
        second = predict_two_step(c, world, post, prior, alive), active[:-1] & active[1:]
    with torch.no_grad():
        slow = target(data["obs"][1:]) if target is not None else None
    jepa, metrics = representation(
        pred,
        slow,
        post["embedding"][1:],
        post["probs"][1:],
        prior,
        active,
        prediction=c.prediction,
        dyn_weight=c.dyn_weight,
        rep_weight=c.rep_weight,
        second=second,
    )
    if c.regularizer == "disreg":
        reg, details = world.disreg(post["embedding"], data["obs"], alive, valid, key)
        metrics.update(details)
    else:
        reg = regularize(
            c.regularizer, post["embedding"], alive, key, c.projections, first=data["is_first"]
        )

    terminal = data["terminated"][1:]
    timeout = data["truncated"][1:]
    rewards = data["rewards"][1:, ..., 0]
    reward_loss = mean(twohot(world.reward(features), rewards), valid)
    logits = world.terminal(features)[..., 0]
    end = F.binary_cross_entropy_with_logits(
        logits.float(), terminal.float().expand_as(logits), reduction="none"
    )
    end_loss = mean(end, valid)
    legal_loss = end_loss.new_zeros(())
    if world.legal is not None:
        legal = F.binary_cross_entropy_with_logits(
            world.legal(features).float(),
            data["avail_actions"][1:, ..., 1:].float(),
            reduction="none",
        )
        stop_loss = legal[..., 0]
        legal_loss = mean(torch.where(alive[1:], legal.sum(-1), stop_loss), active)

    # All variants train the critic and representation on the same detached
    # multi-step team returns. Keep the replay weighting separate from PPO.
    states = torch.cat((post["h"], post["z"]), -1)
    values = critic_logits(c, critic, states, alive)
    with torch.no_grad():
        team = rewards.mean(-1, keepdim=True)
        targets = returns(c, team, decode(values), terminal, timeout, valid)
    errors = twohot(values[:-1], targets)
    # Replaying a history draws fresh latents. Uniform regression avoids
    # treating those draws as evidence of a change in the collection policy.
    if c.replay_weighting != "uniform":
        with torch.no_grad():
            current = policy(actor, states[:-1], data["avail_actions"][:-1])
            delta = select(current, data["action"][1:]) - data["logp"][1:]
            joint = torch.where(active, delta, 0.0).sum(-1, keepdim=True)
            if c.replay_weighting == "one_step":
                weights = one_step_importance(joint, valid)
            else:
                weights = importance(joint, terminal | timeout, valid)
        errors = errors * weights
    replay_value = mean(errors, valid)
    penalty = c.reg_weight * reg
    total = jepa + penalty + reward_loss + end_loss + legal_loss + replay_value
    if c.regularizer != "none":
        metrics[c.regularizer] = reg
    metrics.update(
        world=total,
        regularization=penalty,
        embedding_std=embedding_std(post["embedding"], alive),
        reward=reward_loss,
        termination=end_loss,
        availability=legal_loss,
        replay_value=replay_value,
    )
    return total, {k: v.detach() for k, v in metrics.items()}
