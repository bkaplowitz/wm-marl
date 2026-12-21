"""Roll out from valid replay states and train the decentralized policy with PPO."""

import torch

from ..models.predictive import (
    advance,
    categorical,
    critic_logits,
    illegal_actions,
    masked_policy,
    observe,
    onehot,
    predict,
    read,
    sample,
    select,
)
from .losses import decode, returns, twohot, twohot_target
from .world import transitions


def imagined_mask(logits, alive, key, *, deterministic=False):
    """Only surviving units can act. In SMAC action zero is reserved for death."""
    # Consume the same draw in both modes to keep later policy and latent draws aligned.
    draw = torch.rand(logits.shape, device=logits.device, generator=key)
    allowed = logits >= 0 if deterministic else draw < logits.float().sigmoid()
    # STOP (1) is available exactly when alive. NO-OP (0) is its complement.
    live = alive & allowed[..., 0]
    return torch.cat((~live[..., None], allowed & live[..., None]), -1), live


@torch.no_grad()
def rollout(c, world, actor, target_critic, batch, key):
    post = observe(c, world, batch, key, roots_only=True)
    roots = slice(c.imagination_start, -1)
    valid = transitions(batch)[c.imagination_start :]
    h = post["h"].flatten(0, 1)
    z = post["z"].flatten(0, 1)
    legal = batch["avail_actions"][roots].flatten(0, 1)
    live = batch["agent_mask"][roots, ..., 0].flatten(0, 1)

    # Apply the replay no-op fallback once. Melting Pot keeps this mask throughout.
    illegal = illegal_actions(legal)

    # Store linear inputs in their autocast dtype, keeping the recurrent h and z in FP32.
    device = h.device.type
    dtype = torch.get_autocast_dtype(device) if torch.is_autocast_enabled(device) else h.dtype
    states = h.new_empty((c.horizon + 1, *h.shape[:-1], c.hidden + c.stochastic), dtype=dtype)
    features = h.new_empty((c.horizon, *h.shape), dtype=dtype)
    roster, history = [], []
    for t in range(c.horizon + 1):
        states[t, ..., : c.hidden].copy_(h)
        states[t, ..., c.hidden :].copy_(z)
        roster.append(live)
        if t == c.horizon:
            break
        if t and world.legal is not None:
            # A predicted SMAC mask always includes either STOP or NO-OP.
            illegal = ~legal
        logp = masked_policy(actor, states[t], illegal)
        action = categorical(logp, key)
        token = onehot(action, legal.shape[-1])
        h = advance(world, (h, z), token)
        predicted, outcome = predict(c, world, h, token, live)
        z = sample(read(c, world, predicted, h), key)
        history.append((legal, illegal, action, select(logp, action)))
        features[t].copy_(outcome)
        if world.legal is not None:
            legal, live = imagined_mask(
                world.legal(features[t]), live, key, deterministic=c.deterministic_mask
            )

    # Only the action mask affects the next step. Batch all other heads across time.
    roster = torch.stack(roster)
    legal, illegal, actions, old = map(torch.stack, zip(*history))
    rewards = decode(world.reward(features)).mean(-1, keepdim=True)
    end = world.terminal(features)[..., 0].float().sigmoid().mean(-1, keepdim=True)
    if world.legal is not None:
        # Keep the reward into team death but stop all later credit.
        end = torch.where(roster[1:].any(-1, keepdim=True), end, 1.0)
    values = decode(critic_logits(c, target_critic, states, roster))
    targets = returns(
        c,
        rewards,
        values,
        end,
        torch.zeros_like(end, dtype=torch.bool),
        torch.ones_like(end, dtype=torch.bool),
    )
    survival = torch.cat((torch.ones_like(end[:1]), 1 - end[:-1])).cumprod(0)
    weights = survival * valid.reshape(-1, 1)
    actor_weight = weights * roster[:-1]
    advantage = targets - values[:-1]
    axes = (0, 1)
    total = actor_weight.sum(axes).clamp_min(1)
    centered = advantage - (advantage * actor_weight).sum(axes) / total
    variance = (centered.square() * actor_weight).sum(axes) / total
    return dict(
        state=states[:-1],
        legal=legal,
        illegal=illegal,
        live=roster[:-1],
        action=actions,
        old=old,
        target=twohot_target(targets),
        weight=weights,
        actor_weight=actor_weight,
        actor_den=actor_weight.sum().clamp_min(1),
        value_den=weights.expand_as(advantage).sum().clamp_min(1),
        advantage=centered * (variance + 1e-8).rsqrt(),
    )


def actor_loss(actor, data):
    logp = masked_policy(actor, data["state"], data["illegal"])
    ratio = (select(logp, data["action"]) - data["old"]).exp()
    adv = data["advantage"]
    gain = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
    entropy = -(logp.exp() * logp).sum(-1)
    objective = (gain + 0.01 * entropy) * data["actor_weight"]
    return -(objective.sum() / data["actor_den"])


def critic_loss(c, critic, data):
    values = critic_logits(c, critic, data["state"], data["live"])
    return (twohot(values, data["target"]) * data["weight"]).sum() / data["value_den"]
