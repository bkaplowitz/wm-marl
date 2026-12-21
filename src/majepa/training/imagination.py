"""Roll out from valid replay states and train the decentralized policy with PPO."""

import torch
from torch.nn import functional as F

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


def sample_imagination_actions(logp, illegal, key):
    """Sample two legal actions and correct the second draw's joint marginal."""
    available = ~illegal
    multiple = available.sum(-1) > 1
    first = categorical(logp, key)

    conditional = logp.masked_fill(
        F.one_hot(first, logp.shape[-1]).bool(), -torch.inf
    )
    conditional = torch.where(multiple[..., None], conditional, logp)
    second = categorical(conditional, key)

    actions = logp.shape[-1]
    excluded = torch.eye(actions, dtype=torch.bool, device=logp.device)
    conditional_logits = logp.unsqueeze(-2).expand(*logp.shape[:-1], actions, actions)
    conditional_logits = conditional_logits.masked_fill(excluded, -torch.inf)
    conditional_logits = torch.where(
        multiple[..., None, None], conditional_logits, logp.unsqueeze(-2)
    )
    conditional_logp = conditional_logits.log_softmax(-1)
    second_marginal = torch.logsumexp(
        logp.unsqueeze(-1) + conditional_logp, dim=-2
    )
    log_weight = logp.gather(-1, second.unsqueeze(-1)) - second_marginal.gather(
        -1, second.unsqueeze(-1)
    )
    joint_weight = (log_weight.squeeze(-1) * multiple).sum(-1).exp()
    weights = joint_weight.unsqueeze(-1) * multiple
    second = torch.where(multiple, second, first)
    return first, second, weights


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
    alternative_states, alternative_lives, alternative_rewards = [], [], []
    alternative_ends, alternative_actions, alternative_old, alternative_weights = (
        [],
        [],
        [],
        [],
    )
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
        if c.imag_action_samples == 2:
            action, alternative_action, alternative_weight = sample_imagination_actions(
                logp, illegal, key
            )
        else:
            action = categorical(logp, key)
        source_h, source_z = h, z
        token = onehot(action, legal.shape[-1])
        h = advance(world, (h, z), token)
        predicted, outcome = predict(c, world, h, token, live)
        z = sample(read(c, world, predicted, h), key)
        history.append((legal, illegal, action, select(logp, action)))
        features[t].copy_(outcome)
        if c.imag_action_samples == 2:
            alt_token = onehot(alternative_action, legal.shape[-1])
            alt_h = advance(world, (source_h, source_z), alt_token)
            alt_predicted, alt_outcome = predict(c, world, alt_h, alt_token, live)
            alt_z = sample(read(c, world, alt_predicted, alt_h), key)
            alt_state = torch.cat((alt_h, alt_z), -1).to(dtype)
            if world.legal is None:
                alt_live = live
            else:
                _, alt_live = imagined_mask(
                    world.legal(alt_outcome),
                    live,
                    key,
                    deterministic=c.deterministic_mask,
                )
            alt_reward = decode(world.reward(alt_outcome))
            alt_end = world.terminal(alt_outcome)[..., 0].float().sigmoid().mean(
                -1, keepdim=True
            )
            if world.legal is not None:
                alt_end = torch.where(alt_live.any(-1, keepdim=True), alt_end, 1.0)
            alternative_states.append(alt_state)
            alternative_lives.append(alt_live)
            alternative_rewards.append(alt_reward)
            alternative_ends.append(alt_end)
            alternative_actions.append(alternative_action)
            alternative_old.append(select(logp, alternative_action))
            alternative_weights.append(alternative_weight)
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
    if c.imag_action_samples == 2:
        alt_states = torch.stack(alternative_states)
        alt_lives = torch.stack(alternative_lives)
        alt_next_values = decode(
            critic_logits(c, target_critic, alt_states, alt_lives)
        )
        alt_target = torch.stack(alternative_rewards) + (
            1 - torch.stack(alternative_ends)
        ) * alt_lives * alt_next_values
        alt_weight = torch.stack(alternative_weights)
        alt_actor_weight = weights * alt_weight * roster[:-1]
        states = torch.cat((states[:-1], states[:-1]), 0)
        legal = torch.cat((legal, legal), 0)
        illegal = torch.cat((illegal, illegal), 0)
        actions = torch.cat((actions, torch.stack(alternative_actions)), 0)
        old = torch.cat((old, torch.stack(alternative_old)), 0)
        live = torch.cat((roster[:-1], roster[:-1]), 0)
        targets = torch.cat((targets, alt_target), 0)
        advantage = torch.cat((advantage, alt_target - values[:-1]), 0)
        actor_weight = torch.cat((actor_weight, alt_actor_weight), 0)
        primary_weights = weights.expand_as(targets[: len(weights)])
        weights = torch.cat((primary_weights, weights * alt_weight), 0)
    else:
        states = states[:-1]
        live = roster[:-1]
    axes = (0, 1)
    total = actor_weight.sum(axes).clamp_min(1)
    centered = advantage - (advantage * actor_weight).sum(axes) / total
    variance = (centered.square() * actor_weight).sum(axes) / total
    return dict(
        state=states,
        legal=legal,
        illegal=illegal,
        live=live,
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
