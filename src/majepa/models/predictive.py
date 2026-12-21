"""Agent-local execution and a single action-conditioned joint world model."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from .layers import BinProjection, Conditioned, Init, Team

BINS = 255


class VectorEncoder(nn.Module):
    def __init__(self, init, inputs, embed):
        super().__init__()
        self.net = init.mlp(inputs, embed, 2, embed, activation=nn.GELU)

    def forward(self, obs):
        # SMAC reserves all-zero observations for dead units. Suppress their
        # bias gradients, which would be amplified by the two layer norms.
        x = self.net(obs.sign() * obs.abs().log1p())
        return x.masked_fill(~obs.any(-1, keepdim=True), 0.0)


class ImageEncoder(nn.Module):
    def __init__(self, init, embed):
        super().__init__()
        self.weights = nn.ParameterList()
        self.norms = nn.ModuleList()
        channels = (3, 64, 96, 128, 128)
        for i, o in zip(channels, channels[1:]):
            self.weights.append(init.weight(4, 4, i, o).permute(3, 2, 0, 1))
            self.norms.append(nn.LayerNorm(o))
        self.out = init.linear(512, embed)

    def forward(self, obs):
        x = obs.reshape(-1, 44, 44, 3).float() / 255.0 - 0.5
        for weight, norm in zip(self.weights, self.norms):
            x = F.conv2d(x.movedim(-1, 1), weight, stride=2, padding=1)
            x = F.gelu(norm(x.movedim(1, -1)))
        return self.out(x.reshape(*obs.shape[:-3], 512))


class Reader(nn.Module):
    def __init__(self, init, c):
        super().__init__()
        self.input = Conditioned(init, (c.embed, c.hidden), 0, c.embed)
        self.net = init.mlp(c.embed, c.embed, 1, c.stochastic)

    def forward(self, h, context, cached=None):
        return self.net(F.silu(self.input(h, context, cached)))


class World(nn.Module):
    def __init__(self, c, obs_shape, actions, seed):
        super().__init__()
        enc, local, joint, outcome = (Init(seed, i) for i in range(4))
        e, h = c.embed, c.hidden
        if len(obs_shape) == 1:
            self.encoder = VectorEncoder(enc, obs_shape[0], e)
        elif tuple(obs_shape) == (44, 44, 3):
            self.encoder = ImageEncoder(enc, e)
        else:
            raise ValueError(f"Unsupported local observation shape {obs_shape}")
        self.latent = local.mlp(c.stochastic, e, 1)
        self.action = local.mlp(actions, e, 1)
        self.gru = Conditioned(local, (e, e, h), 1, 3 * h)
        self.reader = Reader(local, c)
        self.action_token = nn.Parameter(joint.weight(actions, h))
        self.team = Team(joint, h, c.heads, c.depth)
        # Identical initial predictions and RNG streams in the attention ablation.
        self.outcome_team = deepcopy(self.team) if c.separate_attention else None
        self.predict = joint.linear(h, e)
        self.reward = outcome.mlp(h, e, 2, BINS, 0.0, output_layer=BinProjection)
        self.terminal = outcome.mlp(h, e, 2, 1)
        self.legal = outcome.mlp(h, e, 2, actions - 1) if len(obs_shape) == 1 else None
        if c.regularizer == "disreg":
            from ..training.disreg import DISReg

            self.disreg = DISReg(c, obs_shape, seed)


class Critic(nn.Module):
    def __init__(self, c, init):
        super().__init__()
        self.base = init.mlp(c.hidden + c.stochastic, c.width, 2)
        self.team = Team(init, c.width, c.heads, 1)
        self.out = init.mlp(c.width, c.width, 1, BINS, 0.0, output_layer=BinProjection)

    def forward(self, features, live):
        return self.out(self.team(self.base(features), live))


def initialize(c, obs_shape, actions, seed):
    """Independent parameter streams keep the actor fixed when the encoder changes."""
    world = World(c, obs_shape, actions, seed)
    actor = Init(seed, 4).mlp(c.hidden + c.stochastic, c.width, 2, actions, 0.01)
    return world, actor, Critic(c, Init(seed, 5))


def initial(c, shape, device="cpu"):
    return torch.zeros(*shape, c.hidden, device=device), torch.zeros(
        *shape, c.stochastic, device=device
    )


def _advance(world, h, z, context, cached=None):
    x = torch.cat((world.latent(z), h), -1)
    u, r, v = world.gru(x, context, cached).float().chunk(3, -1)
    return torch.lerp(h, torch.tanh(r.sigmoid() * v), u.sigmoid())


def advance(world, state, onehot):
    return _advance(world, *state, world.gru.context(world.action(onehot)))


def _read(c, world, h, context, cached=None):
    logits = world.reader(h, context, cached).view(*h.shape[:-1], c.factors, c.classes)
    return 0.99 * logits.softmax(-1, dtype=torch.float32) + 0.01 / c.classes


def read(c, world, e, h):
    return _read(c, world, h, world.reader.input.context(e))


def onehot(action, classes):
    out = torch.zeros(*action.shape, classes, device=action.device)
    return out.scatter_(-1, action.long().unsqueeze(-1), 1.0)


def categorical(logits, generator=None):
    # Exponential race avoids multinomial's host synchronization during capture.
    noise = torch.empty_like(logits, dtype=torch.float32).exponential_(generator=generator)
    return (logits - noise.log_()).argmax(-1)


class _Sample(torch.autograd.Function):
    """Categorical draw with a straight-through gradient for the probabilities."""

    @staticmethod
    def forward(ctx, probs, noise):
        index = (probs / noise).argmax(-1)
        return onehot(index, probs.size(-1))

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def _draw(probs, noise):
    return _Sample.apply(probs, noise).flatten(-2)


def sample(probs, generator=None):
    return _draw(probs, torch.empty_like(probs).exponential_(generator=generator))


def predict(c, world, h, onehot, live):
    """h is already advanced by the departure action. No arrival input enters here."""
    tokens = h + onehot @ world.action_token
    features = world.team(tokens, live)
    outcomes = features if world.outcome_team is None else world.outcome_team(tokens, live)
    return world.predict(features), outcomes


def predict_two_step(c, world, post, prior, live):
    """Use the predicted state at t+1 and the recorded action leading to t+2."""
    # Reuse the random variates, never the posterior conditioned on the next observation.
    z = _draw(prior[:-1], post["noise"][1:-1])
    h = _advance(world, post["h"][1:-1], z, post["action_context"][2:])
    return predict(c, world, h, post["action"][2:], live[1:-1])[0]


def filter_step(c, world, state, e, action, first, generator=None):
    h = advance(world, state, action).masked_fill(first.unsqueeze(-1), 0.0)
    probs = read(c, world, e, h)
    return (h, sample(probs, generator)), probs


def observe(c, world, batch, generator=None, *, roots_only=False):
    """Filter replay, optionally returning only h and z at imagination starts."""
    emb = world.encoder(batch["obs"])
    action = onehot(batch["action"], batch["avail_actions"].shape[-1])
    action_context = world.gru.context(world.action(action))
    actions = action_context.unbind(0)
    inputs = world.reader.input.context(emb).unbind(0)
    gru_weight = world.gru.replay_weight()
    reader_weight = world.reader.input.replay_weight()
    reset = batch["is_first"].unsqueeze(-1)
    # Keep projection shapes and random draws identical even if we skip the last step.
    noise = torch.empty(*emb.shape[:-1], c.factors, c.classes, device=emb.device)
    noise.exponential_(generator=generator)
    h = torch.zeros(*emb.shape[1:-1], c.hidden, device=emb.device)
    z = None
    start, stop = (c.imagination_start, len(emb) - 1) if roots_only else (0, len(emb))
    histories, samples, distributions = [], [], []
    for t in range(stop):
        # Always start the replay window with zero history.
        if t:
            h = _advance(world, h, z, actions[t], gru_weight).masked_fill_(reset[t], 0.0)
        probs = _read(c, world, h, inputs[t], reader_weight)
        z = _draw(probs, noise[t])
        if t >= start:
            histories.append(h)
            samples.append(z)
        if not roots_only:
            distributions.append(probs)
    post = dict(h=torch.stack(histories), z=torch.stack(samples))
    if not roots_only:
        post.update(probs=torch.stack(distributions), embedding=emb, action=action)
        if c.two_step:
            post.update(noise=noise, action_context=action_context)
    return post


def illegal_actions(available):
    illegal = ~available.bool()
    # A missing predicted SMAC mask must never produce a uniform illegal action.
    illegal[..., 0] &= ~illegal.all(-1)
    return illegal


def masked_policy(actor, features, illegal):
    logits = actor(features).float().masked_fill(illegal, -1e9)
    return logits.log_softmax(-1)


def policy(actor, features, available):
    return masked_policy(actor, features, illegal_actions(available))


def critic_logits(c, critic, features, live):
    return critic(features, live)


def select(logp, action):
    # Deterministic gather backward dispatches scatter_add, which synchronizes
    # CUDA during graph capture. NLL selects one log probability per row directly.
    cost = F.nll_loss(
        logp.reshape(-1, logp.shape[-1]), action.long().flatten(), reduction="none"
    )
    return -cost.reshape(action.shape)


@torch.no_grad()
def act(c, world, actor, carry, obs, available, first, generator=None, evaluation=False):
    state, previous = carry
    e = world.encoder(obs)
    state, _ = filter_step(c, world, state, e, previous, first, generator)
    logp = policy(actor, torch.cat(state, -1), available)
    action = logp.argmax(-1) if evaluation else categorical(logp, generator)
    return (state, onehot(action, available.shape[-1])), action, select(logp, action)
