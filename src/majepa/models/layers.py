"""Seeded host initialization and shared network blocks."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class BinProjection(nn.Linear):
    """Keep small differences between opposite reward and value logits in FP32."""

    def forward(self, x):
        # Rounding the logits before decoding can amplify a one-bin error by exp(20).
        with torch.autocast(x.device.type, enabled=False):
            return F.linear(x.float(), self.weight, self.bias)


class Init:
    def __init__(self, seed, stream):
        self.rng = np.random.default_rng([seed, stream])

    def weight(self, *shape, scale=1.0):
        gain = np.float32(scale / math.sqrt(math.prod(shape[:-1])))
        return torch.from_numpy(self.rng.standard_normal(shape, dtype=np.float32) * gain)

    def linear(self, inputs, outputs, scale=1.0, *, bias=True, layer_type=nn.Linear):
        # Avoid even a temporary draw from PyTorch's global RNG.
        layer = layer_type(inputs, outputs, bias=bias, device="meta")
        weight = (
            self.weight(inputs, outputs, scale=scale) if scale else torch.zeros(inputs, outputs)
        )
        layer.weight = nn.Parameter(weight.T.contiguous())
        if bias:
            layer.bias = nn.Parameter(torch.zeros(outputs))
        return layer

    def mlp(
        self,
        inputs,
        width,
        layers,
        outputs=None,
        scale=1.0,
        activation=nn.SiLU,
        *,
        output_layer=nn.Linear,
    ):
        body = []
        for _ in range(layers):
            body.extend([self.linear(inputs, width), nn.LayerNorm(width), activation()])
            inputs = width
        if outputs:
            body.append(self.linear(inputs, outputs, scale, layer_type=output_layer))
        return nn.Sequential(*body)


class _PerUseCast(torch.autograd.Function):
    """Share a replay weight cast while accumulating each use's gradient in FP32."""

    @staticmethod
    def forward(ctx, weight, cached):
        return cached

    @staticmethod
    def backward(ctx, grad):
        return grad.float(), None


class Conditioned(nn.Module):
    """Split one affine map so all known replay inputs can be projected together."""

    def __init__(self, init, sizes, known, outputs):
        super().__init__()
        parts = list(init.weight(sum(sizes), outputs).split(sizes))
        self.context_weight = nn.Parameter(parts.pop(known).T.contiguous())
        self.bias = nn.Parameter(torch.zeros(outputs))
        self.weight = nn.Parameter(torch.cat(parts).T.contiguous())
        self.norm = nn.LayerNorm(outputs)

    def context(self, x):
        return F.linear(x, self.context_weight, self.bias)

    def replay_weight(self):
        """Prepare one detached cast for the current training sequence only."""
        device = self.weight.device.type
        if torch.is_grad_enabled() and torch.is_autocast_enabled(device):
            return self.weight.detach().T.to(torch.get_autocast_dtype(device))
        return None

    def forward(self, x, context, cached=None):
        weight = self.weight.T
        if cached is not None:
            # A shared differentiable cast would accumulate gradients in BF16.
            weight = _PerUseCast.apply(weight, cached)
        # Fuse addition of the known contribution into the recurrent matmul.
        y = torch.addmm(
            context.reshape(-1, context.size(-1)), x.reshape(-1, x.size(-1)), weight
        )
        return self.norm(y.view_as(context))


class Block(nn.Module):
    def __init__(self, init, dim, heads):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = init.linear(dim, 3 * dim, bias=False)
        self.out = init.linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.up = init.linear(dim, 4 * dim)
        self.down = init.linear(4 * dim, dim)

    def forward(self, x, mask):
        n, d = x.shape[-2:]
        qkv = self.qkv(self.norm1(x)).view(-1, n, 3, self.heads, d // self.heads)
        # Unbind before transposing so backward stacks gradients in projection order.
        q, k, v = (p.transpose(1, 2) for p in qkv.unbind(2))
        # A fully masked team contributes zero attention, including in backward.
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.out(attended.transpose(1, 2).reshape_as(x))
        return x + self.down(F.gelu(self.up(self.norm2(x))))


class Team(nn.Module):
    def __init__(self, init, dim, heads, depth):
        super().__init__()
        self.blocks = nn.ModuleList(Block(init, dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, live):
        mask = live.reshape(-1, 1, 1, live.shape[-1])
        for block in self.blocks:
            x = block(x, mask)
        return self.norm(x)
