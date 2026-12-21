"""MotionJEPA's DISReg adapted to live SMAC observation vectors."""

import torch
from torch import nn

from ..models.layers import Init
from .losses import _by_agent, _sigreg, mean


class DISReg(nn.Module):
    """Predict the encoded change in observation from adjacent real embeddings."""

    def __init__(self, c, obs_shape, seed):
        super().__init__()
        if len(obs_shape) != 1:
            raise ValueError("DISReg requires vector observations")
        self.projections = c.projections
        init = Init(seed, 6)
        self.diff_encoder = init.mlp(obs_shape[0], c.hidden, 2, c.embed, activation=nn.GELU)
        # An unchanged observation is a valid example. A seeded bias avoids
        # amplifying its gradient through two zero-variance layer norms.
        self.diff_encoder[0].bias = nn.Parameter(
            init.weight(c.hidden, scale=obs_shape[0] ** -0.5)
        )
        self.diff_predictor = init.mlp(2 * c.embed, c.hidden, 2, c.embed, activation=nn.GELU)

    def forward(self, embedding, obs, alive, valid, key):
        pairs = valid & alive[:-1] & alive[1:]
        delta = self.diff_encoder(obs[1:] - obs[:-1])
        predicted = self.diff_predictor(torch.cat((embedding[:-1], embedding[1:]), -1))
        # Both branches learn from this error. The joint predictor never sees the pair.
        mse = mean((predicted.float() - delta.float()).square().mean(-1), pairs)

        # Share one sketch across both branches to consume exactly the same RNG
        # stream as plain SIGReg. Pool live samples separately for each agent.
        with torch.autocast(embedding.device.type, enabled=False):
            d = torch.randn(
                embedding.size(-1), self.projections, device=embedding.device, generator=key
            )
            d = d / (d.norm(dim=0, keepdim=True) + 1e-6)
            x, mask, count = _by_agent(embedding, alive)
            static = _sigreg(x @ d, mask, count)
            x, mask, count = _by_agent(delta, pairs)
            motion = _sigreg(x @ d, mask, count)

        loss = 0.25 * static + 0.5 * mse + 2.0 * motion
        return loss, dict(static_sigreg=static, diff_prediction_mse=mse, diff_sigreg=motion)
