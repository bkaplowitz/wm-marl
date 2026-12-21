"""MotionJEPA vector ablation and its isolation from the main learner."""

import pytest
import torch

from majepa.config import Config
from majepa.training.disreg import DISReg
from majepa.training.losses import regularize


def inputs():
    c = Config(hidden=16, embed=8, projections=5)
    rng = torch.Generator().manual_seed(7)
    shape = (5, 2, 3)
    obs = torch.randn(*shape, 6, generator=rng)
    emb = torch.randn(*shape, c.embed, generator=rng)
    alive = torch.ones(*shape, dtype=torch.bool)
    valid = torch.ones(4, 2, 1, dtype=torch.bool)
    return c, emb, obs, alive, valid


def test_disreg_matches_live_pairs_and_preserves_the_sigreg_random_stream():
    c, emb, obs, alive, valid = inputs()
    alive[2:, 0, 0] = False
    alive[:, :, 2] = False
    valid[1, 1] = False
    before = torch.random.get_rng_state()
    reg = DISReg(c, (6,), 18)
    key = torch.Generator().manual_seed(19)
    loss, parts = reg(emb, obs, alive, valid, key)
    assert torch.equal(before, torch.random.get_rng_state())
    rng = torch.Generator().manual_seed(19)
    static = regularize("sigreg", emb, alive, rng, c.projections)
    assert torch.equal(rng.get_state(), key.get_state())
    assert torch.equal(static, parts["static_sigreg"])
    live = valid & alive[1:] & alive[:-1]
    diff = reg.diff_encoder(obs[1:] - obs[:-1])
    motion = regularize("sigreg", diff, live, rng.manual_seed(19), c.projections)
    pred = reg.diff_predictor(torch.cat((emb[:-1][live], emb[1:][live]), -1))
    mse = (pred - diff[live]).square().mean()
    torch.testing.assert_close(loss, 0.25 * static + 2 * motion + 0.5 * mse)


def test_only_live_within_episode_pairs_train_both_difference_branches():
    c, emb, obs, alive, valid = inputs()
    reg = DISReg(c, (6,), 18)
    # A single live pair. Exclude reset boundaries and both directions of death.
    valid.zero_()
    valid[2, 0] = True
    alive[2, 0, 1] = False
    alive[3, 0, 2] = False
    emb.requires_grad_()
    obs.requires_grad_()
    _, parts = reg(emb, obs, alive, valid, torch.Generator().manual_seed(19))
    parts["diff_prediction_mse"].backward()
    for layer in (reg.diff_predictor, reg.diff_encoder):
        assert layer[0].weight.grad.norm() > 0
    expected = torch.zeros_like(alive)
    expected[2:4, 0, 0] = True
    for x in (obs, emb):
        assert torch.equal(x.grad.abs().sum(-1) > 0, expected)


@pytest.mark.parametrize("case", ["dead", "reset", "stationary"])
def test_disreg_handles_empty_and_stationary_transitions(case):
    c, emb, obs, alive, valid = inputs()
    reg = DISReg(c, (6,), 18)
    if case == "dead":
        alive.zero_()
    elif case == "reset":
        valid.zero_()
    else:
        obs[:] = 1.0
    loss, parts = reg(emb.requires_grad_(), obs, alive, valid, torch.Generator().manual_seed(4))
    loss.backward()
    assert all(p.grad.isfinite().all() for p in reg.parameters())
    if case == "stationary":
        assert parts["diff_sigreg"] > 0
        assert parts["diff_prediction_mse"] > 0
    else:
        assert parts["diff_sigreg"] == parts["diff_prediction_mse"] == 0
        assert all(not p.grad.any() for p in reg.parameters())
        assert (loss == 0) == (case == "dead")


def test_disreg_rejects_images():
    with pytest.raises(ValueError, match="vector"):
        DISReg(Config(), (44, 44, 3), 0)
