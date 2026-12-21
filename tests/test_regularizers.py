"""Check reductions against individual live samples, independent of replay padding."""

from statistics import NormalDist

import numpy as np
import pytest
import torch

from majepa import cli
from majepa.config import REGULARIZERS, Config
from majepa.training.losses import embedding_std, regularize


def reference(kind, x, d):
    if kind == "none":
        return 0.0
    if kind == "vcreg":
        cov = np.cov(x, rowvar=False)
        var = np.maximum(1 - np.sqrt(cov.diagonal() + 1e-4), 0).mean()
        np.fill_diagonal(cov, 0)
        return 25 * var + (cov**2).sum() / x.shape[-1]
    if kind == "svreg":
        std = np.sqrt((x @ d).var(axis=0, ddof=1) + 1e-6)
        return np.square(np.maximum(1 - std, 0)).mean()
    if kind == "visreg":
        std = x.std(axis=0).clip(1e-6)
        shape = np.sort(((x - x.mean(0)) / std) @ d, axis=0)
        q = [NormalDist().inv_cdf(i / (len(x) + 1)) for i in range(1, len(x) + 1)]
        return np.mean(x.mean(0) ** 2) + np.mean((std - 1) ** 2) + np.mean((shape.T - q) ** 2)
    t = np.linspace(0, 3, 17)
    normal = np.exp(-0.5 * t**2)
    char = np.exp(1j * (x @ d)[..., None] * t).mean(0)
    trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return 2 * len(x) * trapezoid(abs(char - normal) ** 2 * normal, t).mean()


@pytest.mark.parametrize("kind", [k for k in REGULARIZERS if k not in ("tcsigreg", "disreg")])
def test_masked_regularizer_matches_reference_and_blocks_padding_gradients(kind):
    key = torch.Generator().manual_seed(12)
    x = np.random.default_rng(11).normal(size=(3, 2, 3, 6)).astype(np.float32)
    valid = np.ones(x.shape[:-1], bool)
    valid[0, :, 0] = valid[:, :, 2] = False
    x[~valid] = 123
    d = torch.randn(6, 13, generator=key).numpy()
    next_draw = torch.rand(4, generator=key)
    d = d / (np.linalg.norm(d, axis=0, keepdims=True) + 1e-6)
    want = np.mean([reference(kind, x[:, :, i][valid[:, :, i]], d) for i in (0, 1)])

    def fn(z, m):
        z = torch.from_numpy(z).requires_grad_()
        loss = regularize(kind, z, torch.from_numpy(m), key.manual_seed(12), 13)
        if kind == "none":
            assert not loss.requires_grad
            return loss.item(), np.zeros_like(x)
        loss.backward()
        return loss.item(), z.grad.numpy()

    loss, grad = fn(x, valid)
    assert torch.equal(torch.rand(4, generator=key), next_draw)
    np.testing.assert_allclose(loss, want, rtol=2e-5, atol=1e-6)
    np.testing.assert_array_equal(grad[~valid], 0)
    assert bool(np.any(grad)) == (kind != "none")
    empty = np.zeros_like(valid)
    for mask in (empty, valid, valid & (np.arange(6).reshape(3, 2, 1) == 4)):
        loss, grad = fn(np.zeros_like(x), mask)
        assert np.isfinite(loss) and np.isfinite(grad).all()
        if not mask.any():
            assert loss == 0
            np.testing.assert_array_equal(grad, 0)


def test_tcsigreg_centers_each_live_window_and_tests_positions_separately():
    key = torch.Generator().manual_seed(29)
    x = torch.randn(10, 2, 3, 6, generator=key, requires_grad=True)
    valid = torch.ones(x.shape[:-1], dtype=torch.bool)
    valid[1, 0, 0] = False
    valid[:, :, 2] = False
    first = torch.zeros(10, 2, 1, dtype=torch.bool)
    first[0], first[4, 1], first[6, 0] = True, True, True
    d = torch.randn(6, 13, generator=key.manual_seed(12)).numpy()
    d /= np.linalg.norm(d, axis=0, keepdims=True) + 1e-6
    next_draw = torch.rand(4, generator=key)

    loss = regularize("tcsigreg", x, valid, key.manual_seed(12), 13, first=first)
    loss.backward()
    assert torch.equal(torch.rand(4, generator=key), next_draw)

    # (window start, batch) by agent. Discard incomplete or interrupted windows.
    windows = [[(0, 1), (4, 1)], [(0, 0), (0, 1), (4, 1)]]
    used = torch.zeros_like(valid)
    expected = []
    for i, rows in enumerate(windows):
        blocks = np.stack([x.detach().numpy()[t : t + 4, b, i] for t, b in rows])
        blocks -= blocks.mean(1, keepdims=True)
        expected.extend(reference("sigreg", blocks[:, j], d) for j in range(4))
        for t, b in rows:
            used[t : t + 4, b, i] = True
            assert x.grad[t : t + 4, b, i].sum(0).abs().max() < 1e-6
    np.testing.assert_allclose(loss.item(), np.mean(expected), rtol=2e-5, atol=1e-6)
    assert x.grad[used].abs().sum() > 0
    assert not x.grad[~used].any()


@pytest.mark.parametrize("length", [3, 8])
def test_tcsigreg_handles_no_complete_live_windows(length):
    x = torch.ones(length, 1, 2, 3, requires_grad=True)
    valid = torch.full(x.shape[:-1], length < 4, dtype=torch.bool)
    loss = regularize("tcsigreg", x, valid, torch.Generator(), 5)
    loss.backward()
    assert loss == 0 and not x.grad.any()


def test_spread_is_within_live_agents_and_ignores_masked_padding():
    features = torch.tensor([[[[1.0], [7.0]]], [[[1.0], [7.0]]], [[[42.0], [42.0]]]])
    valid = torch.ones(features.shape[:-1], dtype=torch.bool)
    valid[-1] = False
    assert embedding_std(features, valid) == 0
    features[0, 0, 0, 0] = 5
    assert embedding_std(features, valid) == 1
    assert embedding_std(features, ~valid) == 0


def test_default_and_ablation_cli(tmp_path, monkeypatch):
    from majepa import runner

    calls = []
    monkeypatch.setattr(cli, "_runtime", lambda: runner)
    monkeypatch.setattr(runner, "train", lambda args, c: calls.append(c))
    args = ["--map", "protoss_5_vs_5", "--root", str(tmp_path / "test")]
    cli.train(args)
    assert calls[-1].regularizer == "sigreg" and calls[-1].reg_weight == 0.05
    for name, weight in REGULARIZERS.items():
        cli.train([*args, "--regularizer", name])
        assert calls[-1].regularizer == name and calls[-1].reg_weight == weight
    cli.train([*args, "--reg-weight", "0.002"])
    assert calls[-1].reg_weight == 0.002
    for bad in (0, -1, np.inf, np.nan):
        with pytest.raises(ValueError):
            Config(reg_weight=bad)
    with pytest.raises(ValueError):
        Config(regularizer="none", reg_weight=1)
