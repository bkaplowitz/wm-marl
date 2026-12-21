"""Stable targets and live-agent embedding losses for replay and imagination."""

import math
from functools import cache

import numpy as np
import torch
from torch.autograd.function import once_differentiable
from torch.nn import functional as F

from ..models.predictive import BINS


@cache
def _support(device):
    # Use identical bin centers on all devices. Warmup caches these before capture.
    half = np.expm1(np.linspace(0, 20, BINS // 2 + 1)).astype(np.float32)
    return torch.from_numpy(np.concatenate((-half[:0:-1], half))).to(device)


def decode(logits):
    """Subtract opposite probabilities before multiplying by large bin values."""
    half = BINS // 2
    p = logits.float().softmax(-1)
    diff = p[..., half + 1 :] - p[..., :half].flip(-1)
    return (diff * _support(logits.device)[half + 1 :]).sum(-1)


@torch.no_grad()
def twohot_target(target):
    """Find neighbors in symlog space and interpolate in reward space."""
    bins = _support(target.device)
    target = target.float().clamp(bins[0], bins[-1])
    pos = target.sign() * target.abs().log1p() * ((BINS // 2) / 20)
    left = (pos.floor().long() + BINS // 2).clamp_(0, BINS - 2)
    indices = torch.stack((left, left + 1), -1)
    lo, hi = bins[indices].unbind(-1)
    weight = ((target - lo) / (hi - lo)).clamp_(0, 1)
    return indices, weight


class _Neighbors(torch.autograd.Function):
    """Gather both distinct bins with one dense gradient and no CUDA scatter-add."""

    @staticmethod
    def forward(ctx, logp, indices):
        ctx.save_for_backward(indices)
        ctx.shape = logp.shape
        return logp.gather(-1, indices)

    @staticmethod
    def backward(ctx, grad):
        (indices,) = ctx.saved_tensors
        dense = grad.new_zeros(ctx.shape)
        # Amax on a single contribution is a deterministic write during graph capture.
        # Adding zero matches the signed zeros from summing two separate NLL gradients.
        dense.scatter_reduce_(-1, indices, grad + 0.0, "amax", include_self=False)
        return dense, None


def twohot(logits, target):
    indices, weight = target if isinstance(target, tuple) else twohot_target(target)
    lo, hi = _Neighbors.apply(logits.float().log_softmax(-1), indices).unbind(-1)
    return -((1 - weight) * lo + weight * hi)


def mean(x, valid):
    weight = valid.float().expand_as(x)
    return (x * weight).sum() / weight.sum().clamp_min(1)


def _by_agent(embedding, valid):
    x = embedding.float().movedim(2, 0).flatten(1, 2)
    mask = valid.movedim(2, 0).flatten(1, 2)
    return x, mask, mask.sum(1, dtype=torch.float32)


@torch.no_grad()
def embedding_std(embedding, valid):
    """Mean within-agent feature spread. Different constant agent IDs still score zero."""
    x, mask, count = _by_agent(embedding, valid)
    centered, _ = _center(x, mask, count)
    var = centered.square().sum(1) / count.clamp_min(1)[:, None]
    return mean(var.sqrt().mean(-1), count > 1)


def _tc_windows(embedding, valid, first):
    """TC-LeWM, Appendix A.1. Each window position has its own batch per agent."""
    n = len(embedding) // 4
    x = embedding[: 4 * n].float().unflatten(0, (n, 4))
    live = valid[: 4 * n].unflatten(0, (n, 4)).all(1)
    if first is not None:
        # A reset at the first position starts a valid window.
        live = live & ~first[: 4 * n].unflatten(0, (n, 4))[:, 1:].any(1)
    residual = (x - x.mean(1, keepdim=True)).masked_fill(~live[:, None, ..., None], 0.0)
    # [window, batch, position × agent, feature] keeps the EP tests separate.
    return residual.transpose(1, 2).flatten(2, 3), live.repeat(1, 1, 4)


def regularize(kind, embedding, valid, key, projections, *, first=None):
    """One penalty per agent over live replay rows. Keep distribution statistics in FP32."""
    # Keep later imagination and posterior draws aligned across regularizer ablations.
    d = torch.randn(embedding.shape[-1], projections, device=embedding.device, generator=key)
    if kind == "none":
        return embedding.new_zeros((), dtype=torch.float32)
    with torch.autocast(embedding.device.type, enabled=False):
        if kind == "tcsigreg":
            if len(embedding) < 4:
                return embedding[:0].float().sum()
            embedding, valid = _tc_windows(embedding, valid, first)
        x, mask, count = _by_agent(embedding, valid)
        if kind == "vcreg":
            return _vcreg(x, mask, count)

        d = d / (d.norm(dim=0, keepdim=True) + 1e-6)
        if kind == "svreg":
            centered, _ = _center(x @ d, mask, count)
            var = centered.square().sum(1) / (count - 1).clamp_min(1)[:, None]
            penalty = F.relu(1 - (var + 1e-6).sqrt()).square()
            return mean(penalty.mean(-1), count > 1)
        if kind == "visreg":
            return _visreg(x, mask, count, d)
        if kind in ("sigreg", "tcsigreg"):
            return _sigreg(x @ d, mask, count)
        raise ValueError(f"Unknown regularizer: {kind}")


def _vcreg(x, mask, count):
    centered, _ = _center(x, mask, count)
    cov = centered.transpose(1, 2) @ centered / (count - 1).clamp_min(1)[:, None, None]
    diagonal = cov.diagonal(dim1=1, dim2=2)
    variance = F.relu(1 - (diagonal + 1e-4).sqrt()).mean(-1)
    off = cov.masked_fill(torch.eye(x.shape[-1], device=x.device, dtype=torch.bool), 0.0)
    return mean(25 * variance + off.square().sum((-1, -2)) / x.shape[-1], count > 1)


def _visreg(x, mask, count, d):
    # Match each live empirical distribution to normal quantiles i / (n + 1).
    centered, mu = _center(x, mask, count)
    n = count.clamp_min(1)[:, None]
    std = (centered.square().sum(1) / n).clamp_min(1e-12).sqrt()
    scale = (std - 1).square().mean(-1) + mu.square().mean((1, 2))
    projected = (centered / std[:, None].detach()) @ d
    ordered = projected.masked_fill(~mask[..., None], torch.inf).sort(dim=1, stable=True).values
    rank = torch.arange(1, x.shape[1] + 1, device=x.device)[None, :]
    live = rank <= count[:, None]
    target = torch.special.ndtri(torch.where(live, rank / (n + 1), 0.5))
    diff = torch.where(live[..., None], ordered, 0.0) - target[..., None]
    shape = (diff.square().sum(1) / n).mean(-1)
    return mean(scale + shape, count > 1)


@cache
def _cuda_product(device):
    """Compile during eager warmup. Round each operation as in the unfused backward."""
    try:
        from torch.cuda.jiterator import _create_jit_fn

        product = _create_jit_fn(
            """template <typename T>
            T sigreg_product(T re, T im, T dre, T dimag, T freq) {
                float a = __fmul_rn(dimag, re);
                float b = __fmul_rn(dre, im);
                return __fmul_rn(__fsub_rn(a, b), freq);
            }"""
        )
        # Some builds provide the Python wrapper but lack the kernel compiler.
        x = torch.zeros(1, device=device, dtype=torch.float32)
        product(x, x, x, x, x)
    except (ImportError, AttributeError, OSError, RuntimeError):
        return None
    return product


class _Moments(torch.autograd.Function):
    """Reuse the masked cosine and sine in backward instead of recomputing them."""

    @staticmethod
    def forward(ctx, projected, mask, freq):
        phase = projected[..., None] * freq
        live = mask[..., None, None]
        re = phase.cos().mul_(live)
        im = phase.sin_().mul_(live)
        ctx.save_for_backward(re, im, freq)
        return re.sum(1), im.sum(1)

    @staticmethod
    @once_differentiable
    def backward(ctx, dre, dimag):
        re, im, freq = ctx.saved_tensors
        dre, dimag = dre[:, None], dimag[:, None]
        fuse = re.is_cuda and re.dtype == torch.float32 and torch.version.cuda is not None
        product = _cuda_product(re.device) if fuse else None
        if product is None:
            grad = (dimag * re).sub_(dre * im).mul_(freq)
        else:
            grad = product(re, im, dre, dimag, freq)
        return grad.sum(-1), None, None


def _sigreg(projected, mask, count):
    # The t=0 discrepancy is exactly zero for every live distribution.
    t = torch.arange(1, 17, device=projected.device, dtype=torch.float32) * (3 / 16)
    normal = (-0.5 * t.square()).exp()
    weights = normal * torch.where(t == 3, 3 / 16, 6 / 16)
    norm = count.clamp_min(1)[:, None, None]
    re, im = _Moments.apply(projected, mask, t)
    re, im = re / norm, im / norm
    errors = (((re - normal).square() + im.square()) @ weights).mean(-1)
    return mean(errors * count, count > 0)


def _center(x, mask, count):
    live = mask[..., None]
    mu = torch.where(live, x, 0.0).sum(1, keepdim=True) / count.clamp_min(1)[:, None, None]
    return torch.where(live, x - mu, 0.0), mu


class _SplitKL(torch.autograd.Function):
    """Compute the joint KL once, with separate prior and posterior gradients."""

    @staticmethod
    def forward(ctx, q, p):
        diff = q.log() - p.log()
        ctx.save_for_backward(q, p, diff)
        ctx.set_materialize_grads(False)
        dyn = (q * diff).sum((-1, -2))
        rep = dyn.detach()  # A second output sharing the same storage.
        if not q.requires_grad:
            ctx.mark_non_differentiable(rep)
        elif not p.requires_grad:
            ctx.mark_non_differentiable(dyn)
        return dyn, rep

    @staticmethod
    @once_differentiable
    def backward(ctx, dyn, rep):
        q, p, diff = ctx.saved_tensors
        dq = dp = None
        if rep is not None:
            rep = rep[..., None, None]
            # Preserve the rounding and zero-probability behavior of log's backward.
            dq = rep * diff + (rep * q) / q
        if dyn is not None:
            dp = -(dyn[..., None, None] * q) / p
        return dq, dp


def representation(
    pred,
    slow,
    online,
    posterior,
    prior,
    valid,
    *,
    prediction="hybrid",
    dyn_weight=None,
    rep_weight=0.1,
    second=None,
):
    # A death has a zero embedding target but no direction.
    pred = pred.float()
    if prediction == "hybrid":
        slow = slow.detach().float()
        direction = valid & (slow != 0).any(-1)
        angle = mean(1 - F.cosine_similarity(pred, slow, dim=-1), direction)
        error = F.smooth_l1_loss(pred, online.detach().float(), reduction="none")
        interface = mean(error.mean(-1), valid)
        loss = 2 * angle + interface
        metrics = dict(cosine=torch.where(direction.any(), 1 - angle, 0.0), interface=interface)
    else:
        target = slow if prediction == "ema" else online
        if prediction == "joint":
            # Keep the sign of the target gradient at exact matches.
            error = (pred - target.float()).square()
        else:
            error = F.mse_loss(pred, target.detach().float(), reduction="none")
        loss = mean(error.mean(-1), valid)
        metrics = dict(mse=loss)
        if second is not None:
            prediction2, valid2 = second
            error2 = F.mse_loss(
                prediction2.float(), slow[1:].detach().float(), reduction="none"
            )
            mse2 = mean(error2.mean(-1), valid2)
            metrics["mse_two_step"] = mse2
            loss = torch.where(valid2.any(), 0.5 * (loss + mse2), loss)

    if dyn_weight == rep_weight == 0:
        return loss, metrics
    q, p = posterior.float(), prior.float()
    if dyn_weight is None:
        dyn_weight = 1 / q.shape[-2]
    # Floor the joint KL before weighting. Equal weights allow one joint backward pass.
    if dyn_weight == rep_weight:
        kl = (q * (q.log() - p.log())).sum((-1, -2))
        penalty = dyn_weight * mean(kl.clamp_min(1), valid)
        loss = loss + penalty
        metrics["joint_kl"] = penalty
    else:
        kl, posterior_kl = _SplitKL.apply(q, p)
        dyn = dyn_weight * mean(kl.clamp_min(1), valid)
        rep = mean(posterior_kl.clamp_min(1), valid)
        loss = loss + dyn + rep_weight * rep
        metrics.update(dynamics=dyn, representation=rep)
    metrics["kl_active"] = mean((kl.detach() > 1).float(), valid)
    return loss, metrics


def _reverse_trace(delta, coefficient, valid):
    """Reverse affine recurrence. Each round doubles the covered time span."""
    result = torch.where(valid, delta, 0.0)
    scale = torch.where(valid, coefficient, 0.0)
    offset = 1
    while offset < len(result):
        prefix = torch.addcmul(result[:-offset], scale[:-offset], result[offset:])
        result = torch.cat((prefix, result[-offset:]))
        if 2 * offset < len(result):
            scale = torch.cat((scale[:-offset] * scale[offset:], scale[-offset:]))
        offset *= 2
    return result


@torch.no_grad()
def returns(c, reward, values, terminal, truncated, valid):
    """T arrival rewards, T+1 values. Bootstrap timeouts but stop their traces."""
    reward, values = reward.float(), values.float()
    discount = c.gamma * (1 - terminal.float())
    td = reward + discount * values[1:] - values[:-1]
    trace = c.lam * discount * (~truncated)
    return _reverse_trace(td, trace, valid) + values[:-1]


@torch.no_grad()
def importance(log_ratio, stop, valid):
    """Truncated team trajectory weights. Each episode starts with a clean trace."""
    total = _reverse_trace(log_ratio.float(), (~stop).float(), valid)
    return total.clamp_max(math.log(4.0)).exp()


@torch.no_grad()
def one_step_importance(log_ratio, valid):
    """Cap each joint ratio at four, then match uniform replay's total weight."""
    logits = log_ratio.float().clamp_max(math.log(4.0))
    # Normalize across valid team transitions in this batch. A finite sentinel
    # keeps an empty batch well-defined, with zero total weight.
    logits = logits.masked_fill(~valid, torch.finfo(logits.dtype).min)
    return logits.flatten().softmax(0).view_as(logits) * valid.sum()
