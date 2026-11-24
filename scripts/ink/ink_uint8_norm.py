"""Exact order statistics for byte CT: sort 256 values instead of every voxel.

Reader normalization clips at p01/p99, then uses the median and MAD. A weighted
histogram preserves those interpolated quantiles, including fractional clip
values. Float/conditioned inputs keep the reference normalization.
"""
from __future__ import annotations


def weighted_quantile(values, counts, q, samples):
    import torch
    values, order = values.sort(dim=1)
    cumulative = counts.gather(1, order).cumsum(dim=1)
    rank = torch.as_tensor(q, dtype=values.dtype, device=values.device) * (samples - 1)
    low, high = rank.floor().to(torch.int64), rank.ceil().to(torch.int64)
    # Search for the first strictly greater cumulative count: zero-count bins
    # must not become order statistics, even at the ends of the value range.
    query = torch.stack((low, high)).expand(values.shape[0], -1).contiguous()
    index = torch.searchsorted(cumulative, query, right=True)
    pair = values.gather(1, index)
    return torch.lerp(pair[:, :1], pair[:, 1:], rank - low)


def robust_norm_uint8(x):
    import torch
    if x.dtype != torch.uint8 or x.ndim < 2:
        raise ValueError('histogram normalization requires a batch of uint8 samples')
    b = x.shape[0]
    raw = x.reshape(b, -1)
    n = raw.shape[1]
    if not b or not n:
        raise ValueError('empty normalization batch')
    counts = torch.zeros((b, 256), dtype=torch.int64, device=x.device)
    counts.scatter_add_(1, raw.to(torch.int64), torch.ones_like(raw, dtype=torch.int64))
    values = torch.arange(256, dtype=torch.float32, device=x.device).expand(b, -1)
    lo = weighted_quantile(values, counts, 0.01, n)
    hi = weighted_quantile(values, counts, 0.99, n)
    clipped = torch.minimum(torch.maximum(values, lo), hi)
    med = weighted_quantile(clipped, counts, 0.5, n)
    mad = 1.4826 * weighted_quantile((clipped - med).abs(), counts, 0.5, n)
    f = raw.float()
    # Use the reference reduction for its zero-MAD fallback too; histogram
    # moments would change rounding on constant/sparse patches.
    std_pre = f.std(dim=1, unbiased=False, keepdim=True)
    span = (hi-lo) / 2.0
    scale = torch.where(mad >= 1e-6, mad, torch.where(std_pre >= 1e-6, std_pre,
                        torch.where(span >= 1e-6, span, torch.ones_like(mad))))
    g = torch.minimum(torch.maximum(f, lo), hi)
    return torch.nan_to_num((g-med) / scale, nan=0.0, posinf=0.0, neginf=0.0).reshape(x.shape)
