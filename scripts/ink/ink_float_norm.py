"""Exact robust normalization for turn-masked floating-point CT.

Clipping at p01/p99 cannot change either middle order statistic for N >= 3.
Get both percentiles and the median in one sort; select the MAD's middle
values without sorting the entire patch a third time.
"""


def robust_norm_float(x):
    import torch
    if x.dtype != torch.float32 or x.ndim < 2:
        raise ValueError('float normalization requires a batch of float32 samples')
    f = x.reshape(x.shape[0], -1)
    n = f.shape[1]
    if not x.shape[0] or not n:
        raise ValueError('empty normalization batch')
    q = torch.quantile(f, torch.tensor([0.01, 0.5, 0.99], device=f.device, dtype=f.dtype), dim=1)
    lo, med, hi = (q[i][:, None] for i in range(3))
    std_pre = f.std(dim=1, unbiased=False, keepdim=True)
    g = torch.minimum(torch.maximum(f, lo), hi)
    if n < 3:
        med = torch.quantile(g, 0.5, dim=1, keepdim=True)
    absolute = (g-med).abs()
    lower = absolute.kthvalue((n+1)//2, dim=1, keepdim=True).values
    median_abs = lower if n % 2 else torch.lerp(lower, absolute.kthvalue(n//2+1, dim=1, keepdim=True).values, 0.5)
    mad = 1.4826 * median_abs
    span = (hi-lo)/2.0
    scale = torch.where(mad >= 1e-6, mad, torch.where(std_pre >= 1e-6, std_pre,
                        torch.where(span >= 1e-6, span, torch.ones_like(mad))))
    return torch.nan_to_num((g-med)/scale, nan=0.0, posinf=0.0, neginf=0.0).reshape(x.shape)
