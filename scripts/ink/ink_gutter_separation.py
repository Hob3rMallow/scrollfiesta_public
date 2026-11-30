"""Opt-in separation of labelled ink from guarded human-labelled background.

The extra loss compares the mean logits of the weakest labelled ink and the
strongest guarded blank pixels within each eligible human sample. A uniform
shift of every score cannot improve this term. It creates no new labels.
"""
import math


def validate(config):
    keys = {"weight", "margin", "positive_fraction", "negative_fraction",
            "min_pixels", "min_tail_pixels"}
    if not isinstance(config, dict) or set(config) != keys:
        raise ValueError(f"gutter_separation requires exactly {sorted(keys)}")
    for name in ("weight", "margin", "positive_fraction", "negative_fraction"):
        if isinstance(config[name], bool) or not math.isfinite(float(config[name])):
            raise ValueError(f"{name} must be finite")
    if not 0 < config["weight"] <= 1 or not 0 <= config["margin"] <= 8:
        raise ValueError("Separation weight must be in (0,1] and margin in [0,8]")
    for name in ("positive_fraction", "negative_fraction"):
        if not 0 < config[name] <= 1:
            raise ValueError(f"{name} must be in (0,1]")
    for name in ("min_pixels", "min_tail_pixels"):
        if type(config[name]) is not int or not 1 <= config[name] <= 4096:
            raise ValueError(f"{name} must be an integer in [1,4096]")
    if config["min_tail_pixels"] > config["min_pixels"]:
        raise ValueError("The tail floor cannot exceed the eligibility minimum")
    return config


def masks(labels, trusted, blank):
    import torch
    if labels.ndim != 3 or trusted.shape != labels.shape[:1]:
        raise ValueError("Expected B,H,W labels and B trusted-source flags")
    if blank.shape != labels.shape or blank.dtype != torch.bool:
        raise ValueError("Expected the existing boolean guarded blank mask")
    human = trusted.bool()[:, None, None]
    # Enforce known human labels even if a caller supplies an overbroad mask.
    return (labels == 1) & human, blank & (labels == 0) & human


def batch_denominator(labels, trusted, blank, config, micro_count):
    """With the trainer's /micro_count, average over the full batch's samples."""
    validate(config)
    if type(micro_count) is not int or micro_count < 1:
        raise ValueError("micro_count must be a positive integer")
    ink, neg = masks(labels, trusted, blank)
    eligible = ((ink.sum((1, 2)) >= config["min_pixels"]) &
                (neg.sum((1, 2)) >= config["min_pixels"]))
    return eligible.sum().float() / micro_count


def loss(logits, labels, trusted, blank, config, denominator=None):
    import torch
    import torch.nn.functional as F
    validate(config)
    if logits.shape != (len(labels), 1, *labels.shape[1:]):
        raise ValueError("Separation logits and labels must have equal geometry")
    z = logits[:, 0].float()
    ink, neg = masks(labels, trusted, blank)
    terms, gaps, pos_prob, neg_prob = [], [], [], []
    for zi, pi, ni in zip(z, ink, neg):
        positives, negatives = zi[pi], zi[ni]
        if min(positives.numel(), negatives.numel()) < config["min_pixels"]:
            continue
        np = max(config["min_tail_pixels"],
                 math.ceil(positives.numel() * config["positive_fraction"]))
        nn = max(config["min_tail_pixels"],
                 math.ceil(negatives.numel() * config["negative_fraction"]))
        low = positives.topk(np, largest=False, sorted=False).values
        high = negatives.topk(nn, sorted=False).values
        gap = low.mean() - high.mean()
        terms.append(F.softplus(config["margin"] - gap))
        gaps.append(gap.detach())
        pos_prob.append(low.detach().sigmoid().mean())
        neg_prob.append(high.detach().sigmoid().mean())
    zero = z.sum() * 0
    if terms:
        total = torch.stack(terms).sum()
        denom = len(terms) if denominator is None else denominator
        result = total / denom
    else:
        result = zero
    stats = dict(
        separation_loss=result.detach(),
        separation_samples=torch.as_tensor(len(terms), device=z.device),
        separation_gap_sum=torch.stack(gaps).sum() if gaps else zero.detach(),
        separation_ink_probability_sum=torch.stack(pos_prob).sum() if pos_prob else zero.detach(),
        separation_blank_probability_sum=torch.stack(neg_prob).sum() if neg_prob else zero.detach(),
    )
    return result, stats
