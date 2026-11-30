"""Opt-in zero-background supervision on guarded human-labelled negatives.

No predictions select training pixels. This is a training objective, not a
postprocessing mask or a claim that all whitespace has been annotated.
"""
import math


def validate(config):
    if not isinstance(config, dict) or set(config) != {'guard_px', 'hard_fraction', 'hard_weight'}:
        raise ValueError('gutter requires guard_px, hard_fraction and hard_weight only')
    guard = config['guard_px']
    if isinstance(guard, bool) or int(guard) != guard or not 1 <= guard <= 64:
        raise ValueError('gutter guard_px must be an integer in [1,64]')
    if not 0 < float(config['hard_fraction']) <= 1:
        raise ValueError('gutter hard_fraction must be in (0,1]')
    if not math.isfinite(float(config['hard_weight'])) or not 0 <= config['hard_weight'] <= 1:
        raise ValueError('gutter hard_weight must be in [0,1]')
    return config


def trusted_segment(segment):
    return (getattr(segment, 'kind', None) in ('human', 'ir') and
            getattr(segment, 'ink_label_source', None) in ('ink9um', 'human0139', 'v8pack'))


def blank_mask(labels, trusted, guard):
    """Erode confirmed negatives; positives, unknowns and crop edges are barriers."""
    import torch
    import torch.nn.functional as F
    if labels.ndim != 3 or trusted.ndim != 1 or len(trusted) != len(labels):
        raise ValueError('Expected B,H,W labels and B human-source flags')
    neg = (labels == 0) & trusted.bool()[:, None, None]
    blocked = F.pad((~neg).float()[:, None], (guard,)*4, value=1)
    return F.max_pool2d(blocked, 2*guard+1, stride=1)[:, 0] == 0


def masked_loss(logits, labels, trusted, config, smoothing=.5, background_floor=False,
                blank=None, tail_denominator=None):
    import torch
    import torch.nn.functional as F
    validate(config)
    z = logits[:, 0].float()
    m = (labels >= 0).float()
    y = (labels == 1).float()
    if blank is None:
        blank = blank_mask(labels, trusted, int(config['guard_px']))
    elif blank.shape != labels.shape or blank.dtype != torch.bool or blank.device != labels.device:
        raise ValueError('Precomputed guarded blank mask must match the labels')
    target = torch.where(blank, 0., y*(1-smoothing)+.5*smoothing)
    if background_floor:
        import ink_background_floor as B
        per = B.background_bce(z,target,labels,enabled=True)
    else:
        per = F.binary_cross_entropy_with_logits(z, target, reduction='none')
    bce = (per*m).sum()/m.sum().clamp(min=1)
    p = torch.sigmoid(z)
    dice = 1-(2*(p*y*m).sum()+1)/((p*m).sum()+(y*m).sum()+1)
    # Equal weight per annotated sample: a large blank tile cannot dominate a
    # small but difficult gutter. Softplus is BCE against a zero target.
    tails = []
    for zi, bi in zip(z, blank):
        values = F.softplus(zi[bi])
        if values.numel():
            n = max(1, math.ceil(values.numel()*config['hard_fraction']))
            tails.append(torch.topk(values, n, sorted=False).values.mean())
    if tails:
        values = torch.stack(tails)
        hard = values.mean() if tail_denominator is None else values.sum()/tail_denominator
    else:
        hard = z.sum()*0
    loss = bce+dice+float(config['hard_weight'])*hard
    stats = dict(blank_pixels=blank.sum().detach(),
                 blank_probability_sum=(p.detach()*blank).sum(),
                 hard_loss=hard.detach())
    return loss, bce, dice, stats
