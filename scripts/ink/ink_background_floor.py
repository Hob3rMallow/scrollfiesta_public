"""Experimental BCE that does not push a soft-labelled blank score upward.

Not wired into any active trainer. This only changes the training penalty below
the inherited soft-negative target; it never masks or thresholds predictions.
Trusted zero-target negatives and every positive keep their existing loss.
"""
import torch
import torch.nn.functional as F


def background_bce(logits, targets, labels, enabled=False):
    if not enabled:
        return F.binary_cross_entropy_with_logits(logits,targets,reduction='none')
    if logits.shape != targets.shape or logits.shape != labels.shape:
        raise ValueError('Logits, targets and labels must have the same shape')
    # The existing smoothing target is an upper bound on confidence in blank
    # pixels, rather than a floor which rewards adding false ink. Clamping the
    # loss input here is distinct from changing the model's output.
    bounded = (labels == 0) & (targets > 0) & (targets < .5)
    threshold = torch.logit(targets.clamp(1e-7,1-1e-7))
    effective = torch.where(bounded,torch.maximum(logits,threshold),logits)
    return F.binary_cross_entropy_with_logits(effective,targets,reduction='none')
