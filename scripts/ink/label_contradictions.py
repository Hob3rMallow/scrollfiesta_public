"""Site-held-out annotation scores, matching the 2026-10-13 report artifact.

The outer candidate holdout is supplied by the caller. This module only deletes
labels. The optional filter deletes ink with p_oof < 0.5 and keeps every negative.
"""
from __future__ import annotations

import numpy as np
import ink_label_data as LD

K = 6
MARGIN = 128
THRESHOLD = .5


def site_folds(labels, k=K):
    size = {}
    for lab in labels.values():
        ids, counts = np.unique(lab['site'][lab['pos'] | lab['neg']], return_counts=True)
        for site, count in zip(ids.tolist(), counts.tolist()):
            if site < 0:
                raise ValueError('A labelled pixel has no held-out site')
            size[site] = size.get(site, 0) + count
    if len(size) < k:
        raise ValueError('Too few sites for the requested OOF folds')
    load, fold = [0] * k, {}
    # Python's stable sort preserves the historical report's tie rule.
    for site in sorted(size, key=lambda s: -size[s]):
        f = int(np.argmin(load)); fold[site] = f; load[f] += size[site]
    return fold, size, load


def boxes(lab, sites, margin=MARGIN):
    h, w = LD.shape(lab)
    idx = LD.indices(lab)
    ids = LD.values(lab, 'site', idx)
    out = {}
    for site in sorted(sites):
        selected = idx[ids == site]
        if not len(selected):
            continue
        yy, xx = np.divmod(selected, w)
        out[site] = (max(0, int(yy.min())-margin), min(h, int(yy.max())+margin+1),
                     max(0, int(xx.min())-margin), min(w, int(xx.max())+margin+1))
    return out


def held_out(lab, sites, buffer_px=128):
    from scipy.ndimage import distance_transform_edt
    if buffer_px > MARGIN:
        raise ValueError('The scoring bbox must cover the full site exclusion buffer')
    if 'indices' in lab:
        drop = LD.near_held(lab, sites, buffer_px)
        return dict(lab, pos=lab['pos'] & ~drop, neg=lab['neg'] & ~drop)
    drop = np.zeros(lab['pos'].shape, bool)
    for site, (y0, y1, x0, x1) in boxes(lab, sites).items():
        sl = np.s_[y0:y1, x0:x1]
        mask = (lab['site'][sl] == site) & (lab['pos'][sl] | lab['neg'][sl])
        drop[sl] |= distance_transform_edt(~mask) <= buffer_px
    out = dict(lab, pos=lab['pos'] & ~drop, neg=lab['neg'] & ~drop)
    # The certificate also catches an incomplete bbox/buffer implementation.
    held = np.isin(lab['site'][lab['pos'] | lab['neg']], list(sites))
    remaining = (out['pos'] | out['neg'])[lab['pos'] | lab['neg']]
    if remaining[held].any():
        raise ValueError('An inner-fold training label belongs to its held-out site')
    return out


def validate_scores(lab, idx, probability):
    expected = LD.indices(lab)
    if not np.array_equal(idx, expected):
        raise ValueError('OOF scores do not cover exactly the outer-training labels')
    if probability.shape != idx.shape or not np.isfinite(probability).all():
        raise ValueError('Missing or nonfinite OOF probabilities')
    if ((probability < 0) | (probability > 1)).any():
        raise ValueError('OOF probabilities outside [0, 1]')


def filtered_labels(lab, idx, probability, threshold=THRESHOLD):
    validate_scores(lab, idx, probability)
    remove = idx[LD.values(lab, 'pos', idx) & (probability < threshold)]
    pos = LD.clear_ink(lab, remove)
    result = dict(lab, pos=pos)
    validate_filter(lab, result, idx, probability, threshold)
    return result, remove


def validate_filter(parent, filtered, idx, probability, threshold=THRESHOLD):
    validate_scores(parent, idx, probability)
    remove = idx[LD.values(parent, 'pos', idx) & (probability < threshold)]
    expected = LD.clear_ink(parent, remove)
    if set(parent) != set(filtered) or not np.array_equal(expected, filtered['pos']):
        raise ValueError('Filtered ink differs from the declared OOF rule')
    for key in set(parent)-{'pos'}:
        if not np.array_equal(parent[key], filtered[key]):
            raise ValueError(f'The filter modified {key}; only ink deletions are allowed')


def score_summary(lab, idx, p, base):
    validate_scores(lab, idx, p); validate_scores(lab, idx, base)
    ink = LD.values(lab, 'pos', idx)
    sites = LD.values(lab, 'site', idx)
    strokes = LD.values(lab, 'stroke', idx)
    def stats(mask):
        count = int(mask.sum())
        if not count:
            return dict(pixels=0, mean_probability=None, contradicted=None, base_contradicted=None)
        return dict(pixels=count, mean_probability=float(p[mask].mean()),
                    contradicted=int(((p[mask] >= THRESHOLD) != ink[mask]).sum()),
                    base_contradicted=int(((base[mask] >= THRESHOLD) != ink[mask]).sum()))
    rows = []
    for positive, cls in [(True, 'ink'), (False, 'notink')]:
        selected = ink == positive
        for stroke in np.unique(strokes[selected]):
            mask = selected & (strokes == stroke)
            yy, xx = np.divmod(idx[mask], LD.shape(lab)[1])
            rows.append(dict(stroke=int(stroke), cls='ring' if stroke < 0 else cls,
                             bbox=[int(xx.min()),int(yy.min()),int(xx.max())+1,int(yy.max())+1], **stats(mask)))
    return dict(ink=stats(ink), notink=stats(~ink),
                sites={str(s):stats(sites==s) for s in np.unique(sites)}, strokes=rows)
