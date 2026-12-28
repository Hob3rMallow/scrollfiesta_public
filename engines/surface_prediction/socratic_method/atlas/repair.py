"""Trace-guided postprocessing of binary Socratic/Atlas output."""

from collections import Counter

import numpy as np
from scipy import ndimage as nd

from .morph import core, expand
from .recover import CLEAN, CONN, CUT, REPLACEMENT, SOCRATIC_ONLY, geometry


def _patch(before, current, after, eligible, cuts, log):
    # The missing arc must be present in both surrounding XY sections and
    # supported at this very voxel by at least one model.
    maybe = eligible & before & after & ~current
    new = np.zeros_like(current)
    if np.count_nonzero(maybe) < 5:
        return new
    near = expand(current, size=3)
    interior = maybe & ~near
    if np.count_nonzero(interior) < 2:
        return new
    labels, n = nd.label(maybe, CONN)
    lengths = np.bincount(labels[interior], minlength=n + 1)
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    valid = (lengths >= 2) & (sizes >= 5)
    if not valid.any():
        return new
    owners, _ = nd.label(current, CONN)
    joined = {}
    for i, box in enumerate(nd.find_objects(labels), 1):
        if not valid[i]:
            continue
        log["candidates"] += 1
        roi = tuple(
            slice(max(0, q.start - 6), min(v, q.stop + 6))
            for q, v in zip(box, current.shape, strict=True)
        )
        piece = labels[roi] == i
        adjacent = expand(piece, size=3) & current[roi]
        ids = np.unique(owners[roi][adjacent])
        if (
            len(ids) > 2
            or (not len(ids) and sizes[i] < 12)
            or ((piece & cuts[roi]).any() and len(ids) != 2)
        ):
            log["contacts"] += 1
            continue
        extent = expand(piece, size=5)
        if any(nd.label(face[roi] & extent, CONN)[1] != 1 for face in (before, after)):
            log["side"] += 1
            continue
        orig = current[roi] | new[roi]
        both = orig | piece
        _, _, fork, bulk = geometry(both)
        if ((fork | bulk) & extent).any():
            log["branch"] += 1
            continue
        # Do not close an in-plane loop.
        if nd.label(adjacent, CONN)[1] > len(ids):
            log["loop"] += 1
            continue
        if not len(ids) and geometry(piece)[1].sum() != 2:
            log["island"] += 1
            continue
        # Each contacted path must already touch the continuation in z on
        # both sides. Require actual overlap to rule out a diagonal hop.
        if any(
            not np.any(adjacent & (owners[roi] == j) & face[roi])
            for j in ids
            for face in (before, after)
        ):
            log["anchor"] += 1
            continue
        if len(ids) == 2:
            first, second = (joined.get(j, {j}) for j in ids)
            if first == second:
                log["loop"] += 1
                continue
            merged = first | second
            for j in merged:
                joined[j] = merged
        new[roi] |= piece
        log[f"accepted_{len(ids)}"] += 1
    return new


def _trim_fallbacks(src, atlas_mask):
    # Examine only suspect fallback paths with a fork or a thick core.
    m = src > 0
    atlas = (src == CLEAN) | (src == CUT)
    remove = np.zeros_like(m)
    for z in range(1, len(m) - 1):
        f = src[z] == REPLACEMENT
        if not f.any():
            continue
        same = atlas[z - 1] & atlas[z + 1] & atlas_mask[z]
        if np.count_nonzero(same & f) < 12:
            continue
        lab, n = nd.label(f, CONN)
        ok = np.bincount(lab[same], minlength=n + 1) >= 12
        ok[0] = False
        if not ok.any():
            continue
        unseen = f & ~expand(m[z - 1] | m[z + 1], size=3)
        ok &= np.bincount(lab[unseen], minlength=n + 1) >= 4
        if not ok.any():
            continue
        _, _, fork, thick = geometry(f)
        ok &= np.bincount(lab[fork | thick], minlength=n + 1) > 0
        if not ok.any():
            continue
        for i, box in enumerate(nd.find_objects(lab), 1):
            if not ok[i]:
                continue
            orig = lab[box] == i
            keep = orig & (m[z - 1][box] | m[z + 1][box])
            labels, count = nd.label(keep, CONN)
            large = np.bincount(labels.ravel(), minlength=count + 1) >= 12
            large[0] = False
            keep = large[labels]
            if not keep.any():
                continue
            _, ends, branch, bulk = geometry(keep)
            if (branch | bulk).any() or keep.sum() < orig.sum() * 0.45:
                continue
            per_arm = np.bincount(labels[ends], minlength=count + 1)
            anchored = np.bincount(labels[same[box]], minlength=count + 1)
            size = np.bincount(labels.ravel(), minlength=count + 1)
            if np.any(large & ((per_arm != 2) | (4 * anchored < 3 * size))):
                continue
            remove[z][box] |= orig & ~keep
    return remove


def _dark_fallbacks(src, ct, atlas_mask):
    """Reject thick, dark F0 components without substantial Atlas support.

    Intensities are relative to selected Atlas traces in the current plane.
    The second pass removes adjacent fragments of the same dark mass only.
    """
    f = src >= REPLACEMENT
    atlas = (src == CLEAN) | (src == CUT)
    gone = np.zeros_like(f)

    def components(z):
        if not np.any(f[z]) or atlas[z].sum() < 256:
            return None
        plane = ct[z]
        reference = np.median(plane[atlas[z]])
        if reference <= 0:
            return None
        lab, n = nd.label(f[z], CONN)
        size = np.bincount(lab.ravel(), minlength=n + 1)
        supported = np.bincount(lab[atlas_mask[z]], minlength=n + 1)
        weak = supported * 4 < size
        weak[0] = False
        return lab, size, weak, plane < 0.7 * reference

    for z in range(len(src)):
        if not np.any(f[z]):
            continue
        bulk = core(f[z], 2)
        if not bulk.any():
            continue
        info = components(z)
        if info is None:
            continue
        lab, size, weak, dark = info
        low = np.bincount(lab[dark], minlength=len(size))
        seed = np.zeros_like(weak)
        seed[lab[bulk]] = True
        gone[z] = (seed & weak & (low * 10 >= size * 9))[lab]
    if gone.any():
        near = expand(gone, size=(5, 7, 7))
        for z in range(len(src)):
            if not near[z].any():
                continue
            info = components(z)
            if info is None:
                continue
            lab, size, weak, dark = info
            overlap = np.bincount(lab[dark & near[z]], minlength=len(size))
            gone[z] |= (weak & (overlap * 10 >= size * 8))[lab]
    # Suppress isolated F0 flecks, never a lone piece on an outer face.
    m = src != 0
    for z in range(1, len(m) - 1):
        solo = src[z] == SOCRATIC_ONLY
        if not solo.any():
            continue
        labels, n = nd.label(solo, CONN)
        tiny = np.bincount(labels.ravel(), minlength=n + 1) < 12
        tiny[0] = False
        if not tiny.any():
            continue
        near = expand(m[z - 1] | m[z + 1] | (m[z] & ~solo), size=3)
        tiny[labels[near & solo]] = False
        gone[z] |= tiny[labels]
    return gone


def _switches(src, atlas_mask):
    """Remove F0-only steps shared by two nearby, distinct Atlas traces."""
    drop = np.zeros_like(atlas_mask)
    extra = (src >= REPLACEMENT) & ~atlas_mask
    for z in range(len(src)):
        if not extra[z].any():
            continue
        labels, n = nd.label(atlas_mask[z], CONN)
        size = np.bincount(labels.ravel(), minlength=n + 1)
        size[0] = 0
        if np.count_nonzero(size >= 24) < 2:
            continue
        # Only ask for the extreme labels at actual F0 steps.
        y, x = np.nonzero(extra[z])
        window = np.lib.stride_tricks.sliding_window_view(np.pad(labels, 2), (5, 5))
        contacts = window[y, x].reshape(-1, 25)
        contacts[size[contacts] < 24] = 0
        high = contacts.max(axis=1)
        contacts[contacts == 0] = n + 1
        drop[z, y, x] = contacts.min(axis=1) < high
    if not drop.any():
        return drop
    # Follow a disputed connection for three steps along F0 alone. Only a
    # thin continuation can carry it further into neighboring sections.
    return _follow(drop, extra)


def _follow(drop, extra):
    """Walk 3 steps in F0, then 5 in its thin subset, retaining earlier hits."""
    # Pad one voxel for the 3-D walk and two in XY for the opening test.
    seen = np.pad(np.ascontiguousarray(drop), ((1, 1), (2, 2), (2, 2)))
    domain = np.pad(np.ascontiguousarray(extra), ((1, 1), (2, 2), (2, 2)))
    remaining = domain.copy()
    y = seen.shape[2]
    z = seen.shape[1] * y
    offsets = np.array(
        [dz * z + dy * y + dx for dz, dy, dx in np.ndindex((3,) * 3)], dtype=np.intp
    ) - (z + y + 1)
    offsets = offsets[offsets != 0]
    frontier = np.flatnonzero(seen)
    if len(frontier) > 100000:
        # Bound peak memory for dense inputs.
        full = np.ones((3, 3, 3), bool)
        expanded = nd.binary_dilation(drop, structure=full, iterations=3, mask=extra)
        wide = nd.binary_opening(extra, structure=CONN[None])
        return nd.binary_dilation(
            expanded, structure=full, iterations=5, mask=extra & ~wide
        )
    steps = np.array([-y, 0, y])[:, None] + np.array([-1, 0, 1])
    centers = steps.ravel()
    remaining.ravel()[frontier] = False
    for step in range(8):
        # All the neighbors of earlier frontiers were checked already.
        # The allowed set can only shrink, including at the handoff.
        pieces = []
        for i in range(0, len(frontier), 32768):
            idx = frontier[i : i + 32768, None] + offsets
            fresh = np.unique(idx[remaining.ravel()[idx]])
            remaining.ravel()[fresh] = False
            if step >= 3 and len(fresh):
                # Test membership in a 3x3 XY opening only where the walk
                # reaches. A point lies in the opening iff one of its nine
                # neighboring 3x3 squares is completely inside the domain.
                wide = np.zeros(len(fresh), bool)
                for center in centers:
                    wide |= domain.ravel()[fresh[:, None] + center + centers].all(
                        axis=1
                    )
                fresh = fresh[~wide]
            seen.ravel()[fresh] = True
            pieces.append(fresh)
        frontier = np.concatenate(pieces)
        if not len(frontier):
            break
    return seen[1:-1, 2:-2, 2:-2]


def repair(source, cuts, socratic_mask, atlas_mask, ct):
    """Return repaired mask, additions, removals and audit counts.

    All inputs are registered ZYX arrays. Use the masks that were thresholded
    for sheet selection. Edits never vote for subsequent planes. Preserve the
    source and cut maps alongside the two disjoint edit masks.
    """
    src = np.asarray(source)
    if (
        src.ndim != 3
        or not src.size
        or src.dtype != np.uint8
        or src.max() > SOCRATIC_ONLY
    ):
        raise ValueError("expected non-empty ZYX source IDs 0 to 4")
    for mask in (cuts, socratic_mask, atlas_mask):
        if mask.shape != src.shape or mask.dtype != np.bool_:
            raise ValueError("expected registered boolean flags")
    if (
        (cuts & (src != 0)).any()
        or ((src >= REPLACEMENT) & ~socratic_mask).any()
        or (((src == CLEAN) | (src == CUT)) & ~atlas_mask).any()
    ):
        raise ValueError("source does not match cut and prediction masks")
    if ct.shape != src.shape or ct.dtype != np.uint8:
        raise ValueError("expected registered uint8 CT")
    dark = _dark_fallbacks(src, ct, atlas_mask)
    switches = _switches(src, atlas_mask)
    removed = dark | switches | _trim_fallbacks(src, atlas_mask)
    kept = (src != 0) & ~removed
    adds = np.zeros_like(kept)
    stats = Counter()
    for z in range(1, len(kept) - 1):
        adds[z] = _patch(
            kept[z - 1],
            kept[z],
            kept[z + 1],
            (socratic_mask[z] | atlas_mask[z]) & ~removed[z],
            cuts[z],
            stats,
        )
    stats.update(
        dark_or_isolated=int(np.count_nonzero(dark)),
        gap_conflicts=int(np.count_nonzero(switches)),
        added=int(np.count_nonzero(adds)),
        removed=int(np.count_nonzero(removed)),
        repaired_cut=int(np.count_nonzero(adds & cuts)),
    )
    return kept | adds, adds, removed, dict(stats)
