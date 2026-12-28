"""Choose, cut or replace individual Atlas sheet traces on co-registered XY cuts.

Assemble adjacent prediction cores before deciding which sheets overlap. Output
is a hard pre-fixer segmentation. This does not infer 3-D sheet identities.
"""

import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage as nd
from skimage.morphology import skeletonize

from .morph import expand

CLEAN, CUT, REPLACEMENT, SOCRATIC_ONLY = 1, 2, 3, 4
CONN = np.ones((3, 3), bool)
CROSS = nd.generate_binary_structure(2, 1)
Y, X = np.ogrid[-3:4, -3:4]
DISK = Y**2 + X**2 <= 9


@dataclass(frozen=True)
class Policy:
    socratic: float = 0.35
    atlas: float = 0.5
    strong: float = 0.65
    min_pixels: int = 12
    min_length: int = 5
    parallel_span: int = 16
    max_loss: float = 0.22

    def __post_init__(self):
        if not (
            0 < self.socratic < 1
            and 0 < self.atlas <= self.strong < 1
            and 0 < self.max_loss < 1
        ):
            raise ValueError("invalid thresholds")
        if not all(
            isinstance(x, int) and x >= 2
            for x in (self.min_pixels, self.min_length, self.parallel_span)
        ):
            raise ValueError("invalid trace size")


def geometry(mask):
    """One pass over all 8-connected traces. Count distinct arms in circular order."""
    t = skeletonize(np.ascontiguousarray(mask))
    h, w = t.shape
    p = np.zeros((h + 2, w + 2), np.uint8)
    p[1:-1, 1:-1] = t
    ring = [
        p[i : i + h, j : j + w]
        for i, j in ((0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (1, 2), (0, 2), (0, 1))
    ]
    degree = ring[0] > ring[7]
    degree = degree.astype(np.uint8)
    total = ring[0].copy()
    for i in range(1, 8):
        degree += ring[i] > ring[i - 1]
        total += ring[i]
    branch = t & (degree >= 3)
    ends = t & (total == 1)
    # Detect a thick core even when thinning happens to leave a simple line.
    bulk = (
        nd.binary_erosion(mask, structure=DISK)
        if h >= 7 and w >= 7
        else np.zeros_like(mask)
    )
    return t, ends, branch, bulk


def classify(mask, prob, policy):
    labels, n = nd.label(mask, CONN)
    t, ends, branch, bulk = geometry(mask)
    area = np.bincount(labels.ravel(), minlength=n + 1)

    def counts(m):
        return np.bincount(labels[m], minlength=n + 1)

    length = counts(t)
    significant = (
        (area >= policy.min_pixels)
        & (length >= policy.min_length)
        & (counts(mask & (prob >= policy.strong)) > 0)
    )
    significant[0] = False
    simple = (
        significant
        & (counts(ends) == 2)
        & (counts(branch | bulk) == 0)
        & (area <= 6 * length)
    )
    return labels, area, significant, simple, branch, bulk


def split(mask, prob, branch, bulk, policy):
    """Try a local opening, then short excisions. Never paint across the gap."""
    suspect = branch | bulk
    if (
        not suspect.any()
        or mask.sum() < 2 * policy.min_pixels
        or np.count_nonzero(mask & (prob >= policy.strong)) < 2
    ):
        return None
    # Do not remove a long portion of a broad prediction.
    marked, n = nd.label(suspect, CONN)
    if n > 4 or np.bincount(marked.ravel())[1:].max() > 16:
        return None
    core = expand(suspect, size=9)
    eroded = nd.binary_opening(mask, structure=CROSS)
    count = mask.sum()
    floor = max(2 * policy.min_pixels, count * (1 - policy.max_loss))
    for size in (0, 5, 7, 9):
        drop = (
            core & ~eroded
            if not size
            else core
            if size == 9
            else expand(suspect, size=size)
        )
        left = mask & ~drop
        remain = left.sum()
        if remain == count:
            continue
        if remain < floor:
            if size:
                break
            continue
        labels, area, enough, ok, _, _ = classify(left, prob, policy)
        if np.any(enough & ~ok) or ok.sum() < 2:
            continue
        if area[ok].sum() >= mask.sum() * (1 - policy.max_loss):
            return ok[labels]
    return None


def _salvage(mask, probability, branch, bulk, policy):
    """Keep the simple arms of an irregular sheet, thinning only near a broad core."""
    if mask.sum() < 24 or not (branch | bulk).any():
        return None
    core = mask.copy()
    for _ in range(2):
        if not bulk.any():
            break
        rim = expand(bulk, size=7)
        core &= ~rim | nd.binary_erosion(core, structure=CROSS)
        lab, area, _, ok, branch, bulk = classify(core, probability, policy)
        if ok.sum() == 1 and len(area) == 2 and area[1] >= mask.sum() * 0.75:
            return core
    core &= ~expand(branch | bulk, size=5)
    lab, area, _, ok, _, _ = classify(core, probability, policy)
    if ok.any() and area[ok].sum() >= mask.sum() * 0.25:
        return ok[lab]
    return None


def check_fields(s, a, d):
    s, a = np.asarray(s), np.asarray(a)
    if s.shape != a.shape or s.ndim != d or s.size == 0:
        raise ValueError("expected co-registered, nonempty fields")
    for x in (s, a):
        if (
            x.dtype.kind != "f"
            or not np.isfinite(x).all()
            or x.min() < 0
            or x.max() > 1
        ):
            raise ValueError("expected finite probabilities")
    return s.astype("f", copy=False), a.astype("f", copy=False)


def competing_owners(labels, boxes, owner, owner_boxes, policy):
    """Map disputed Atlas IDs to F0 IDs on the original, uncut slice.

    End-to-end F0 fragments can belong to one Atlas curve. If two substantial
    matches span the same interval along that curve's longer image axis, they
    might be separate sheets. A simple path can still switch between them.
    """
    shared = (labels != 0) & (owner != 0)
    stride = len(owner_boxes) + 1
    pairs, hits = np.unique(
        labels[shared].astype(np.int64) * stride + owner[shared], return_counts=True
    )
    part, which = np.divmod(pairs[hits >= policy.min_pixels], stride)
    disputed = {}
    for k in np.flatnonzero(np.bincount(part) >= 2):
        size = [r.stop - r.start for r in boxes[k - 1]]
        axis = int(size[1] > size[0])
        ids = which[part == k]
        spans = sorted(
            (owner_boxes[i - 1][axis].start, owner_boxes[i - 1][axis].stop) for i in ids
        )
        end = 0
        for lo, hi in spans:
            if min(end, hi) - lo >= policy.parallel_span:
                disputed[k] = ids
                break
            end = max(end, hi)
    return disputed


def separates(pieces, owner, ids, minimum):
    """Every supported F0 sheet must have its own, unambiguous surviving arm."""
    arms, n = nd.label(pieces, CONN)
    if n != len(ids):
        return False
    votes = np.stack([np.bincount(arms[owner == i], minlength=n + 1)[1:] for i in ids])
    matches = votes >= minimum
    return bool(np.all(matches.sum(axis=0) == 1) and np.all(matches.sum(axis=1) == 1))


def _supported(traces, neighbors):
    # A candidate must match one previously selected Atlas trace on each side.
    if neighbors is None:
        return False
    arms, n = nd.label(traces, CONN)
    if not n:
        return False
    for i in range(1, n + 1):
        arm = arms == i
        size = np.count_nonzero(arm)
        for labels in neighbors:
            counts = np.bincount(labels[arm])
            if len(counts) < 2:
                return False
            best = 1 + np.argmax(counts[1:])
            if counts[best] * 3 < size * 2:
                return False
            # Permit a one-pixel shift, with one dominant correspondence.
            if 10 * np.count_nonzero(arm & expand(labels == best, size=3)) < 9 * size:
                return False
    return True


@dataclass
class _Plan:
    owner: np.ndarray
    lab: np.ndarray
    enough: np.ndarray
    clean: np.ndarray
    contacts: tuple
    branches: int
    review: bool
    provisional: dict
    final: dict
    pieces: list


def _prepare(s, a, policy, protected):
    """Compute topology and possible cuts once, independently of neighbor votes."""
    soc = s >= policy.socratic
    atlas = a >= policy.atlas
    owner, ns = nd.label(soc, CONN)
    lab, area, enough, clean, branch, bulk = classify(atlas, a, policy)
    boxes = nd.find_objects(lab)
    disputed = competing_owners(lab, boxes, owner, nd.find_objects(owner), policy)
    # Bulky F0 competitors cannot veto simple Atlas traces. A provisional
    # cut must still be checked against every competitor in the final pass.
    first = {}
    final = {}
    if disputed:
        _, _, fork, thick = geometry(soc)
        suspect = np.zeros(ns + 1, bool)
        suspect[owner[fork | thick]] = True
        for idx, ids in disputed.items():
            if not suspect[ids].any():
                first[idx] = final[idx] = ids
            elif not clean[idx]:
                final[idx] = ids
    options = []
    possible = np.zeros_like(clean)
    possible[lab[branch | bulk]] = True
    strong = np.bincount(lab[a >= policy.strong], minlength=len(clean))
    suspects = np.flatnonzero(
        ~clean & possible & (strong > 0) & (area >= min(2 * policy.min_pixels, 24))
    )
    for idx in suspects[suspects != 0]:
        box = boxes[idx - 1]
        m = lab[box] == idx
        fork = m & branch[box]
        thick = m & bulk[box]
        pieces = (
            split(m, a[box], fork, thick, policy)
            if strong[idx] >= 2 and area[idx] >= 2 * policy.min_pixels
            else None
        )
        salvage = pieces is None
        if (
            protected is not None
            and pieces is None
            and idx not in first
            and not (m & protected[box]).any()
        ):
            pieces = _salvage(m, a[box], fork, thick, policy)
        if pieces is None:
            continue
        options.append((idx, box, m, pieces, salvage))
    overlap = atlas & soc
    return _Plan(
        owner,
        lab,
        enough,
        clean,
        (ns, lab[overlap], owner[overlap]),
        int(np.count_nonzero(branch)),
        bool(disputed),
        first,
        final,
        options,
    )


def _decide(plan, policy, *, provisional=False, neighbors=None):
    owner, lab, enough = plan.owner, plan.lab, plan.enough
    clean = plan.clean.copy()
    disputed = plan.provisional if provisional else plan.final
    # A simple trace that changes between competing F0 sheets has no
    # identifiable neck. For a branched trace, try to separate them locally.
    restored = 0
    for idx in disputed:
        if clean[idx] and _supported(lab == idx, neighbors):
            restored += 1
        else:
            clean[idx] = False
    cut = np.zeros_like(lab, bool)
    repaired = np.zeros_like(clean)
    out = clean[lab]
    for idx, box, m, pieces, salvaged in plan.pieces:
        if salvaged and idx in disputed:
            continue
        if idx in disputed and not separates(
            pieces, owner[box], disputed[idx], policy.min_pixels
        ):
            if not _supported(
                pieces,
                None if neighbors is None else [plane[box] for plane in neighbors],
            ):
                continue
            restored += 1
        out[box] |= pieces
        cut[box] |= m & ~pieces
        repaired[idx] = True
    accepted = clean | repaired
    # Overlap is defined on the original traces, before cutting. Treat F0 owners
    # as indivisible, so a F0 interval across an intentional cut is not put back.
    ns, ia, ib = plan.contacts
    claimed = np.zeros(ns + 1, bool)
    claimed[ib[accepted[ia]]] = True
    replace = np.zeros(ns + 1, bool)
    failed = ~accepted
    failed[0] = False
    replace[ib[failed[ia]]] = True
    # A sizeable rejected trace takes priority over a nearby successful one.
    priority = np.zeros(ns + 1, bool)
    priority[ib[(failed & enough)[ia]]] = True
    restore = priority | (~claimed & replace)
    solo = ~claimed & ~replace
    solo[0] = False
    # No contact is allowed between restored F0 bands and accepted Atlas arms.
    unclaimed = solo[owner]
    fallback = restore[owner]
    # Leave a one-pixel buffer, including diagonal contacts, at the boundary.
    collar = out & expand(fallback, size=3)
    out &= ~collar
    cut |= collar & ~fallback
    near = expand(out, size=3)
    solo[np.unique(owner[near & unclaimed])] = False
    result = np.zeros(lab.shape, dtype=np.uint8)
    result[out] = CLEAN
    result[out & repaired[lab]] = CUT
    result[fallback] = REPLACEMENT
    result[solo[owner]] = SOCRATIC_ONLY
    cut &= result == 0
    stats = Counter(
        traces=len(clean) - 1,
        clean=int(clean.sum()),
        repaired=int(repaired.sum()),
        competing=len(disputed),
        rejected=int(failed.sum()),
        replacements=int(restore.sum()),
        independent=int(solo.sum()),
        cut_pixels=int(cut.sum()),
        branches=plan.branches,
    )
    if restored:
        stats["restored"] = restored
    return result, cut, stats


def trim_seam(plane, neighbor, minimum):
    """At a source switch, avoid a diagonal step onto a second F0 sheet."""
    fallback = neighbor == REPLACEMENT
    if not fallback.any():
        return np.zeros_like(fallback)
    owners, n = nd.label(fallback, CONN)
    if n < 2:
        return np.zeros_like(fallback)
    use = (plane == CLEAN) | (plane == CUT)
    both = use & fallback
    if np.count_nonzero(both) < minimum:
        return np.zeros_like(fallback)
    parts, m = nd.label(use, CONN)
    ids, count = np.unique(
        parts[both].astype(np.int64) * (n + 1) + owners[both], return_counts=True
    )
    i, j = np.divmod(ids[count >= minimum], n + 1)
    anchor = np.zeros(m + 1, dtype=np.int32)
    anchor[i] = j
    # Do not arbitrarily select one side if both are well supported.
    anchor[np.bincount(i, minlength=m + 1) > 1] = 0
    if not anchor.any():
        return np.zeros_like(fallback)
    high = expand(owners, size=3)
    owners[~fallback] = n + 1
    low = expand(owners, 3, np.minimum)
    contact = anchor[parts]
    return (contact > 0) & (high > 0) & ((high != contact) | (low != contact))


def _shared_path(src, soc):
    """Thin F0 paths that substantially overlap two accepted Atlas traces."""
    take = (src == CLEAN) | (src == CUT)
    if np.count_nonzero(soc & take) < 48:
        return np.zeros_like(soc)
    owners, ns = nd.label(soc, CONN)
    lab, n = nd.label(take, CONN)
    mask = (lab > 0) & soc
    pairs, count = np.unique(
        owners[mask].astype(np.int64) * (n + 1) + lab[mask], return_counts=True
    )
    ids = pairs[count >= 24] // (n + 1)
    candidates = np.bincount(ids, minlength=ns + 1) >= 2
    if not candidates.any():
        return np.zeros_like(soc)
    axis, ends, branch, bulk = geometry(soc)
    candidates[owners[branch | bulk]] = False
    candidates[owners[src >= REPLACEMENT]] = False
    size = np.bincount(owners.ravel(), minlength=ns + 1)
    candidates &= np.bincount(owners[ends], minlength=ns + 1) == 2
    candidates &= np.bincount(owners[mask], minlength=ns + 1) * 2 >= size
    candidates &= np.bincount(owners[axis], minlength=ns + 1) * 4 >= size
    return candidates[owners]


def _departures(source, soc, persistent=False):
    """Find a second Atlas path leaving the edge of an F0 trace at a source switch."""
    shared = np.stack(
        [_shared_path(raw, field) for raw, field in zip(source, soc, strict=True)]
    )
    switch = shared & expand(source == REPLACEMENT, size=3)
    if not switch.any() and not (persistent and shared.any()):
        return np.zeros_like(soc)
    # Ignore ordinary differences in predicted thickness. A connected extension
    # must contain at least 48 voxels more than four voxels from F0.
    fg = source != 0
    near = expand(soc & fg, size=3)
    labels, n = nd.label(fg & ~near, structure=np.ones((3, 3, 3), bool))
    far = fg & ~expand(soc, size=9)
    large = np.bincount(labels[far], minlength=n + 1) >= 48
    large[0] = False
    touches = expand(large[labels], size=3)
    rim = fg & near & ~soc & (source <= CUT)
    # Search along z, but stay within four XY pixels of a disputed handoff.
    nearby = expand(switch, size=(33, 9, 9))
    if persistent:
        # A disagreement can span the block without ever switching to F0.
        # Require support on three out of five planes within one XY pixel.
        close = expand(shared, size=(1, 3, 3))
        count = nd.convolve1d(
            close, np.ones(5), axis=0, output=np.uint8, mode="constant"
        )
        nearby |= expand(shared & (count >= 3), size=(25, 9, 9))
    return touches & rim & nearby


def _stabilize(source, cuts, s, a, policy, stats, lock, executor):
    def votes(src):
        return ((src == CLEAN) | (src == CUT)).astype(np.uint8), (
            src >= REPLACEMENT
        ).astype(np.uint8)

    # Keep primary trace decisions around confident F0 contours. In weak
    # regions a bulge in one section can simply be an oblique cut.
    if lock.all():
        return
    va, vf = votes(source)
    for i in (1, 2):
        other, _, _ = _planes(
            s.swapaxes(0, i),
            a.swapaxes(0, i),
            policy,
            "neighbors",
            lock.swapaxes(0, i),
            executor,
        )
        yes, no = votes(other.swapaxes(0, i))
        va += yes
        vf += no
    want = np.where(lock, (source == CLEAN) | (source == CUT), va >= 2)
    fb = np.where(lock, source >= REPLACEMENT, vf >= 2)
    want &= ~expand(lock & (source >= REPLACEMENT), size=(1, 3, 3))
    fb &= ~expand(want, size=(1, 3, 3))
    mask = want | fb
    isolated = np.zeros_like(mask)
    isolated[1:-1] = mask[1:-1] & ~expand(mask[:-2] | mask[2:], size=(1, 3, 3))
    isolated &= ~lock
    fb &= ~isolated
    want &= ~isolated
    add = want & ~((source == CLEAN) | (source == CUT))
    drop = (source != 0) & ~(fb | want)
    cuts[drop] = True
    source[drop] = 0
    # CUT also denotes Atlas fragments restored by perpendicular review.
    source[add] = CUT
    source[fb & (source < REPLACEMENT)] = REPLACEMENT
    cuts[source > 0] = False
    stats.update(stabilized_added=int(add.sum()), stabilized_removed=int(drop.sum()))


def _protect_departures(source, cuts, soc, minimum, stats, persistent=False):
    """Use actual F0 contours locally. Leave one voxel of space for the fixer."""
    departure = _departures(source, soc, persistent)
    if not departure.any():
        return
    before = source != 0
    region = expand(departure, size=9)
    adopt = region & soc
    collar = region & expand(adopt, size=3) & ~adopt
    source[adopt] = REPLACEMENT
    source[collar] = 0
    cuts[adopt] = False
    # Suppress only tiny islands next to this edit. Keep distant fragments.
    for z, img in enumerate(source):
        near = expand((img != 0) != before[z], size=3)
        if not near.any():
            continue
        lab, n = nd.label(img != 0, CONN)
        touched = np.zeros(n + 1, bool)
        touched[lab[near]] = True
        touched[0] = False
        small = touched & (np.bincount(lab.ravel(), minlength=n + 1) < minimum)
        img[small[lab]] = 0
    removed = before & (source == 0)
    cuts |= removed
    stats["departure_removed"] = int(removed.sum())
    stats["departure_added"] = int(((source != 0) & ~before).sum())


REVIEW_MODES = ("slice", "neighbors", "volume", "persistent")

DEFAULT_POLICY = Policy()


def recover_slice(socratic, atlas, policy=DEFAULT_POLICY):
    """Return a source map, deliberate cut mask and diagnostics for a single YX plane."""
    s, a = check_fields(socratic, atlas, 2)
    return _decide(_prepare(s, a, policy, None), policy)


def _slab(s, a, policy, review, lock, start, end):
    """Select a stack of parallel planes. Return the unmodified vote from each plane."""
    source = np.empty(s.shape, dtype=np.uint8)
    cuts = np.empty(s.shape, dtype=bool)
    stats = Counter()
    # Keep only the last pending plan. Frozen votes stay independent
    # of every later decision, including across slab boundaries.
    voters = np.empty(s.shape, bool)
    previous = None
    for z in range(len(s) + 1):
        pending = None
        if z < len(s):
            plan = _prepare(s[z], a[z], policy, None if lock is None else lock[z])
            source[z], cuts[z], detail = _decide(
                plan, policy, provisional=review != "slice"
            )
            voters[z] = (source[z] == CLEAN) | (source[z] == CUT)
            if start <= z < end:
                if review != "slice" and plan.review:
                    pending = plan
                else:
                    stats.update(detail)
        if previous is not None:
            neighbors = None
            if 1 < z < len(s):
                neighbors = [nd.label(voters[k], CONN)[0] for k in (z - 2, z)]
            source[z - 1], cuts[z - 1], detail = _decide(
                previous, policy, neighbors=neighbors
            )
            stats.update(detail)
            stats["reviewed_planes"] += 1
        previous = pending
    return source[start:end], cuts[start:end], stats


def _packed_slab(data, policy, review, protected, start, end):
    """Recreate the three comparisons used in _prepare, with no probability rounding."""
    s = data & 1
    a = np.array([0, policy.atlas, 0, policy.strong])[(data >> 1) & 3]
    lock = (data & 8) != 0 if protected else None
    return _slab(s, a, policy, review, lock, start, end)


def _planes(s, a, policy, review, lock, executor):
    if executor is None or len(s) < 32:
        source, cuts, stats = _slab(s, a, policy, review, lock, 0, len(s))
    else:
        # A slab needs one neighbor on each side for the frozen voters.
        # Trim source switches only after all owned results are reassembled.
        # Only these four predicates enter slice decisions. Send one byte
        # per voxel to workers instead of two float32 fields plus a lock.
        packed = (s >= policy.socratic).astype(np.uint8)
        packed |= (a >= policy.atlas).astype(np.uint8) << 1
        packed |= (a >= policy.strong).astype(np.uint8) << 2
        if lock is not None:
            packed |= lock.astype(np.uint8) << 3
        packed = np.ascontiguousarray(packed)
        tasks = []
        for start in range(0, len(s), 16):
            end = min(start + 16, len(s))
            lo = max(0, start - 1)
            w = slice(lo, end + 1)
            tasks.append(
                executor.submit(
                    _packed_slab,
                    packed[w],
                    policy,
                    review,
                    lock is not None,
                    start - lo,
                    end - lo,
                )
            )
        source = np.empty(s.shape, np.uint8)
        cuts = np.empty(s.shape, bool)
        stats = Counter()
        for i, f in enumerate(tasks):
            w = slice(i * 16, (i + 1) * 16)
            source[w], cuts[w], extra = f.result()
            stats.update(extra)
    # Only F0 replacements on neighboring slices are read here. They are
    # never trimmed, so this operation is also independent of z order.
    for z in range(len(s)):
        trimmed = np.zeros(s.shape[1:], bool)
        for y in (z - 1, z + 1):
            if 0 <= y < len(s):
                trimmed |= trim_seam(source[z], source[y], policy.min_pixels)
        source[z, trimmed] = 0
        stats["seam_pixels"] += int(trimmed.sum())
        cuts[z] |= trimmed
    return source, cuts, stats


def recover(socratic, atlas, policy=DEFAULT_POLICY, *, review="slice", executor=None):
    """Return per-voxel provenance, cuts and counts. Foreground is source != 0.

    Use neighbors to consult both adjacent planes on disputed paths. Volume
    also checks for off-plane joins where Atlas traces depart from F0.
    Persistent salvages thin arms, consults perpendicular views in weak F0
    regions and checks recurring disagreements even without a source switch.
    """
    if review not in REVIEW_MODES:
        raise ValueError(f"unknown review mode {review!r}")
    s, a = check_fields(socratic, atlas, 3)
    lock = None
    if review == "persistent":
        # Preserve the primary decision on traces through a neighborhood
        # with substantial high-confidence F0 support (180 of 33^3 voxels).
        lock = (
            nd.uniform_filter((s >= policy.strong).astype(np.float32), size=33) > 0.005
        )
    source, cuts, stats = _planes(s, a, policy, review, lock, executor)
    if review in ("volume", "persistent"):
        if review == "persistent":
            _stabilize(source, cuts, s, a, policy, stats, lock, executor)
        _protect_departures(
            source,
            cuts,
            s >= policy.socratic,
            policy.min_pixels,
            stats,
            persistent=review == "persistent",
        )
    stats["cut_pixels"] = int(cuts.sum())
    return source, cuts, dict(stats)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "pair", type=Path, help="NPZ with aligned socratic and atlas probabilities"
    )
    ap.add_argument("output", type=Path)
    ap.add_argument("--threshold", type=float, default=0.35)
    ap.add_argument(
        "--review",
        choices=REVIEW_MODES,
        default="slice",
        help="neighbors checks disputed traces across z, volume protects F0 transitions, persistent also checks perpendicular views and recurring disagreements",
    )
    args = ap.parse_args()
    if args.output.suffix != ".npz" or args.output.exists():
        ap.error("use a fresh .npz destination")
    policy = Policy(socratic=args.threshold)
    with np.load(args.pair, allow_pickle=False) as pair:
        source, cuts, counts = recover(
            pair["socratic"], pair["atlas"], policy, review=args.review
        )
        upstream = json.loads(str(pair["metadata"])) if "metadata" in pair else {}
    metadata = {"source": upstream, "policy": asdict(policy), "counts": counts}
    if args.review != "slice":
        metadata["review"] = args.review
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        np.savez_compressed(
            f,
            segmentation=source != 0,
            source=source,
            cuts=cuts,
            metadata=json.dumps(metadata),
        )
    print(json.dumps(metadata))


if __name__ == "__main__":
    main()
