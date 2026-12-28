"""Conservative insertion of reader tray pieces into a frozen comparison.

Work in the original scan frame. A fragment must have a measured orientation,
a constrained X interval and an empty silhouette at its original scan height.
Winding evidence is relative order only. Never infer a physical join here.
"""

import hashlib
from collections import defaultdict
from dataclasses import asdict

import numpy as np
import scroll_comparison as sc
import scroll_comparison_layout as layout
from scipy.ndimage import maximum_filter1d


def sections(bounds, uv, zyx, axis):
    if (bounds[1:, 0] < bounds[:-1, 2]).any() or not np.all(np.diff(axis[:, 0]) > 0):
        raise ValueError('Expected separate source intervals and increasing axis Z')
    u, v = uv.T
    i = np.searchsorted(bounds[:, 0], u, 'right') - 1
    inside = (i >= 0) & (u < bounds[i, 2]) & (v >= bounds[i, 1]) & (v < bounds[i, 3])
    j = np.flatnonzero(inside)
    z, y, x = zyx[j].T
    dx = x - np.interp(z, axis[:, 0], axis[:, 2])
    dy = y - np.interp(z, axis[:, 0], axis[:, 1])
    return i[j], u[j], v[j], z, np.arctan2(dy, dx), np.hypot(dx, dy)


def orient_tray(report, ledger, uv, zyx, axis, minimum=14000):
    """Reject weak, transverse, folded and poorly localized fits."""
    pieces = np.asarray(ledger['piece_list'], int)
    i, u, v, z, theta, rad = sections(pieces[:, [0, 2, 1, 3]], uv, zyx, axis)
    idx = np.argsort(i)
    e = np.searchsorted(i[idx], np.arange(len(pieces) + 1))
    order = report['order']
    vertical = (z.astype(float) - order['scan_mid_z']) * (1 if order['z_top_to_bottom'] else -1)
    for k in np.flatnonzero((pieces[:, 6] == 1) & (pieces[:, 4] >= minimum) & (np.diff(e) >= 15)):
        j = idx[e[k] : e[k + 1]]
        l, r, t, b, area, _, _ = map(int, pieces[k])
        phi = np.angle(np.exp(1j * theta[j]).mean())
        delta = np.angle(np.exp(1j * (theta[j] - phi)))
        du, dv = u[j] - u[j].mean(), v[j] - v[j].mean()
        design = np.stack((du, dv), 1)
        (dtheta, drift), _, rank, _ = np.linalg.lstsq(design, delta * rad[j], rcond=None)
        tilt, dz = np.linalg.lstsq(design, vertical[j] - vertical[j].mean(), rcond=None)[0]
        if rank != 2 or not (
            0.6 <= abs(dz) <= 1.35 and 0.4 <= abs(dtheta) <= 1.55 and abs(tilt) <= 0.65 and abs(drift) < 0.85
        ):
            continue
        turn = ['none', 'flip_lr', 'flip_ud', 'rot180'][int(dtheta < 0) + 2 * int(dz < 0)]
        row = v[j] - t if dz > 0 else b - v[j]
        offsets = vertical[j] - row
        top = float(np.median(offsets))
        if np.median(abs(offsets - top)) > max(55, (b - t) * 0.16):
            continue
        y = top + order['scan_mid_y']
        if y >= report['gap'] and y + b - t <= report['height'] - report['gap']:
            yield sc.Piece(id=int(k), source=[l, t, r, b], area=area, turn=turn, top=top, samples=len(j))


def compare(main, proposed, uv, zyx, axis):
    allp = sorted(main + proposed, key=lambda p: p.source[0])
    bounds = np.array([p.source for p in allp])
    i, u, _, z, angle, radius = sections(bounds, uv, zyx, axis)
    flip = np.array([p.turn in ('rot180', 'flip_lr') for p in allp])
    local = np.where(flip[i], bounds[i, 2] - u, u - bounds[i, 0])
    a, b, du, wt = layout.comparisons(i, local, z, angle, radius)
    pids = np.array([p.id for p in allp])
    return {'a': pids[a], 'b': pids[b], 'du': du, 'wt': wt}


def neighbours(links, proposed):
    ids = {p.id for p in proposed}
    votes = defaultdict(list)
    for i, j, shift, v in zip(*(links[key] for key in ['a', 'b', 'du', 'wt']), strict=True):
        if i in ids:
            votes[i].append((int(j), -1, float(shift), int(v)))
        if j in ids:
            votes[j].append((int(i), 1, float(shift), int(v)))
    return votes


def crossing_intervals(piece, votes, positions, width, gap, min_agreement=0.99):
    """Legal X intervals for measured local radius comparisons. Use original section offsets."""
    constraints = []
    total, losses = 0, 0
    for pid, direction, du, count in votes:
        if pid not in positions:
            continue
        limit = positions[pid].x - direction * du
        # +1 means this piece was inside. It needs X >= limit.
        at = int(np.ceil(limit) if direction > 0 else np.floor(limit) + 1)
        constraints.append((at, direction * count))
        total += count
        losses += count if direction > 0 else 0
    if total < 32 or len(constraints) < 5:
        return None
    allowed = int(np.floor(total * (1 - min_agreement) + 1e-7))
    grouped = {}
    for x, d in constraints:
        grouped[x] = grouped.get(x, 0) + d
    best = total
    ok = []
    left = gap
    end = width - gap - piece.w
    for k, d in sorted(grouped.items()):
        right = min(k - 1, end)
        if left <= right:
            best = min(best, losses)
            if losses <= allowed:
                ok.append((left, right, losses))
        losses -= d
        left = max(left, k)
    if left <= end:
        best = min(best, losses)
        if losses <= allowed:
            ok.append((left, end, losses))
    if not ok:
        return None
    opt = [(l, r) for l, r, lost in ok if lost == best]
    bound = opt[-1][1] - opt[0][0]
    if bound > 16384:
        return None
    anchor = (opt[-1][1] + opt[0][0]) // 2
    return anchor, total, ok, best, bound


def add_tray(main, proposed, profiles, votes, width, height, origin, gap, min_agreement=0.99, reach=4096):
    pos = {p.id: p for p in main}
    rows = defaultdict(list)

    def write(p):
        for k in range(p.x // 2048, (p.x + p.w + gap - 1) // 2048 + 1):
            rows[k].append(p.id)

    for p in main:
        write(p)
    selected = []
    rejected = defaultdict(int)

    def sep(a, b):
        top = max(a.y - gap, b.y)
        bottom = min(a.y + a.h + gap, b.y + b.h)
        if top >= bottom:
            return None
        if a.id not in smear:
            smear[a.id] = maximum_filter1d(np.pad(profiles[a.id][1], gap), 2 * gap + 1)
        edge = smear[a.id][top - a.y + gap : bottom - a.y + gap]
        l, r = profiles[b.id][:, top - b.y : bottom - b.y]
        keep = (edge > 0) & (r > 0)
        return int((edge - l)[keep].max()) + gap if keep.any() else None

    smear = {}
    for p in sorted(proposed, key=lambda p: (-p.area, p.id)):
        p.y = origin + round(p.top)
        if p.y < gap or p.y + p.h > height - gap:
            rejected['height'] += 1
            continue
        location = crossing_intervals(p, votes[p.id], pos, width, gap, min_agreement)
        if location is None:
            rejected['weak'] += 1
            continue
        anchor, total, intervals, best, span = location
        low = max(anchor - reach, gap)
        high = min(anchor + reach, width - p.w - gap)
        valid = np.full(high - low + 1, total + 1, 'i8')
        for l, r, loss in intervals:
            if r >= low and l <= high:
                valid[max(l - low, 0) : r - low + 1] = loss
        ids = {i for k in range((low - gap) // 2048, (high + p.w + gap) // 2048 + 1) for i in rows[k]}
        for pid in ids:
            q = pos[pid]
            if q.x + q.w + gap <= low or q.x >= high + p.w + gap:
                continue
            ab = sep(p, q)
            if ab is None:
                continue
            ba = sep(q, p)
            if ba is None:
                raise AssertionError('asymmetric separation')
            start = max(0, q.x - ab + 1 - low)
            stop = min(len(valid), q.x + ba - low)
            if start < stop:
                valid[start:stop] = total + 1
        good = np.flatnonzero(valid <= total)
        if not len(good):
            rejected['collision'] += 1
            continue
        cost = (valid[good] - best) / total * reach * 100 + abs(good + low - anchor)
        off = int(good[cost.argmin()])
        p.x = low + off
        p.agreement = float(1 - valid[off] / total)
        p.votes = total
        pos[p.id] = p
        write(p)
        selected.append((p, anchor, span))
    return selected, dict(rejected)


def confirm(main, selected, votes, width, gap, threshold=0.99):
    """Prune if later placements have invalidated the original order evidence."""
    while selected:
        keep = []
        pos = {p.id: p for p in main}
        pos.update((p.id, p) for p, _, _ in selected)
        for p, anchor, span in selected:
            current = crossing_intervals(p, votes[p.id], pos, width, gap, threshold)
            if current is None:
                continue
            centre, total, intervals, _, bound = current
            loss = next((d for l, r, d in intervals if l <= p.x <= r), None)
            if loss is None or abs(centre - p.x) > 4096:
                continue
            p.votes = total
            p.agreement = float(1 - loss / total)
            keep.append((p, centre, bound))
        if len(selected) == len(keep):
            break
        selected = keep
    return [dict(**asdict(p), anchor=anchor, span=span) for p, anchor, span in selected]


def piece(row):
    return sc.Piece(**{k: row[k] for k in sc.Piece.__dataclass_fields__ if k in row})


def select(report, proposed, profiles, links):
    main = [piece(p) for p in report['pieces']]
    votes = neighbours(links, proposed)
    ordered, rejected = add_tray(
        main,
        proposed,
        profiles,
        votes,
        report['width'],
        report['height'],
        report['order']['scan_mid_y'],
        report['gap'],
    )
    selected = confirm(main, ordered, votes, report['width'], report['gap'])
    rejected['final_order'] = len(ordered) - len(selected)
    return selected, rejected


def source_masks(report, workspace):
    import readerv2_annotate as reader

    name = report['pieces'][0]['fragments'][0]['region']
    reg = next(k for k in sc.read(workspace / 'workspace.json')['regions'] if k['name'] == name)
    info = sc.read(workspace / reg['dir'] / 'region.json')
    if info['sheet'] != report['sheet'] or info['ledger'] != report['ledger']:
        raise ValueError('Wrong sheet for source mask')
    from pathlib import Path

    layers = Path(info['layers_report'])
    return reader.raster(layers.with_name(layers.name.removesuffix('_report.json') + '_mask.tif'))


def mask_hash(array):
    return hashlib.sha256(np.packbits(array != 0)).hexdigest()


def inspect_sources(report, proposed, mask):
    """Audit each ID against native validity. This excludes display tints."""
    profiles = {}
    columns = np.zeros(report['width'], 'i8')
    hashes = {}
    main = [piece(p) for p in report['pieces']]
    extra = {p.id for p in proposed}
    for p in sorted(main + proposed, key=lambda p: p.source[0]):
        l, t, r, b = p.source
        raw = mask[t:b, l:r]
        data = sc.orient(raw, p.turn)
        counts = np.count_nonzero(data, axis=0)
        if int(counts.sum()) != p.area:
            raise ValueError(f'Native validity differs on {p.id}')
        profiles[p.id] = np.array(layout.outline(data), dtype='i4')
        if p.id in extra:
            hashes[str(p.id)] = mask_hash(raw)
        else:
            columns[p.x : p.x + p.w] += counts
    return profiles, columns, hashes


def propose(report, workspace, *, evidence=None):
    ledger = sc.read(report['ledger'])
    geometry = (
        *layout.sample_mesh(ledger['layout']),
        np.loadtxt(report['axis'], delimiter=',', skiprows=1, ndmin=2),
    )
    proposed = list(orient_tray(report, ledger, *geometry))
    links = compare([piece(p) for p in report['pieces']], proposed, *geometry)
    profiles, columns, hashes = inspect_sources(report, proposed, source_masks(report, workspace))
    selected, rejected = select(report, proposed, profiles, links)
    if evidence is not None:
        # Reflow needs the same pairwise order evidence as the original tray fit.
        # Keep the full comparison table, including rejected proposals.
        evidence.mkdir(parents=True, exist_ok=True)
        picked = {r['id'] for r in selected} | {r['id'] for r in report['pieces']}
        np.savez_compressed(evidence / 'profiles.npz', **{str(i): profiles[i] for i in sorted(picked)})
        np.savez_compressed(evidence / 'votes.npz', **links)
    return selected, rejected, columns, hashes
