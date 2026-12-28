"""Make space for whole scanner extensions while retaining every existing winding vote.

All offsets are horizontal and integral. The original measured components are
rigid. A failed placement holds the proposal without trimming its silhouette.
"""

import copy
import hashlib
import itertools
import json
import uuid
from pathlib import Path

import extension_seam as seam
import numpy as np
import recover_scroll_comparison as rec
import scroll_comparison as sc
import scroll_comparison_insert as ins
import tifffile
from scipy import ndimage as ndi
from scipy import sparse
from scipy.optimize import linprog
from scroll_comparison_layout import outline


class NoPlacement(ValueError):
    """The geometry passed, but a complete component could not be laid out."""


def expanded(p, profile, extra, origin):
    """Include the annex in row limits, even if it is left of local X zero."""
    left, right = profile.copy().astype('i8')
    x, y = origin
    a, b = outline(extra)
    rows = np.flatnonzero(a < b)
    k = rows + y - p.y
    if not len(k) or min(k) < 0 or max(k) >= p.h:
        raise ValueError('No measured attachment within the axial placement')
    live = left[k] < right[k]
    lo, hi = a[rows] + x - p.x, b[rows] + x - p.x
    left[k] = np.where(live, np.minimum(lo, left[k]), lo)
    right[k] = np.where(live, np.maximum(hi, right[k]), hi)
    return np.array([left, right])


def separation(a, b, profiles, gap):
    """Minimum dx[b]-dx[a] with a to the left. Also enforce the gap vertically."""
    top = max(a.y - gap, b.y)
    bottom = min(a.y + a.h + gap, b.y + b.h)
    if top >= bottom:
        return None
    l, r = profiles[a.id]
    empty = -(2**40)
    rim = np.pad(np.where(l < r, r.astype('i8'), empty), gap, constant_values=empty)
    edge = ndi.maximum_filter1d(rim, 2 * gap + 1)[top - a.y + gap : bottom - a.y + gap]
    left, right = profiles[b.id][:, top - b.y : bottom - b.y]
    live = (edge != empty) & (left < right)
    if not live.any():
        return None
    return int((edge - left)[live].max() + gap + a.x - b.x)


def solve(doc, parts, base, profiles, links, reach=1200, context=None):
    """Minimise weighted horizontal travel subject to separation and order."""
    items = sorted(parts.values(), key=lambda p: (p.x, p.id))
    idx = {p.id: j for j, p in enumerate(items)}
    n = len(items)
    gap = doc['gap']
    constraints = {}

    def order(a, b, minimum):
        if minimum >= -2 * reach:
            key = idx[a], idx[b]
            constraints[key] = max(constraints.get(key, -2 * reach), int(minimum))

    bounds = []
    for p in items:
        lo, hi = profiles[p.id]
        lower = max(-reach, gap - p.x - min(0, int(lo.min())))
        upper = min(reach, doc['width'] - gap - p.x - max(p.w, int(hi.max())))
        if context and p.id in context:
            box = context[p.id]
            lower = max(lower, -box['x'])
            upper = min(upper, doc['width'] - box['x'] - box['extra'].shape[1])
        if lower > upper:
            raise NoPlacement('Complete reader support outside the comparison')
        bounds.append((lower, upper))
    overhang = max(max(0, -int(v[0].min())) for v in profiles.values())
    # Nearby pairs with a common axial span may be in either silhouette order.
    for j, a in enumerate(items):
        end = a.x + max(a.w, int(profiles[a.id][1].max())) + 2 * reach + gap + overhang
        for b in items[j + 1 :]:
            if b.x > end:
                break
            old = separation(a, b, base, gap)
            if old is None:
                current = separation(a, b, profiles, gap)
                if current is None:
                    continue
                u, v = a, b
            elif old > 0:
                if separation(b, a, base, gap) > 0:
                    raise ValueError(f'Invalid original gap at {a.id}, {b.id}')
                u, v = b, a
            else:
                u, v = a, b
            order(u.id, v.id, separation(u, v, profiles, gap))

    aa, bb, du = (links[k] for k in ('a', 'b', 'du'))
    x = np.full(max(max(parts), aa.max(initial=0), bb.max(initial=0)) + 1, np.nan)
    centres = x.copy()
    for p in items:
        x[p.id] = p.x
        centres[p.id] = p.x + 0.5 * p.w
    valid = np.isfinite(x[aa]) & np.isfinite(x[bb])
    deltas = [x[aa] - x[bb] - du, centres[aa] - centres[bb]]
    for delta in deltas:
        for j in np.flatnonzero(valid & (abs(delta) <= reach * 2)):
            # Preserve the sign of the observed comparison, including previous dissent.
            if delta[j] <= 0:
                order(aa[j], bb[j], np.ceil(delta[j]))
            else:
                order(bb[j], aa[j], 1 - np.ceil(delta[j]))

    originals = [parts[r['id']] for r in doc['pieces']]
    tray = [parts[r['id']] for r in doc['recovery']['pieces']]
    votes = ins.neighbours(links, tray)
    eye = sparse.eye(n)
    ab = sparse.vstack((eye, -eye))
    cost = np.r_[np.zeros(n), [1 + p.area / 100000 for p in items]]
    for _ in range(8):
        m = len(constraints)
        cols = np.array(list(constraints), dtype=int).ravel()
        matrix = sparse.csr_matrix(
            (np.tile([1.0, -1.0], m), (np.repeat(np.arange(m), 2), cols)), shape=(m, 2 * n)
        )
        A = sparse.vstack((matrix, sparse.hstack((ab, -abs(ab)))))
        b = np.r_[-np.array(list(constraints.values())), np.zeros(2 * n)]
        result = linprog(cost, A_ub=A, b_ub=b, bounds=bounds + [(0, None)] * n, method='highs')
        if not result.success:
            raise NoPlacement('Cannot place complete extensions within the winding constraints')
        dx = np.rint(result.x[:n]).astype(int)
        if any(dx[v] - dx[u] < d for (u, v), d in constraints.items()) or any(
            not l <= d <= r for d, (l, r) in zip(dx, bounds, strict=True)
        ):
            raise ValueError('Nonintegral placement')
        moves = {p.id: int(dx[idx[p.id]]) for p in items if dx[idx[p.id]]}
        shift = np.zeros_like(x)
        for i, d in moves.items():
            shift[i] = d
        for delta in deltas:
            if np.any(valid & ((delta > 0) != (delta + shift[aa] - shift[bb] > 0))):
                raise ValueError('Reversed winding comparison')
        trial = {p.id: copy.copy(p) for p in items}
        for i, d in moves.items():
            trial[i].x += d
        # A vote can retain its sign while the optimal interval moves away.
        # Bound travel relative to neighbours of any newly marginal insert.
        retry = False
        for p in tray:
            cur = ins.crossing_intervals(trial[p.id], votes[p.id], trial, doc['width'], gap)
            if cur and abs(cur[0] - trial[p.id].x) <= 4096:
                continue
            orig = ins.crossing_intervals(p, votes[p.id], parts, doc['width'], gap)
            if not orig:
                raise ValueError('Invalid parent anchor')
            for other, *_ in votes[p.id]:
                if other in parts:
                    order(other, p.id, orig[0] - p.x - 4096)
                    order(p.id, other, p.x - orig[0] - 4096)
            retry = True
        if retry:
            continue
        confirmed = ins.confirm(
            [trial[p.id] for p in originals], [(trial[p.id], 0, 0) for p in tray], votes, doc['width'], gap
        )
        if len(confirmed) != len(tray):
            raise ValueError('Placement invalidates an earlier recovery')
        anchors = {r['id']: {k: r[k] for k in ('anchor', 'span', 'votes', 'agreement')} for r in confirmed}
        return moves, anchors, int(valid.sum())
    raise NoPlacement('Anchor windows did not converge')


def load_joints(manifest, doc, joints, inputs, selection):
    """Independently replay the depth gate and the validity of each proposed extension."""
    import scan_surface_extension as scan

    proof = sc.read(joints)
    raw = sc.read(inputs)
    review = sc.read(selection)['review']
    if (
        'extension' in doc
        or not proof['additions']
        or proof['manifest'] != rec.sha(manifest)
        or proof['input'] != rec.sha(inputs)
        or proof['reader'] != doc['base_sha256']
        or raw['base'] != doc['verification']['native_rgb_tile_sha256']
        or raw['model'] != proof['reader']
        or raw['layout'] != rec.sha(selection)
        or review['invalid']
        or review['under_90']
    ):
        raise ValueError('Changed image, model, source or chart selection')
    by_id = {r['piece']: r for r in raw['additions']}
    ids = {r['id'] for r in doc['pieces'] + doc['recovery']['pieces']}
    images = {}
    seen = set()
    axis = 'ZYX'.index(review['axis'])
    for row in proof['additions']:
        i = row['piece']
        original = by_id[i]
        source = inputs.parent / f'{i}.npz'
        path = joints.parent / f'{i}.npz'
        if (
            i not in ids
            or i in images
            or row['region'] in seen
            or row['region'] != original['region']
            or original['p95'] > 3
            or rec.sha(source) != original['input_sha256']
            or rec.sha(path) != row['sha256']
        ):
            raise ValueError('Duplicate, changed or unregistered surface')
        seen.add(row['region'])
        with np.load(path) as data, np.load(source) as f:
            x, y = row['origin']
            h, w = row['shape']
            l, t, r, b = map(int, data['area'])
            area = np.s_[t : t + b, l : l + r]
            present = data['present']
            reference = f['reference']
            depth = f['xyz'][:, :, axis]
            direction, sim, n = scan.reader_direction(
                f['raw'], reference, f['inside'] & (depth < review['plane'] - 7)
            )
            if (
                [x + l, y + t] != original['origin']
                or [b, r] != original['shape']
                or min(l, t) < 0
                or l + r > w
                or t + b > h
                or present.shape != (h, w)
                or not np.array_equal(present[area], reference.any(0))
                or direction != original['reverse']
                or n != original['controls']
                or not np.allclose(sim, original['correlations'])
            ):
                raise ValueError('Changed CT coordinates, membership or polarity')
            expanded_ct = f['raw'][::-1] if direction else f['raw']
            new, use, stats = seam.choose(reference, expanded_ct, present[area], f['high'])
            seam.check_context(present, area, use)
            if 'weakest' in row['refit']:
                stats['weakest'] = seam.weakest(reference, expanded_ct, present[area], use)
            extra = np.zeros_like(present)
            extra[area] = new
            changed = np.zeros_like(present)
            changed[area] = use & np.any(reference != expanded_ct, axis=0)
            active = (extra | present) & ndi.maximum_filter(
                changed, 2 * row['reader_patch'] - 1, mode='constant'
            )
            codes = data['codes']
            if (
                not np.array_equal(extra, data['extra'])
                or not np.array_equal(use, data['use'])
                or not np.array_equal(active, codes != 0)
                or np.any(extra & present)
                or not (depth[new] > review['plane']).all()
                or codes.max() > 0x3C01
                or int(extra.sum()) != row['new']
                or int((active & present).sum()) != row['changed_existing']
                or any(row['refit'][k] != v for k, v in stats.items())
            ):
                raise ValueError('Changed depth evidence, support or reader mask')
            images[i] = {
                'x': x,
                'y': y,
                'extra': extra,
                'present': present,
                'old': data['old'],
                'codes': codes,
            }
    return proof, images


def measure(doc, parts, base, moves, images, workspace):
    """Recount each moved piece on its actual destination row, excluding all display tint."""
    measure = copy.deepcopy(doc['recovery']['coverage'])
    size = measure['native_row_width']
    main = {p['id'] for p in doc['pieces']}
    native = ins.source_masks(doc, workspace)
    diff = {k: np.zeros(doc['width'], 'i8') for k in ('base', 'added', 'extension')}
    for i in sorted(set(moves) | set(images), key=lambda i: parts[i].source[0]):
        p = parts[i]
        l, t, r, b = p.source
        mask = sc.orient(native[t:b, l:r], p.turn)
        cols = np.count_nonzero(mask, axis=0)
        if int(cols.sum()) != p.area or not np.array_equal(outline(mask), base[i]):
            raise ValueError(f'Changed source silhouette on {i}')
        dx = moves.get(i, 0)
        delta = diff['base' if i in main else 'added']
        delta[p.x : p.x + p.w] -= cols
        delta[p.x + dx : p.x + dx + p.w] += cols
        if i in images:
            data = images[i]
            actual = np.zeros_like(data['present'])
            h, w = actual.shape
            u, v = data['x'] - p.x, data['y'] - p.y
            x0, y0 = max(0, u), max(0, v)
            x1, y1 = min(p.w, u + w), min(p.h, v + h)
            actual[y0 - v : y1 - v, x0 - u : x1 - u] = mask[y0:y1, x0:x1] != 0
            x = data['x'] + dx
            if (
                not np.array_equal(actual, data['present'])
                or min(x, data['y']) < 0
                or x + w > doc['width']
                or data['y'] + h > doc['height']
            ):
                raise ValueError('Wrong reader context')
            diff['extension'][x : x + w] += data['extra'].sum(axis=0)
    for key, values in diff.items():
        for row, d in zip(
            measure['rows'], np.add.reduceat(values, np.arange(0, len(values), size)), strict=True
        ):
            row[key] = row.get(key, 0) + int(d)
    for row in measure['rows']:
        row['surface'] = row['base'] + row['added'] + row['extension']
        area = row['width'] * doc['height']
        row['canvas_fraction'] = row['surface'] / area
        row['missing_to_exceed_53'] = max(0, area * 53 // 100 + 1 - row['surface'])
    return measure


def arrange(doc, parts, base, images, links):
    """Extend the collision outlines axially without changing any parent coordinates."""
    hulls, before, outlines = parts.copy(), base.copy(), base.copy()
    for i, v in images.items():
        p = parts[i]
        rows = np.flatnonzero(v['extra'].any(1)) + v['y']
        top, end = int(rows.min()), int(rows.max()) + 1
        if top < doc['gap'] or end > doc['height'] - doc['gap']:
            raise NoPlacement('Outside the axial margin')
        above, below = max(0, p.y - top), max(0, end - p.y - p.h)
        if above or below:
            left, y, right, bottom = p.source
            q = hulls[i] = copy.copy(p)
            q.source = [left, y - above, right, bottom + below]
            q.y -= above
            before[i] = np.pad(base[i], ((0, 0), (above, below)))
        outlines[i] = expanded(hulls[i], before[i], v['extra'], (v['x'], v['y']))
    return solve(doc, hulls, before, outlines, links, context=images)


def feasible(doc, parts, base, images, links):
    """Try the full set first. Isolate layout conflicts without amputating any component."""
    try:
        return arrange(doc, parts, base, images, links), {}
    except NoPlacement:
        if len(images) == 1:
            raise
    retained, held, result = {}, {}, None
    for i in sorted(images, key=lambda k: (-np.count_nonzero(images[k]['extra']), k)):
        try:
            trial = {**retained, i: images[i]}
            result = arrange(doc, parts, base, trial, links)
        except NoPlacement as exc:
            held[i] = str(exc)
        else:
            retained = trial
    if result is None:
        raise NoPlacement('No full component fits the winding and spacing constraints')
    return result, held


def plan(manifest, joints, inputs, selection, profiles, links, workspace):
    doc = sc.read(manifest)
    proof, images = load_joints(manifest, doc, joints, inputs, selection)
    parts = {r['id']: ins.piece(r) for r in doc['pieces'] + doc['recovery']['pieces']}
    base = {}
    for path in profiles:
        with np.load(path) as z:
            base.update({int(k): z[k] for k in z.files if int(k) in parts})
    with np.load(links) as z:
        (moves, anchors, pairs), held = feasible(doc, parts, base, images, z)
    if held:
        proof['layout_holds'] = {str(i): reason for i, reason in held.items()}
        proof['additions'] = [r for r in proof['additions'] if r['piece'] not in held]
        images = {i: data for i, data in images.items() if i not in held}
    measure_doc = measure(doc, parts, base, moves, images, workspace)
    extra = sum(row['new'] for row in proof['additions'])
    if sum(row['surface'] for row in measure_doc['rows']) != doc['verification']['source_pixels'] + extra:
        raise ValueError('Row ledger mismatch')
    doc['extension'] = {
        'parent': str(manifest.resolve()),
        'parent_sha256': rec.sha(manifest),
        'joints': str(joints.resolve()),
        'inputs': str(inputs.resolve()),
        'selection': str(selection.resolve()),
        'coverage': measure_doc,
        'source_pixels': extra,
        'proof': proof,
    }
    doc['reflow'] = {
        'profiles': [str(p.resolve()) for p in profiles],
        'links': str(links.resolve()),
        'hashes': [rec.sha(p) for p in [*profiles, links]],
        'offsets': {str(i): d for i, d in moves.items()},
        'moved_surface': sum(parts[i].area for i in moves),
        'checked_pairs': pairs,
        'changed_comparisons': 0,
        'checked_inserts': len(anchors),
    }
    for row in doc['pieces'] + doc['recovery']['pieces']:
        i = row['id']
        row['x'] += moves.get(i, 0)
        if i in anchors:
            row.update(anchors[i])
    # The recovery ledger describes the source TIFF. The extension ledger is the new measurement.
    return doc, (manifest.parent / doc['tiff'], doc, parts, base, moves, images)


def redraw(band, x0, y, parts, profiles, moves, images, lut):
    original = band.copy()
    end = y + len(band)
    transfers = []
    for i, dx in moves.items():
        p = parts[i]
        a, b = max(y, p.y), min(end, p.y + p.h)
        if a >= b:
            continue
        left, right = profiles[i][:, a - p.y : b - p.y]
        xs = np.arange(p.w)
        take = (left[:, None] <= xs) & (xs < right[:, None])
        u = p.x - x0
        before = np.s_[a - y : b - y, u : u + p.w]
        after = np.s_[a - y : b - y, u + dx : u + dx + p.w]
        band[before][take] = 0
        transfers.append((before, after, take))
    for before, after, take in transfers:
        if band[after][:, :, 0][take].any():
            raise ValueError('Footprint blocked, withholding entire extension')
        band[after][take] = original[before][take]
    for i, data in images.items():
        x = data['x'] - x0 + moves.get(i, 0)
        top = data['y']
        h, w = data['codes'].shape
        a, b = max(y, top), min(end, top + h)
        if a >= b:
            continue
        s = slice(a - top, b - top)
        section = band[a - y : b - y, x : x + w]
        extra = data['extra'][s]
        codes = data['codes'][s]
        previous = data['present'][s]
        if section[extra].any() or not np.array_equal(section[previous], data['old'][s][previous]):
            raise ValueError(f'Blocked surface or changed parent at {i}')
        active = codes > 0
        section[active] = lut[codes[active]]


def composite(source, doc, parts, base, moves, images):
    """Buffer only the tile stripe touched by horizontal changes."""
    size = sc.TILE
    h, w = doc['height'], doc['width']
    lut = rec.palette(doc['levels'])
    digest = hashlib.sha256()
    limits = [(parts[i].x + min(0, d), parts[i].x + parts[i].w + max(0, d)) for i, d in moves.items()]
    limits.extend(
        (v['x'] + moves.get(i, 0), v['x'] + moves.get(i, 0) + v['codes'].shape[1]) for i, v in images.items()
    )
    left = min(l for l, r in limits) // size * size
    right = min(w, ((max(r for l, r in limits) + size - 1) // size) * size)
    with tifffile.TiffFile(source) as f:
        page = f.pages[0]
        if page.shape != (h, w, 3) or (page.tilewidth, page.tilelength) != (size, size):
            raise ValueError('Unexpected comparison raster')
        for y, blocks in itertools.groupby(page.segments(maxworkers=4), key=lambda v: v[1][2]):
            band = np.empty((min(size, h - y), right - left, 3), np.uint8)
            for tile, (_, _, _, x, _), _ in blocks:
                rgb = tile[0, : h - y, : w - x]
                digest.update(np.ascontiguousarray(rgb))
                if x < left or x >= right:
                    yield y, x, rgb
                else:
                    band[:, x - left : x - left + size] = rgb
                    if x + size >= right:
                        redraw(band, left, y, parts, base, moves, images, lut)
                        for xx in range(left, right, size):
                            yield y, xx, band[:, xx - left : xx - left + size]
    if digest.hexdigest() != doc['verification']['native_rgb_tile_sha256']:
        raise ValueError('Native comparison source changed')


def publish(manifest, joints, inputs, selection, profiles, links, workspace, target, folded=None):
    paths = target, target.with_suffix('.png'), target.with_suffix('.json')
    if target.suffix.lower() not in ('.tif', '.tiff') or any(p.exists() for p in paths):
        raise ValueError('Choose an unused comparison filename')
    doc, args = plan(manifest, joints, inputs, selection, profiles, links, workspace)
    tag = uuid.uuid4().hex
    pending, png, record = [p.with_name(f'.{p.stem}-{tag}{p.suffix}') for p in paths]
    shape = doc['height'], doc['width']
    meta = {k: doc[k] for k in ('schema', 'sheet', 'base_sha256', 'voxel_um', 'levels', 'source')}
    meta.update(
        layout='Horizontal reflow with complete CT extensions and shared reader context.',
        placements=paths[2].name,
    )
    before = doc['verification']
    extra = doc['extension']['source_pixels']
    with sc.selftest_scratch.scratch('reflow', root=target.parent) as temp:
        digest = sc.write_pyramid(pending, png, shape, composite(*args), temp, meta)
    result = sc.verify(pending, shape, before['verified_pixels'] + extra, digest)
    result.update(
        source_pixels=before['source_pixels'] + extra, tinted_hole_pixels=before['tinted_hole_pixels']
    )
    doc.update(
        meta, tiff=target.name, preview=paths[1].name, bytes=pending.stat().st_size, verification=result
    )
    record.write_text(json.dumps(doc, indent=2, allow_nan=False) + '\n', encoding='utf8')
    for a, b in zip((pending, png, record), paths, strict=True):
        a.replace(b)
    print(f'[orch] status Verified {extra:,} new measured pixels after reflow', flush=True)
    if folded:
        sc.scaled_copy(target, downsample=4, row_width=8192, target=folded)


def verify(report, tiff, workspace):
    """Rebuild placements and compare every decoded pixel against its provenance."""
    ext = report['extension']
    spec = report['reflow']
    manifest = Path(ext['parent'])
    doc, args = plan(
        manifest,
        Path(ext['joints']),
        Path(ext['inputs']),
        Path(ext['selection']),
        list(map(Path, spec['profiles'])),
        Path(spec['links']),
        workspace,
    )
    before = doc['verification']
    after = report['verification']
    extra = doc['extension']['source_pixels']
    if (
        any(
            report[k] != v
            for k, v in doc.items()
            if k not in ('tiff', 'preview', 'placements', 'bytes', 'verification', 'layout')
        )
        or any(after[k] != before[k] + extra for k in ('source_pixels', 'verified_pixels'))
        or before['tinted_hole_pixels'] != after['tinted_hole_pixels']
    ):
        raise ValueError('Reflow record differs from replay')
    digest = hashlib.sha256()
    with tifffile.TiffFile(tiff) as f:
        page = f.pages[0]
        if page.shape != (doc['height'], doc['width'], 3):
            raise ValueError('Wrong native dimensions')
        for (y, x, image), (tile, (_, _, yy, xx, _), _) in zip(
            composite(*args), page.segments(maxworkers=4), strict=True
        ):
            h, w = image.shape[:2]
            if (y, x) != (yy, xx) or not np.array_equal(image, tile[0, :h, :w]):
                raise ValueError(f'Reflow pixel mismatch at {x},{y}')
            digest.update(np.ascontiguousarray(image))
    if digest.hexdigest() != after['native_rgb_tile_sha256']:
        raise ValueError('Wrong native digest')
    return sc.read(manifest), args[0], extra


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('manifest', 'joints', 'inputs', 'selection', 'target'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--profiles', type=Path, nargs='+', required=True)
    parser.add_argument('--links', type=Path, required=True)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--folded', type=Path)
    args = parser.parse_args()
    publish(**vars(args))


if __name__ == '__main__':
    main()
