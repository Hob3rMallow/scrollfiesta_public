"""Validate and place existing reader material by contact with a measured surface.

This is a comparison layer. Every pixel can be traced to an input crop. The
projection can land on one cell more than once, so coverage counts each
distinct source address once. Relocations must preserve every source pixel.
"""

import hashlib
from pathlib import Path

import numpy as np
import recover_scroll_comparison as rec
import scroll_comparison as sc
import scroll_patch_registration as reg
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


def rigid_cells(xy, matrix, centre):
    """Rotate cell indices by reversible integer shears around a local pivot.

    Use a nearest quarter turn and three rounded shears. A shear translates
    every element of a given row or column by one integer offset. This keeps
    all the original samples even on a shallow diagonal.
    """
    m = reg.check_rigid(matrix)
    if np.linalg.det(m[:, :2]) < 0:
        raise ValueError('Reflected attachment')
    p = np.asarray(xy)
    if not np.issubdtype(p.dtype, np.integer) or p.ndim != 2 or p.shape[1] != 2:
        raise ValueError('Expected integer cell addresses')
    c = np.rint(centre).astype('i8')
    x, y = (p - c).T
    angle = np.arctan2(m[1, 0], m[0, 0])
    k = round(angle / (np.pi / 2))
    for _ in range(k % 4):
        x, y = -y, x
    theta = angle - k * (np.pi / 2)
    t = -np.tan(theta / 2)
    x = x + np.rint(t * y).astype('i8')
    y = y + np.rint(np.sin(theta) * x).astype('i8')
    x = x + np.rint(t * y).astype('i8')
    pivot = np.rint(m[:, :2] @ (c + 0.5) + m[:, 2] - 0.5).astype('i8')
    return np.column_stack((x, y)) + pivot


def support(index, width, source, target, radius=12, *, witnesses=None):
    """Check both sides of each contact after clipping, independently for every island.

    A supporting destination pixel must also come from the nearby original
    source cell. Counting both sides on different surviving pixels would
    allow a distant part of a fragment to masquerade as an intact seam.
    """
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 2:
        raise ValueError('Expected paired contact coordinates')
    labels, n = ndi.label(index >= 0, np.ones((3, 3), dtype=bool))
    live = np.zeros(n + 1, bool)
    matched = np.zeros(len(source), bool)
    details = []
    for i, box in enumerate(ndi.find_objects(labels), 1):
        y, x = np.nonzero(labels[box] == i)
        y += box[0].start
        x += box[1].start
        ids = index[y, x]
        tree = cKDTree(np.column_stack(((ids % width) * 3, (ids // width) * 3, x, y)))
        dist, _ = tree.query(np.column_stack((source * 3, target)))
        ok = dist <= radius
        if ok.sum() < 3 or min(len(np.unique(t[ok], axis=0)) for t in (source, target)) < 3:
            continue
        live[i] = True
        matched |= ok
        details.append({'pixels': len(x), 'pairs': int(ok.sum())})
        if witnesses is not None:
            witnesses.append(np.stack((source[ok], target[ok]), axis=1))
    return live[labels], int(matched.sum()), details


def record_banks(groups, witnesses, row, source, anchor):
    """Move local probe pairs back to the two original source rasters."""
    if groups is None:
        return
    if not witnesses or row['id'] in groups:
        raise ValueError('Missing or repeated bank evidence')
    offset = np.array(
        [
            source['source'][:2],
            np.asarray(row['origin']) - [anchor['x'], anchor['y']] + anchor['source'][:2],
        ]
    )
    groups[row['id']] = [cells + offset for cells in witnesses]


def close_banks(distance, depth, alignment):
    """Both faces must be measured, nearby and approximately tangent."""
    return (distance <= 5.0) & (depth <= 1.5) & (alignment >= 0.91)


def depth_check(layout, groups):
    """Replay physical contact separately for every island of every proposal."""
    from make_scroll_contact_cases import overlap_distances

    if not groups:
        return [], set()
    uv = np.concatenate([cells for islands in groups.values() for cells in islands])
    _, distance, depth, alignment = overlap_distances(layout, uv)
    close = close_banks(distance, depth, alignment)
    stats, withheld = [], set()
    start = 0
    for i, islands in groups.items():
        for j, cells in enumerate(islands, 1):
            good = close[start : start + len(cells)]
            start += len(cells)
            distinct = min(len(np.unique(bank[good], axis=0)) for bank in (cells[:, 0], cells[:, 1]))
            if distinct < 3:
                withheld.add(i)
            stats.append(
                {'id': i, 'island': j, 'pairs': len(cells), 'close': int(good.sum()), 'distinct': distinct}
            )
    return stats, withheld


def count_sources(index, left, row_width, nrows):
    """Count every observed source index once, even across a fold."""
    y, x = np.nonzero(index >= 0)
    _, first = np.unique(index[y, x], return_index=True)
    rows = (x + left) // row_width
    if rows.size and (rows.min() < 0 or rows.max() >= nrows):
        raise ValueError('Outside the measured rows')
    return np.bincount(rows[first], minlength=nrows), np.bincount(rows, minlength=nrows)


def paired_cells(p, markers, main):
    """Supported source and destination coordinates relative to the local windows."""
    ids = np.flatnonzero(markers['p'] == p['id'])
    if not len(ids) or np.any(markers['r'][ids] != main['id']) or main['turn'] != 'none':
        raise ValueError('Wrong measured contact')
    valid, score, reverse = reg.compare_profiles(markers['left'][ids], markers['right'][ids])
    ids = ids[valid]
    if (
        len(ids) < 12
        or np.median(score) < 0.70
        or np.quantile(score, 0.10) < 0.12
        or np.median(score) < np.median(reverse) + 0.12
    ):
        raise ValueError('Insufficient CT support')
    ids = ids[score >= 0.5]
    left = markers['x'][ids] - p['source']['source'][:2]
    right = markers['y'][ids] - main['source'][:2] + [main['x'], main['y']] - p['origin']
    return left, right


def verify_fit(p, index, field):
    """Replay the continuous inverse on each retained pixel, with no extrapolated fill."""
    l, t, r, b = p['source']['source']
    y, x = np.nonzero(index >= 0)
    mat = reg.check_rigid(p['matrix'])
    if np.linalg.det(mat[:, :2]) < 0 or reg.corner_bound(field, p['grid_step']) > 0.0850001:
        raise ValueError('Invalid placement geometry')
    if index.shape != tuple(p['shape']) or index.dtype != np.dtype('<i4') or np.any(index < -1):
        raise ValueError('Invalid projection index')
    points = np.column_stack((x + 0.5, y + 0.5))
    for k in range(0, len(points), 65536):
        sl = slice(k, k + 65536)
        source = reg.inverse(points[sl], mat, p['origin'], field, p['grid_step'])
        u, v = np.floor(source).astype(int).T
        if np.any((u < 0) | (u >= r - l) | (v < 0) | (v >= b - t)) or not np.array_equal(
            v * (r - l) + u, index[y[sl], x[sl]]
        ):
            raise ValueError('Projection does not match the original fit')


def placements(directory, manifest, parent, seen, banks=None):
    """Validate source identity and final support before exposing any addition."""
    directory = Path(directory)
    doc = sc.read(directory / 'recovered/selection.json')
    inputs = doc['inputs']
    ledger = sc.read(parent['ledger'])
    if (
        inputs['manifest'] != rec.sha(manifest)
        or inputs['ledger'] != rec.sha(parent['ledger'])
        or inputs['model'] != parent['base_sha256']
    ):
        raise ValueError('Comparison or model changed')
    mains = {p['id']: p for p in parent['pieces']}
    samples = dict(np.load(directory / 'profiles.npz'))
    with (
        np.load(directory / 'recovered/indices.npz') as indices,
        np.load(directory / 'fields.npz') as fields,
        np.load(directory / 'masks.npz') as masks,
    ):
        if len(doc['selected']) != len(indices.files):
            raise ValueError('Wrong number of retained projections')
        for p in doc['selected']:
            i = p['id']
            if i in seen or p['base'] not in mains or p['records'] < 8:
                raise ValueError(f'Duplicate or unsupported piece {i}')
            seen.add(i)
            l, r, t, b, n, _, tray = ledger['piece_list'][i]
            src = p['source']
            path = directory / 'ink' / f'{i}.bin'
            if (
                not tray
                or [l, t, r, b] != src['source']
                or n != src['area']
                or src['piece'] != i
                or src['model'] != inputs['model']
                or src['ledger'] != inputs['ledger']
                or rec.sha(path) != src['sha256']
            ):
                raise ValueError(f'Changed source for {i}')
            data = np.fromfile(path, '<u2').reshape(b - t, r - l)
            v = indices[str(i)]
            if (
                np.count_nonzero(data) != n
                or not np.array_equal(np.packbits(data != 0), masks[str(i)])
                or data.max() > 0x3C01
                or hashlib.sha256(v.tobytes()).hexdigest() != p['index_sha256']
            ):
                raise ValueError(f'Invalid mask for {i}')
            verify_fit(p, v, fields[str(i)])
            a, b = paired_cells(p, samples, mains[p['base']])
            witnesses = []
            keep, pairs, details = support(v, r - l, a, b, witnesses=witnesses)
            record_banks(banks, witnesses, p, src, mains[p['base']])
            if (
                not np.array_equal(keep, v >= 0)
                or pairs < 5
                or pairs != p['paired_after']
                or sorted((d['pixels'], d['pairs']) for d in details)
                != sorted((d['pixels'], d['pairs']) for d in p['component_evidence'])
            ):
                raise ValueError(f'Lost contact on {i}')
            codes = np.zeros(v.shape, '<u2')
            codes[keep] = data.ravel()[v[keep]]
            if (
                not codes[keep].all()
                or int(keep.sum()) != p['added']
                or len(np.unique(v[keep])) != p['distinct']
            ):
                raise ValueError(f'Wrong measured area for {i}')
            if bool(doc.get('independent_profiles')) != ('independent' in p):
                raise ValueError(f'Inconsistent independent evidence for {i}')
            if doc.get('independent_profiles'):
                from scroll_contact_selection import verify_independent

                evidence = directory / 'independent' / f'{i}.npz'
                if rec.sha(evidence) != p['independent_sha256']:
                    raise ValueError(f'Changed independent probes for {i}')
                with np.load(evidence) as held:
                    summary = verify_independent(
                        p, mains[p['base']], v, samples, held, Path(parent['layout_directory'])
                    )
                if summary != p['independent']:
                    raise ValueError(f'Changed independent confirmation for {i}')
            yield p, v, codes


def realignment(p, data, row, markers, main, banks=None):
    """Reconstruct a moved connected component and its precise removal mask."""
    if (
        p['turn'] != 'none'
        or p['id'] != row['id']
        or main['id'] != row['base']
        or row['records'] < 8
        or row['held_median'] > 10
        or row['held_under15'] < 0.65 * row['test']
        or row['nonbase'] < 0.99
        or row['held_median'] >= row['old_median']
    ):
        raise ValueError('Unconfirmed relocation')
    groups, n = ndi.label(data != 0, np.ones((3, 3), bool))
    sizes = np.bincount(groups.ravel(), minlength=n + 1)
    take = groups == (1 + np.argmax(sizes[1:]))
    y, x = np.nonzero(take)
    if len(y) != row['addresses'] or len(y) < 0.99 * p['area'] or p['area'] - len(y) != row['unmoved']:
        raise ValueError('A relocation must preserve the entire source component')
    xy = rigid_cells(np.column_stack((x, y)), row['matrix'], row['pivot']) - row['origin']
    if xy.min() != 0 or np.any(xy.max(0) > np.sum(data.shape) + 4):
        raise ValueError('Incorrect placement origin')
    index = np.full(tuple((xy.max(0) + 1)[::-1]), -1, 'i4')
    index[xy[:, 1], xy[:, 0]] = y * data.shape[1] + x
    source, target = paired_cells({**row, 'source': p}, markers, main)
    witnesses = []
    keep, pairs, components = support(index, data.shape[1], source, target, witnesses=witnesses)
    record_banks(banks, witnesses, row, p, main)
    if len(components) != 1 or keep.sum() != len(y) or pairs != row['pairs'] or pairs < 5:
        raise ValueError('Moved surface lacks a continuous measured contact')
    old = np.where(take, data, 0).astype('<u2')
    new = np.zeros_like(index, '<u2')
    new[keep] = data.ravel()[index[keep]]
    return old, new


def gather(manifest, directories, movement, *, check_depth=True):
    """Resolve spatial conflicts before writing any tiles. A correction has priority."""
    import copy

    doc = sc.read(manifest)
    main = {p['id']: p for p in doc['pieces']}
    tray = {p['id']: p for p in doc['recovery']['pieces']}
    seen = set(main) | set(tray)
    measure = copy.deepcopy(doc['extension']['coverage'])
    n = len(measure['rows'])
    width = measure['native_row_width']
    unique = np.zeros(n, 'i8')
    added = np.zeros(n, 'i8')
    net = np.zeros(n, 'i8')
    images, erase = {}, {}
    regions, previous = [], []

    def put(row, image, rows, maps):
        i = row['id']
        h, w = image.shape
        x, y = row['origin']
        if min(x, y) < 0 or y + h > doc['height'] or x + w > doc['width'] or i in maps:
            raise ValueError('Duplicate or off-canvas projection')
        rows.append({'id': i, 'x': x, 'y': y, 'source': [0, 0, w, h], 'area': int(np.count_nonzero(image))})
        maps[i] = image

    moves = []
    modified = {}
    inputs = []
    banks = {} if check_depth else None
    checks, held = [], set()
    if movement:
        markers = dict(np.load(movement.parent / 'profiles.npz'))
        moves = sc.read(movement)
        cache = Path(doc['recovery']['prediction_cache'])
        for move in moves:
            i = move['id']
            p = tray[i]
            data = rec.maps(doc, [p.copy()], {str(i): p['mask_sha256']}, cache)[i]
            if rec.sha(cache / 'predicted' / f'{i}.bin') != p['prediction_sha256']:
                raise ValueError('Changed prediction on a moved component')
            old, new = realignment(p, data, move, markers, main[move['base']], banks)
            put({'id': i, 'origin': [p['x'], p['y']]}, old, previous, erase)
            put(move, new, regions, images)
            modified[i] = move['origin'], new
            for x, im, d in [(p['x'], old, -1), (move['origin'][0], new, 1)]:
                net += d * np.bincount((np.nonzero(im)[1] + x) // width, minlength=n)
        if check_depth:
            checks, held = depth_check(Path(doc['layout_directory']), banks)
            if held:
                raise ValueError(f'Unconfirmed depth on moved components {sorted(held)}')
    selected = []
    conflicts = []
    for path in directories:
        files = ['recovered/selection.json', 'recovered/indices.npz', 'fields.npz', 'profiles.npz']
        inputs.append({'path': str(path.resolve()), 'digests': {f: rec.sha(path / f) for f in files}})
        banks = {} if check_depth else None
        proposals = list(placements(path, manifest, doc, seen, banks))
        if check_depth:
            stats, rejected = depth_check(Path(doc['layout_directory']), banks)
            checks.extend(stats)
            held.update(rejected)
        for p, idx, data in proposals:
            if p['id'] in held:
                continue
            x, y = p['origin']
            h, w = data.shape
            collision = False
            for (u, v), other in modified.values():
                a, b = max(x, u), max(y, v)
                r, t = min(x + w, u + other.shape[1]), min(y + h, v + other.shape[0])
                if (
                    a < r
                    and b < t
                    and np.any(
                        (other[b - v : t - v, a - u : r - u] > 0) & (data[b - y : t - y, a - x : r - x] > 0)
                    )
                ):
                    collision = True
                    break
            if collision:
                conflicts.append(p['id'])
                continue
            put(p, data, regions, images)
            m, display = count_sources(idx, x, width, n)
            unique += m
            added += display
            selected.append(
                {
                    k: p[k]
                    for k in (
                        'id',
                        'base',
                        'origin',
                        'shape',
                        'added',
                        'distinct',
                        'paired_after',
                        'history',
                        'records',
                        'ct_median',
                        'ct_p10',
                        'held_median',
                        'index_sha256',
                    )
                }
            )
            if 'independent' in p:
                selected[-1].update(independent=p['independent'], independent_sha256=p['independent_sha256'])
    if int(net.sum()) != 0:
        raise ValueError('A correction lost a source cell')
    for j, row in enumerate(measure['rows']):
        increase = int(unique[j] + net[j])
        row.update(relocated_net=int(net[j]), contact_sources=int(unique[j]), contact_display=int(added[j]))
        row['added'] += increase
        row['surface'] += increase
        size = doc['height'] * row['width']
        row['canvas_fraction'] = row['surface'] / size
        row['missing_to_exceed_53'] = max(0, size * 53 // 100 + 1 - row['surface'])
    source = doc['verification']['source_pixels'] + int(unique.sum())
    if source != sum(r['surface'] for r in measure['rows']):
        raise ValueError('Inconsistent distinct surface counts')
    info = {
        'schema': 'contact-comparison-v2' if check_depth else 'contact-comparison-v1',
        'sheet': doc['sheet'],
        'width': doc['width'],
        'height': doc['height'],
        'base': str(manifest.resolve()),
        'base_sha256': rec.sha(manifest),
        'sources': inputs,
        'motion_file': str(movement.resolve()) if movement else None,
        'moves': moves,
        'held_on_move': conflicts,
        'contacts': selected,
        'added_sources': int(unique.sum()),
        'added_display': int(added.sum()),
        'moved_pixels': sum(m['addresses'] for m in moves),
        'extension': {'coverage': measure},
        'model': doc['base_sha256'],
        'source_pixels': source,
    }
    if check_depth:
        info.update(depth_checks=checks, held_on_depth=sorted(held))
    return info, (
        manifest.parent / doc['tiff'],
        doc,
        rec.overlays(previous, erase),
        rec.overlays(regions, images),
    )


def patch_tile(tile, lut, remove, add, reverse=False):
    """When reversed this reconstructs the complete pre-placement image."""
    out = tile.copy()
    for entries, clearing in ((add, True), (remove, False)) if reverse else ((remove, True), (add, False)):
        for box, codes in entries:
            take = codes != 0
            view = out[box]
            if clearing:
                if not np.array_equal(view[take], lut[codes[take]]):
                    raise ValueError('Changed source pixel at removal')
                view[take] = 0
            else:
                if view[take].any():
                    raise ValueError('Overlapping placements')
                view[take] = lut[codes[take]]
    return out


def stream(path, doc, erase, paint, reverse=False):
    import tifffile

    h, w = doc['height'], doc['width']
    original = hashlib.sha256()
    lut = rec.palette(doc['levels'])
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        if page.shape != (h, w, 3) or page.tilewidth != sc.TILE or page.tilelength != sc.TILE:
            raise ValueError('Unexpected native dimensions or tiles')
        for tile, (_, _, y, x, _), _ in page.segments(maxworkers=4):
            rgb = tile[0, : h - y, : w - x]
            if not reverse:
                original.update(np.ascontiguousarray(rgb))
            key = y, x
            if key in erase or key in paint:
                out = patch_tile(rgb, lut, erase.pop(key, ()), paint.pop(key, ()), reverse=reverse)
            else:
                out = rgb
            if reverse:
                original.update(np.ascontiguousarray(out))
                yield y, x, rgb
            else:
                yield y, x, out
    if paint or erase or original.hexdigest() != doc['verification']['native_rgb_tile_sha256']:
        raise ValueError('Cannot recover original TIFF exactly')


def publish(manifest, directories, movement, target, folded):
    import json
    import uuid

    import check_scroll_comparison as qa

    if any(target.with_suffix(s).exists() for s in ('.png', '.tif', '.json')) or target.suffix != '.tif':
        raise FileExistsError('Choose an unused .tif filename')
    info, args = gather(manifest, directories, movement)
    print(
        '[orch] status',
        len(info['contacts']),
        'placements,',
        info['added_sources'],
        'new source cells',
        flush=True,
    )
    tmp = target.with_name('.' + target.stem + '-' + uuid.uuid4().hex + '.tif')
    h, w = info['height'], info['width']
    meta = {
        'layout': 'Measured contacts on a fixed comparison. See placement record.',
        'placements': target.with_suffix('.json').name,
        'sheet': info['sheet'],
    }
    with sc.selftest_scratch.scratch('contact_export', root=target.parent) as scratch:
        digest = sc.write_pyramid(tmp, tmp.with_suffix('.png'), (h, w), stream(*args), scratch, meta)
    prior = args[1]['verification']
    tested = sc.verify(tmp, (h, w), prior['verified_pixels'] + info['added_display'], digest)
    tested.update(
        source_pixels=info['source_pixels'],
        tinted_hole_pixels=prior['tinted_hole_pixels'],
        resampled_repeat_pixels=info['added_display'] - info['added_sources'],
    )
    info.update(
        verification=tested, tiff=target.name, folded=folded.name, preview=target.with_suffix('.png').name
    )
    info['target'] = qa.coverage_target(info)
    tmp.with_suffix('.json').write_text(json.dumps(info, indent=2, allow_nan=False) + '\n')
    for ext in ('.tif', '.png', '.json'):
        tmp.with_suffix(ext).replace(target.with_suffix(ext))
    sc.scaled_copy(target, downsample=4, row_width=8192, target=folded)


def verify(record):
    import check_scroll_comparison as qa

    info = sc.read(record)
    manifest = Path(info['base'])
    directories = [Path(p['path']) for p in info['sources']]
    movement = Path(info['motion_file']) if info['motion_file'] else None
    expected, (_, base, erase, paint) = gather(
        manifest, directories, movement, check_depth=info['schema'] != 'contact-comparison-v1'
    )
    if any(info[k] != v for k, v in expected.items()) or info['target'] != qa.coverage_target(info):
        raise ValueError('Changed placement ledger')
    tiff = record.parent / info['tiff']
    digest = hashlib.sha256()
    count = 0
    for _, _, rgb in stream(tiff, base, erase, paint, reverse=True):
        digest.update(np.ascontiguousarray(rgb))
        count += np.count_nonzero(rgb[:, :, 0])
    test = info['verification']
    if (
        digest.hexdigest() != test['native_rgb_tile_sha256']
        or count != test['verified_pixels']
        or test['source_pixels'] != expected['source_pixels']
        or test['resampled_repeat_pixels'] != expected['added_display'] - expected['added_sources']
        or test['tinted_hole_pixels'] != base['verification']['tinted_hole_pixels']
        or count != test['source_pixels'] + test['tinted_hole_pixels'] + test['resampled_repeat_pixels']
    ):
        raise ValueError('Native readback differs')
    print('[orch] status Reconstructed all original native pixels and verified contact masks', flush=True)
    result = qa.verify_wrap(tiff, record.parent / info['folded'], 2, 8192)
    return {
        'original_sha256': base['verification']['native_rgb_tile_sha256'],
        'native_sha256': digest.hexdigest(),
        'native_pixels': base['width'] * base['height'],
        'placements': len(info['contacts']),
        'moved_pixels': info['moved_pixels'],
        'held_on_depth': info.get('held_on_depth', []),
        'added_distinct': info['added_sources'],
        'added_display': info['added_display'],
        'folded': result,
        'target': info['target'],
    }


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path, help='Base comparison with its verified native coverage')
    parser.add_argument('target', type=Path)
    parser.add_argument('folded', type=Path)
    parser.add_argument(
        '--directory',
        action='append',
        required=True,
        type=Path,
        help='Contact fit with a retained selection, indices, profiles and original ink crops',
    )
    parser.add_argument('--movement', type=Path, help='Optional verified whole-component corrections')
    args = parser.parse_args()
    publish(args.manifest, args.directory, args.movement, args.target, args.folded)
