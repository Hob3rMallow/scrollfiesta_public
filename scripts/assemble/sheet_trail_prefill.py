"""Resolve registered patches against the measured, protected sheet before hole detection.

A donor pixel is an alias of a real, immutable CT column. A seed is an existing
two-voxel face sample, evaluated at its original UV, never at the receiver UV.
None of these placements change the source charts, their rounds or ownership.
"""
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
import tifffile

from sheet_trail_plan import log, need, read, save, sha, slab, space, ssd


def stacks(volume, xy):
    """Fetch whole original stacks, grouping requests by uncompressed reader chunk."""
    result = np.zeros((len(xy), 21), 'u1')
    keys = (xy[:, 1].astype('i8') // 128 << 32) + xy[:, 0] // 128
    order = np.argsort(keys)
    starts = np.flatnonzero(np.diff(keys[order])) + 1
    for idx in np.split(order, starts):
        if not len(idx):
            continue
        y, x = divmod(int(keys[idx[0]]), 1 << 32)
        path = volume / f'0.{y}.{x}'
        if path.is_file():
            data = np.fromfile(path, 'u1').reshape(21, 128, 128)
            result[idx] = data[:, xy[idx, 1] % 128, xy[idx, 0] % 128].T
    return result


def backed(index, width, pairs, source, dest):
    """Recheck distinct physical witnesses on each island remaining after quarantine."""
    labels, count = ndimage.label(index >= 0, np.ones((3, 3)))
    keep = np.zeros(count + 1, bool)
    hits = np.zeros(len(pairs), bool)
    left = pairs[:, 0] - source
    right = pairs[:, 1] - dest
    query = np.column_stack([3 * left, right])
    details = []
    for n, box in enumerate(ndimage.find_objects(labels), 1):
        y, x = np.nonzero(labels[box] == n)
        if len(x) < 128:
            continue
        x += box[1].start
        y += box[0].start
        pos = index[y, x]
        tree = cKDTree(np.column_stack([3*(pos % width), 3*(pos // width), x, y]))
        good = tree.query(query, distance_upper_bound=12.000001)[0] <= 12
        if min(len(np.unique(bank[good], axis=0)) for bank in (left, right)) < 3:
            continue
        keep[n] = True
        hits |= good
        details.append([n, len(x), int(good.sum())])
    return keep[labels], labels, details, int(hits.sum())


def site_map(u, v, su, sv, source, target, index):
    """Match grid corners of registered unit cells, with no reuse or overwrites.

    Every unit cell touches exactly one even/even lattice corner. Multiple
    cells may propose the same source or destination corner. Prefer the most
    agreeing cells and resolve ties by destination and source index.
    """
    def sites(x, y, region):
        _, x0, y0, w, h, _ = map(int, region)
        a = (x.astype('i8') - x0 + 1) // 2
        b = (y.astype('i8') - y0 + 1) // 2
        need(np.all((a > 0) & (b > 0) & (a < w-1) & (b < h-1)), 'Patch beyond physical region')
        return b*w + a

    dst = sites(u, v, target)
    src = sites(su, sv, source)
    incoming = slab(source, index).ravel()[src]
    ok = (incoming != 0) & (slab(target, index).ravel()[dst] == 0)
    size = int(source[3])*int(source[4])
    need(size * int(target[3])*int(target[4]) < 2**63, 'Grid too large for paired address')
    keys, votes = np.unique(dst[ok]*size + src[ok], return_counts=True)
    rows = np.argsort(-votes, kind='stable')
    target_ids, source_ids = np.divmod(keys[rows], size)
    _, first = np.unique(target_ids, return_index=True)
    rows = np.sort(first)
    _, first = np.unique(source_ids[rows], return_index=True)
    rows = rows[first]
    a, b = target_ids[rows], source_ids[rows]
    x = source[1] + 2*(b % source[3])
    y = source[2] + 2*(b // source[3])
    faces = slab(source, index).ravel()[b]
    return np.column_stack([a, x, y, faces]).astype('i8')


def read_masks(campaign, info, report, masks, exclusions, pieces):
    """Decode each needed mask block once. Bit 0 is original, bit 1 quarantined."""
    requests = defaultdict(set)
    starts = [b['col0'] for b in report['blocks']]
    for item in info['contacts']:
        for i in (item['id'], item['base']):
            k = int(np.searchsorted(starts, pieces[i, 0], side='right')) - 1
            need(k >= 0 and pieces[i, 1] <= report['blocks'][k]['col1'], 'Split strip block')
            requests[k].add(i)
    decoded = {}
    for n, k in enumerate(sorted(requests)):
        block = report['blocks'][k]
        entry = masks['blocks'][k]
        path = ssd(Path(report['mask']).parent / entry['path'])
        valid = (tifffile.imread(path, maxworkers=2) != 0).astype('u1')
        need(list(valid.shape) == entry['shape'] and valid.sum() == block['complete_px'], 'Reader mask mismatch')
        with np.load(exclusions[k]) as flags:
            valid[flags['y'], flags['x']] |= 2
        for i in requests[k]:
            l, r, t, b, area = pieces[i, :5]
            section = valid[t:b, l-block['col0']:r-block['col0']]
            need((section & 1).sum() == area, ('Source strip area', i))
            decoded[i] = section.copy()
        if n % 50 == 0:
            log('Checking ownership masks', n+1, 'of', len(requests))
    return decoded


def inside(xy, mask, flag):
    x, y = xy.T
    ok = (x >= 0) & (y >= 0) & (x < mask.shape[1]) & (y < mask.shape[0])
    ok[ok] = mask[y[ok], x[ok]] == flag
    return ok


def check_handedness(ranges, handed):
    # A reader strip may span several separate chart intervals and gaps.
    # Reflection affects cells [lo-1,hi) even when only their right node flips.
    mirrored = handed[handed[:,2] != 0]
    starts = np.searchsorted(mirrored[:,0]-1, ranges[:,1], side='left')
    ends = np.searchsorted(mirrored[:,1], ranges[:,0], side='right')
    need(np.array_equal(starts, ends), 'Unsupported contact handedness')


def prepare(c, evidence, report_file, exclusions, dest):
    """Build sparse registered geometry and CT in a separate, restartable directory."""
    from sheet_trail_publish import check_source
    from sheet_trail_render import hands
    evidence = ssd(evidence)
    info = read(evidence/'evidence.json')
    report = read(ssd(report_file))
    ledger = read(ssd(c.run['ledger']))
    need(info['schema'] == 'native-contact-evidence-v1' and info['campaign'] == c.key and
         info['ledger'] == sha(c.run['ledger']) and Path(info['report']).samefile(report_file)
         and info['inputs'][str(info['report'])] == sha(report_file) and
         sha(evidence/'pairs.npz') == info['pairs'], 'Stale contact evidence')
    volume, side, blocks = check_source(report, ledger)
    binding = dict(campaign=c.key, evidence=sha(evidence/'evidence.json'), report=sha(report_file),
                   mask=sha(side), exclusions=[sha(p) for p in exclusions])
    pieces = np.asarray(ledger['piece_list'], 'i8')
    # A reflected chart needs an explicit transform for its normal, cell
    # addresses and sample depth. Only accept matching unreflected inputs.
    handed = hands(report['blocks'])
    pids = [k for row in info['contacts'] for k in (row['id'], row['base'])]
    need(pids and min(pids) >= 0 and max(pids) < len(pieces), 'Missing or out-of-range contact')
    check_handedness(pieces[pids,:2], handed)
    dest.mkdir(exist_ok=True, parents=True)
    space(dest, 5)
    ready = dest/'patches.json'
    if ready.exists():
        need(read(ready)['binding'] == binding, 'Different prefill request')
        return ready
    strip = np.load(c.root/'strips.npy')
    masks = read_masks(c, info, report, blocks, exclusions, pieces)
    records, held, seen = [], [], set()
    reserved = defaultdict(set)
    banks = dict(np.load(evidence/'pairs.npz'))
    # A registered primary fragment and a tray fragment may compete for
    # a location. Earlier accepted placements keep their ownership.
    candidates = sorted(info['contacts'], key=lambda p: (p['kind'] != 'main', -p['proposed'], p['id']))
    need(not {p['id'] for p in candidates}.intersection(p['base'] for p in candidates), 'Nested imports')
    for num, item in enumerate(candidates):
        i, anchor = item['id'], item['base']
        donor, target = int(strip[i, 1]), int(strip[anchor, 1])
        path = evidence/f'{i}.npy'
        need(i not in seen and i not in info['held_on_depth'] and sha(path) == item['index_sha256'],
             ('Invalid donor', i))
        seen.add(i)
        if donor == target:
            held.append([i, 'same physical sheet'])
            continue
        refs = np.load(path)
        l, r, t, b = map(int, pieces[i, :4])
        a, e, h, f = map(int, pieces[anchor, :4])
        need([l,t,r,b] == item['source'] and refs.dtype == np.dtype('i4') and
             refs.min() >= -1 and refs.max() < (r-l)*(b-t), 'Bad source address')
        dx, dy = item['origin']
        y, x = np.nonzero(refs >= 0)
        ids = refs[y, x]
        target_xy = np.column_stack([x+dx-a, y+dy-h])
        eligible = inside(target_xy, masks[anchor], 0) & (masks[i].ravel()[ids] == 1)
        refs[y[~eligible], x[~eligible]] = -1
        y, x = y[eligible], x[eligible]
        ids = refs[y, x]
        source_xy = np.column_stack([ids % (r-l)+l, ids // (r-l)+t])
        z = stacks(volume, source_xy)
        live = z.any(1)
        refs[y[~live], x[~live]] = -1
        pairs = banks[str(i)]
        active = inside(pairs[:, 0]-[l,t], masks[i], 1) & inside(pairs[:, 1]-[a,h], masks[anchor], 1)
        pairs = pairs[active]
        use, labels, details, count = backed(refs, r-l, pairs, [l,t], [dx,dy])
        minimum = 100 if item['kind'] == 'main' else 5
        if count < minimum or use.sum() < 1024:
            held.append([i, 'insufficient surviving evidence'])
            continue
        good = use[y, x]
        u, v = (x[good]+dx).astype('i4'), (y[good]+dy).astype('i4')
        su, sv = source_xy[good].astype('i4').T
        sites = site_map(u, v, su, sv, c.regions[donor], c.regions[target], c.index)
        claimed = reserved[target]
        if claimed:
            sites = sites[~np.isin(sites[:,0], np.fromiter(claimed, dtype='i8'))]
        if len(sites) < 3:
            held.append([i, 'no free seed sites'])
            continue
        claimed.update(map(int, sites[:,0]))
        masks[anchor][v-h,u-a] = 4
        dst = dest/f'{i}.npz'
        tmp = dest/f'{i}.pending.npz'
        np.savez_compressed(tmp, u=u, v=v, su=su, sv=sv, z=z[good], sites=sites)
        tmp.replace(dst)
        records.append(dict(id=i, base=anchor, kind=item['kind'], donor=donor, region=target,
                            pixels=len(u), unique=len(np.unique(ids[good])), seeds=len(sites),
                            pairs=count, components=details, sha256=sha(dst)))
        if num % 50 == 0:
            log('Registered', num+1, 'of', len(candidates), 'placements')
    need(records, 'No supported contacts survived registration')
    result = dict(schema='registered-sheet-patches-v1', binding=binding, accepted=records, held=held,
                  total={key:sum(p[key] for p in records) for key in ('pixels', 'unique', 'seeds', 'pairs')})
    save(ready, result)
    log('Before hole fill', len(records), 'registrations', result['total'], len(held), 'held')
    return ready


def registration_groups(package, report, pieces, side, exclusions, identity):
    """Bind the exact patch files used in the solve to the receiving reader blocks."""
    doc = read(ssd(package))
    pin = doc['binding']
    need(doc['schema'] == 'registered-sheet-patches-v1'
         and identity['registration']['package'] == sha(package)
         and pin['evidence'] == identity['registration']['evidence']
         and pin['report'] == identity['input_report'] and pin['mask'] == sha(side)
         and pin['exclusions'] == [sha(p) for p in exclusions], 'Registration publication identity')
    groups = defaultdict(list)
    starts = [b['col0'] for b in report['blocks']]
    for item in doc['accepted']:
        left, right = pieces[item['base'], :2]
        k = int(np.searchsorted(starts, left, side='right'))-1
        need(k >= 0 and right <= report['blocks'][k]['col1'], 'Invalid receiving block')
        groups[k].append((package.parent / f"{item['id']}.npz", item))
    return groups


def install_columns(group, volume, block, mask, pieces):
    """Reserve aliases first. Recheck original CT byte-for-byte and keep the inverse lookup."""
    if not group:
        return None, {}
    saved = []
    for path, row in group:
        need(sha(ssd(path)) == row['sha256'], 'Changed registered patch')
        with np.load(path) as data:
            u, v, z, su, sv = (data[k] for k in ('u', 'v', 'z', 'su', 'sv'))
        donor, base = row['id'], row['base']
        for i, x, y in ((base,u,v), (donor,su,sv)):
            l, r, t, b = pieces[i,:4]
            need(((x >= l) & (x < r) & (y >= t) & (y < b)).all(), 'Alias outside strip')
        need(z.dtype == np.uint8 and z.shape == (row['pixels'],21) and z.any(1).all()
             and np.array_equal(stacks(volume, np.column_stack((su,sv))), z), 'Donor CT changed')
        saved.append((u,v,z,np.full(len(u),base,'i4'),np.full(len(u),donor,'i4'),su,sv))
    u,v,z,ids,donors,su,sv = map(np.concatenate, zip(*saved))
    x = u-block['col0']
    need(len(np.unique((u.astype('i8')<<32)+v)) == len(u) and not mask[v,x].any(),
         'Ambiguous or occupied registration')
    mask[v,x] = 255
    trace = dict(source_u=su, source_v=sv, donor=donors, receiver=ids)
    return (u,v,np.ones(len(u),'u1'),z,ids), trace
