"""Convert a checked global contact layout into native, addressable donor placements.

The comparison is used for registration only. All values handed to joined-sheet
repair come from the original 21-layer reader and physical face index.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

import scroll_contact_layout as contact
from make_scroll_contact_cases import overlap_distances

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'assemble'))
from sheet_trail_grid import log, need, read, save, sha, space, ssd, storage


def evidence(root, base, layout, relocations, out):
    """Pin both sets of fits to the same reader and mesh coordinate frame."""
    pin = read(root / 'campaign.json')
    grid = read(root / 'grid.json')
    view = read(layout)
    need(view['schema'] == 'contact-comparison-v2', 'A triangle-checked contact layout is required')
    parent = Path(view['base'])
    doc = read(parent)
    need(sha(parent) == view['base_sha256'] and doc['sheet'] == view['sheet'] == pin['sheet']
         and doc['base_sha256'] == view['model'] == (pin.get('reader_model') or pin['policy']['ink'])['sha256']
         and view['model'] == sha(ssd(pin['paths'][0]))
         and Path(doc['ledger']).samefile(pin['ledger'])
         and sha(pin['ledger']) == doc['recovery']['ledger_sha256'], 'Different reader, model or ledger')
    review = storage.layout_reads(Path(doc['layout_directory']))
    need(review.samefile(storage.layout_reads(Path(grid['review']))) and
         sha(root / 'grid.json') == pin['hashes']['grid.json'], 'Different completed layout')
    ledger = read(pin['ledger'])
    inputs = {str(layout): sha(layout), str(parent): sha(parent), str(base): sha(base)}
    report = read(base)
    need(ledger['covered_px'] == report['complete_px'] and
         ledger['params']['du'] == ledger['params']['dv'] == 1, 'Unexpected reader grid')
    main = {p['id']: p for p in doc['pieces']}
    keep = {p['id']: p for p in view['contacts']}
    need(len(keep) == len(view['contacts']) and not set(keep).intersection(view['held_on_depth']),
         'Duplicate or withheld contact')
    pairs, contacts = {}, []
    screens = {}
    seen = set(main) | {p['id'] for p in doc['recovery']['pieces']}

    def register(p, index, markers, kind):
        i = p['id']
        l, r, t, b, _, _, is_tray = ledger['piece_list'][i]
        a = main[p['base']]
        ax, ar, ay, ab, *_ = ledger['piece_list'][a['id']]
        need(i not in pairs and i != a['id'] and a['source'] == [ax, ay, ar, ab] and
             p['source']['source'] == [l, t, r, b] and a['turn'] == 'none'
             and bool(is_tray) == (kind != 'main'), 'Invalid donor or anchor')
        left, right = contact.paired_cells(p, markers, a)
        offset = np.array(p['origin'], dtype='i8') + [ax-a['x'], ay-a['y']]
        banks = np.stack((left + [l, t], right + offset), axis=1).astype('i4')
        pairs[i] = banks
        np.save(out / f'{i}.npy', index, allow_pickle=False)
        contacts.append(dict(id=i, base=a['id'], kind=kind, origin=offset.tolist(), source=[l, t, r, b],
                             index_sha256=sha(out / f'{i}.npy'), proposed=int((index >= 0).sum())))
    for record in view['sources']:
        folder = Path(record['path'])
        paths = read(folder/'recovered/selection.json')['inputs']['resolved']
        need(base.samefile(paths[4]) and (ssd(report['zarr'])/'0').samefile(paths[3]) and
             Path(pin['ledger']).samefile(paths[5]), 'Wrong measured CT')
        for name, h in record['digests'].items():
            need(sha(folder / name) == h, ('Changed contact evidence', name))
            inputs[str(folder / name)] = h
        marks = dict(np.load(folder / 'profiles.npz'))
        for p, idx, _ in contact.placements(folder, parent, doc, seen):
            if p['id'] not in keep:
                continue
            row = keep[p['id']]
            need(all(p[k] == v for k, v in row.items()), 'Comparison and native selection disagree')
            register(p, idx, marks, 'tray')
        log('Verified source projections', len(contacts))
    need(set(pairs) == set(keep), 'Missing contact evidence')
    if view['moves']:
        move_file = Path(view['motion_file'])
        markers = dict(np.load(move_file.parent / 'profiles.npz'))
        need(read(move_file) == view['moves'], 'Changed component movements')
        inputs[str(move_file)] = sha(move_file)
        cache = Path(doc['recovery']['prediction_cache'])
        tray = {p['id']: p for p in doc['recovery']['pieces']}
        for p in view['moves']:
            i = p['id']
            src = tray[i]
            data = contact.rec.maps(doc, [src.copy()], {str(i): src['mask_sha256']}, cache)[i]
            old, new = contact.realignment(src, data, p, markers, main[p['base']])
            y, x = np.nonzero(old)
            xy = contact.rigid_cells(np.column_stack([x, y]), p['matrix'], p['pivot']) - p['origin']
            ids = np.full(new.shape, -1, 'i4')
            ids[xy[:, 1], xy[:, 0]] = y * data.shape[1] + x
            register(dict(p, source=src), ids, markers, 'component')
    if relocations:
        proof = read(relocations / 'replay.json')
        need(proof['native_reversible'] and proof['folded']['all_rows_match'], 'Unverified native moves')
        for name, key in [('indices.npz', 'indices'), ('fields.npz', 'fields'), ('placements.json', 'placements')]:
            path = relocations / name
            need(sha(path) == proof[key], ('Changed main registration', name))
            inputs[str(path)] = proof[key]
        path = relocations.parents[1] / 'placed/full_ct.npz'
        inputs[str(path)] = sha(path)
        markers = dict(np.load(path))
        with np.load(relocations/'indices.npz') as idx, np.load(relocations/'fields.npz') as fields:
            for p in read(relocations / 'placements.json')['selected']:
                i = p['id']
                need(not p['decision'] and p['held_median'] <= 8 and p['held_p90'] <= 28 and
                     p['held15'] >= .65*p['test'] and p['open'] >= .90 and p['paired_after'] >= 100
                     and p['inside'] >= .90*p['new'] and p['distinct'] >= .85*p['area']
                     and main[i]['turn'] == 'none' and p['source'] == main[i]['source'], 'Unverified main donor')
                p = dict(p, source=main[i])
                index = idx[str(i)]
                contact.verify_fit(p, index, fields[str(i)])
                register(p, index, markers, 'main')
    need(not set(pairs).intersection(p['base'] for p in contacts), 'A copied donor cannot seed another placement')
    log('Measuring actual source triangles for', len(pairs), 'placements')
    full = np.concatenate(list(pairs.values()))
    uniq, inverse = np.unique(full.reshape(-1, 4), axis=0, return_inverse=True)
    _, distance, depth, align = overlap_distances(review, uniq.reshape(-1, 2, 2))
    good = contact.close_banks(distance, depth, align)[inverse.ravel()]
    start = 0
    for i, query in pairs.items():
        screens[str(i)] = query[good[start:start+len(query)]]
        start += len(query)
    np.savez_compressed(out/'pairs.npz', **screens)
    info = dict(schema='native-contact-evidence-v1', campaign=sha(root/'campaign.json'), ledger=sha(pin['ledger']),
                review=str(review), report=str(base), inputs=inputs, pairs=sha(out/'pairs.npz'),
                contacts=contacts, held_on_depth=view['held_on_depth'])
    save(out/'evidence.json', info)
    log('Contact witnesses on measured faces', int(good.sum()), 'of', len(good))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('campaign', type=Path)
    ap.add_argument('report', type=Path)
    ap.add_argument('comparison', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--relocations', type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    out = ssd(args.out)
    space(out, 4)
    need(not (out/'evidence.json').exists(), 'Use a fresh evidence folder')
    evidence(ssd(args.campaign), ssd(args.report), args.comparison.resolve(), args.relocations, out)


if __name__ == '__main__':
    main()
