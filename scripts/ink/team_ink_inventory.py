"""Inventory of the Vesuvius Challenge team's ink ground truth for a scroll, against our unwrapped boxes.

For every segment under s3://vesuvius-challenge-open-data/<scroll>/segments/ this lists
  * ink-labels/    human ink annotations (volume they were drawn on, date, zarr levels)
  * ink-detection/ the team's model ink maps (which scan they were predicted from)
  * surface-volumes/ the team's own renders of the segment (one per scan)
  * mesh/          the segment surface as tifxyz, one per scan frame
and downloads the segment's tifxyz in the native scan frame (a few MB) to measure its 3-D extent,
which is then intersected with the bounding boxes of our unwrapped PHerc0139 boxes.

    python/.venv/Scripts/python.exe scripts/ink/team_ink_inventory.py --scroll PHerc0139 \
        --native-tag 9.362um --out output/ink_sf_domain_20260929/inventory

Analysis only: nothing here feeds a deliverable.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

S3 = 'https://vesuvius-challenge-open-data.s3.amazonaws.com/'
NS = {'s': 'http://s3.amazonaws.com/doc/2006-03-01/'}

# Our unwrapped PHerc0139 boxes (z0, z1, y0, y1, x0, x1), level-0 voxels of the 9.362 um scan.
BOXES = {
    'PHerc0139_4x5x5': (4352, 4864, 3072, 3712, 2560, 3200),
    'PHerc0139_10x10x10': (4352, 5632, 2816, 4096, 2304, 3584),
    'PHerc0139_21x21x21': (4352, 7040, 2048, 4736, 1536, 4224),
}


def ls(prefix, delimiter=True):
    out, files, tok = [], [], None
    while True:
        q = {'list-type': '2', 'prefix': prefix}
        if delimiter:
            q['delimiter'] = '/'
        if tok:
            q['continuation-token'] = tok
        x = None
        for att in range(6):
            try:
                x = ET.fromstring(urllib.request.urlopen(S3 + '?' + urllib.parse.urlencode(q), timeout=60).read())
                break
            except Exception:
                time.sleep(2 * (att + 1))
        if x is None:
            raise RuntimeError(f'S3 listing failed: {prefix}')
        out += [p.find('s:Prefix', NS).text for p in x.findall('s:CommonPrefixes', NS)]
        files += [(c.find('s:Key', NS).text, int(c.find('s:Size', NS).text)) for c in x.findall('s:Contents', NS)]
        t = x.find('s:NextContinuationToken', NS)
        if t is None:
            return out, files
        tok = t.text


def download(key, path, size=None):
    """Resumable single-object download; raises FileNotFoundError at once on a 404 (an absent zarr chunk
    is the fill value, not a transient failure) and RuntimeError after 6 failed attempts otherwise."""
    import urllib.error
    path = Path(path)
    if path.exists() and (size is None or path.stat().st_size == size):
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.part')
    for att in range(6):
        try:
            with urllib.request.urlopen(S3 + urllib.parse.quote(key), timeout=120) as r, open(tmp, 'wb') as f:
                while True:
                    b = r.read(1 << 22)
                    if not b:
                        break
                    f.write(b)
            if size is None or tmp.stat().st_size == size:
                tmp.replace(path)
                return path
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                raise FileNotFoundError(key) from e
            time.sleep(5 * (att + 1))
        except Exception:
            time.sleep(5 * (att + 1))
    raise RuntimeError(f'download failed: {key}')


def label_sets(seg_prefix):
    """ink-labels/<volume>/<date>/<name>.zarr -> one row per label zarr."""
    _, files = ls(seg_prefix + 'ink-labels/', delimiter=False)
    sets = {}
    for k, sz in files:
        rel = k[len(seg_prefix + 'ink-labels/'):]
        parts = rel.split('/')
        zi = next((i for i, p in enumerate(parts) if p.endswith('.zarr')), None)
        if zi is None:
            key = '/'.join(parts[:-1]) or '.'
            sets.setdefault(key, {'files': 0, 'bytes': 0, 'loose': []})
            sets[key]['loose'].append(parts[-1])
        else:
            key = '/'.join(parts[:zi + 1])
            sets.setdefault(key, {'files': 0, 'bytes': 0, 'loose': []})
        sets[key]['files'] += 1
        sets[key]['bytes'] += sz
    return sets


def tifxyz_extent(local_dir):
    import tifffile
    x = tifffile.imread(local_dir / 'x.tif').astype(np.float64)
    y = tifffile.imread(local_dir / 'y.tif').astype(np.float64)
    z = tifffile.imread(local_dir / 'z.tif').astype(np.float64)
    valid = (x != -1) & (y != -1) & (z > 0) & np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    meta = json.loads((local_dir / 'meta.json').read_text())
    if not valid.any():
        return dict(valid_px=0, meta=meta)
    xs, ys, zs = x[valid], y[valid], z[valid]
    return dict(grid_hw=list(x.shape), valid_px=int(valid.sum()), meta=meta,
                zyx_min=[float(zs.min()), float(ys.min()), float(xs.min())],
                zyx_max=[float(zs.max()), float(ys.max()), float(xs.max())])


def box_overlap(ext, box, local_dir):
    """Fraction of the segment's valid tifxyz samples inside the box (samples, not area)."""
    import tifffile
    z0, z1, y0, y1, x0, x1 = box
    x = tifffile.imread(local_dir / 'x.tif')
    y = tifffile.imread(local_dir / 'y.tif')
    z = tifffile.imread(local_dir / 'z.tif')
    valid = (x != -1) & (y != -1) & (z > 0)
    inside = valid & (z >= z0) & (z < z1) & (y >= y0) & (y < y1) & (x >= x0) & (x < x1)
    return float(inside.sum()) / max(int(valid.sum()), 1), int(inside.sum())


def one_segment(scroll, seg_prefix, native_tag, cache):
    name = seg_prefix.rstrip('/').split('/')[-1]
    subs, _ = ls(seg_prefix)
    row = {'segment': name, 'subdirs': [s.rstrip('/').split('/')[-1] for s in subs]}
    if seg_prefix + 'ink-labels/' in subs:
        row['ink_labels'] = label_sets(seg_prefix)
    if seg_prefix + 'ink-detection/' in subs:
        _, f = ls(seg_prefix + 'ink-detection/')
        row['ink_maps'] = [{'file': k.split('/')[-1], 'bytes': s} for k, s in f]
    if seg_prefix + 'surface-volumes/' in subs:
        d, _ = ls(seg_prefix + 'surface-volumes/')
        row['surface_volumes'] = [x.rstrip('/').split('/')[-1] for x in d]
    if seg_prefix + 'mesh/' in subs:
        d, f = ls(seg_prefix + 'mesh/')
        row['meshes'] = [x.rstrip('/').split('/')[-1] for x in d] + [k.split('/')[-1] for k, _ in f]
        native = [x for x in d if native_tag in x and x.rstrip('/').endswith('.tifxyz')]
        if native:
            nd = native[0]
            local = cache / name / nd.rstrip('/').split('/')[-1]
            _, nf = ls(nd)
            for k, s in nf:
                if k.split('/')[-1] in ('x.tif', 'y.tif', 'z.tif', 'meta.json'):
                    download(k, local / k.split('/')[-1], s)
            row['native_tifxyz'] = nd.rstrip('/').split('/')[-1]
            ext = tifxyz_extent(local)
            row['native_extent'] = ext
            if ext.get('valid_px'):
                row['box_overlap'] = {}
                for bname, box in BOXES.items():
                    frac, n = box_overlap(ext, box, local)
                    row['box_overlap'][bname] = {'frac': round(frac, 4), 'samples': n}
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scroll', default='PHerc0139')
    ap.add_argument('--native-tag', default='9.362um')
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / 'tifxyz_native'
    segs, _ = ls(f'{a.scroll}/segments/')
    with ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(lambda s: one_segment(a.scroll, s, a.native_tag, cache), segs))
    (out / f'{a.scroll.lower()}_team_ink_inventory.json').write_text(json.dumps(rows, indent=1))
    lines = []
    for r in rows:
        lab = r.get('ink_labels', {})
        ov = r.get('box_overlap', {})
        e = r.get('native_extent', {})
        lines.append(
            f"{r['segment']:48s} labels={len(lab):d} maps={len(r.get('ink_maps', [])):d} "
            f"sv={','.join(v.split('-')[0] for v in r.get('surface_volumes', []))} "
            f"zyx_min={[round(v) for v in e.get('zyx_min', [])]} zyx_max={[round(v) for v in e.get('zyx_max', [])]} "
            + ' '.join(f"{b.split('_')[1]}={v['frac']:.3f}" for b, v in ov.items()))
    (out / f'{a.scroll.lower()}_team_ink_inventory.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
