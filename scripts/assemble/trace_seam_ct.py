"""Check proposed joins against the original CT from both sides of the seam.

The scan is sampled normal to the native triangles. Independent profiles tracked
from opposite banks must reach the same neighbourhood. A flat profile, a gap in
the raw scan or disagreement produces no confirmation. This is local supporting
evidence only. It never inserts or moves a mesh vertex.
"""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
from scipy.ndimage import map_coordinates


def track(profiles, step=.5, radius=8, search=6):
    """Track a contrast-normalized profile to the middle from each end."""
    middle = len(profiles)//2
    if middle < 2 or len(profiles) != 2*middle+1 or profiles.shape[1] != 2*(radius+search)+1:
        raise ValueError('Unexpected CT sampling grid')
    if not np.all(np.isfinite(profiles)) or np.any(profiles <= 0):
        return dict(result='missing data')
    windows = np.lib.stride_tricks.sliding_window_view(profiles, 2*radius+1, axis=1)
    contrast = windows.std(axis=2)
    unit = (windows-windows.mean(axis=2, keepdims=True))/np.maximum(contrast[..., None], 1.e-6)
    if min(contrast[0, search], contrast[-1, search]) < 10:
        return dict(result='flat shoulder')
    runs = []
    for direction in (1, -1):
        scores = np.full(2*search+1, -np.inf)
        scores[search] = 0.
        ref = unit[::direction][0, search]
        parents = []
        for j in range(1, middle+1):
            sample = unit[::direction][j]
            corr = np.mean(ref*sample, axis=1)
            # Moves of at most one working voxel per step in a bounded corridor.
            delta = np.subtract.outer(np.arange(len(scores)), np.arange(len(scores)))
            costs = scores[None, :] - np.where(abs(delta) <= 2, .045*delta**2, np.inf)
            parents.append(costs.argmax(axis=1))
            scores = np.where(contrast[::direction][j] >= 8, corr+costs.max(axis=1), -np.inf)
        if not np.isfinite(scores).any():
            return dict(result='flat interior')
        index = int(scores.argmax())
        path = [index]
        for values in reversed(parents):
            path.append(int(values[path[-1]]))
        path.reverse()
        observed = unit[::direction][np.arange(middle+1), path]
        corr = np.mean(observed[1:]*ref, axis=1)
        runs.append(dict(offset=float((index-search)*step), least=float(corr.min()), mean=float(corr.mean()),
                         clipped=bool(min(path) == 0 or max(path) == 2*search)))
    a, b = runs
    # A double peak can match *either* shoulder at the midpoint, even when
    # one bank follows one layer and the far bank follows its neighbour.
    # Demand independent agreement on the shape of the two references.
    shoulders = float(np.mean(unit[0, search] * unit[-1, search]))
    result = 'consistent'
    if any(r['clipped'] for r in runs):
        result = 'search limit'
    elif abs(a['offset']-b['offset']) > 1.0:
        result = 'two traces disagree'
    elif max(abs(r['offset']) for r in runs) > 1.5:
        result = 'off fitted surface'
    elif min(a['least'], b['least']) < .5 or min(a['mean'], b['mean']) < .75:
        result = 'weak profile'
    elif shoulders < .5:
        result = 'different shoulders'
    return dict(result=result, from_low=a, from_high=b, shoulder_correlation=shoulders)


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Scan:
    """Read the campaign's uncompressed uint8 L2 cubes. Unavailable samples stay unknown."""
    def __init__(self, root, receipts):
        self.root = root
        self.receipts = receipts
        info = json.loads((root/'.zarray').read_bytes())
        if (info['chunks'] != [128]*3 or info['order'] != 'C' or info['compressor'] is not None
                or np.dtype(info['dtype']) != np.uint8 or info.get('filters')):
            raise ValueError('Expected uncompressed byte CT with 128-voxel chunks')

    @lru_cache(maxsize=32)
    def chunk(self, z, y, x):
        name = f'{z}/{y}/{x}'
        if 'raw/'+name not in self.receipts:
            return None
        data = (self.root/name).read_bytes()
        if sha(data) != self.receipts['raw/'+name]:
            raise ValueError(f'CT receipt mismatch for {name}')
        return np.frombuffer(data, 'u1').reshape((128,)*3)

    def sample(self, points):
        p = points.reshape(-1, 3)
        lo = np.floor(p.min(0)).astype(int)
        hi = np.ceil(p.max(0)).astype(int)+1
        box = np.zeros(hi-lo, dtype=np.uint8)
        first = lo//128
        for i in np.ndindex(tuple((hi-1)//128-first+1)):
            q = first+i
            chunk = self.chunk(*q)
            if chunk is None:
                continue
            a = np.maximum(lo, 128*q)
            b = np.minimum(hi, 128*(q+1))
            block = lambda start: tuple(slice(l, r) for l,r in zip(a-start, b-start))
            box[block(lo)] = chunk[block(128*q)]
        # A masked voxel in the interpolation stencil must not become a dark
        # band that the two traces can "agree" on. Exact lattice points have
        # zero weight on their neighbours and remain usable.
        grid = (p-lo).T
        values = map_coordinates(box, grid, order=1, output=float)
        invalid = map_coordinates(box == 0, grid, order=1, output=float)
        values[invalid > 0] = np.nan
        return values.reshape(points.shape[:-1])


def triangles(folder, cube, expected, faces):
    path = folder/'dump'/cube/(cube+'_step12_final')/(cube+'_step12_final_all.vmesh')
    raw = path.read_bytes()
    if sha(raw) != expected:
        raise ValueError(f'Source mesh changed for {cube}')
    nv, nf, vo, _, fo = struct.unpack_from('<5Q', raw, 24)
    v = np.frombuffer(raw, '<f4', nv*3, vo).reshape(-1, 3)
    tri = np.frombuffer(raw, '<i4', nf*3, fo).reshape(-1, 3)
    return v[tri[faces]].astype(float)


def profiles(scan, pair, axis, plane):
    edges = []
    normals = []
    for tri in pair:
        edge = tri[abs(tri[:,axis]-plane)<=.002]
        if len(edge) != 2:
            raise ValueError('Witness is no longer a rim edge')
        edges.append(edge.mean(0))
        normal = np.cross(tri[1]-tri[0], tri[2]-tri[0])
        normals.append(normal/np.linalg.norm(normal))
    n = np.sum(normals, axis=0)
    n /= np.linalg.norm(n)
    tangent = np.eye(3)[axis]-n*n[axis]
    if np.linalg.norm(tangent) < .2:
        return None
    tangent /= np.linalg.norm(tangent)
    across = np.cross(n, tangent)
    # 16 working voxels from shoulder to shoulder. Sample at half-voxel
    # resolution through the layers, averaging over three parallel traces.
    lines = (np.mean(edges, axis=0) + np.arange(-8,9)[:,None,None,None]*tangent
             + .5*np.arange(-14,15)[None,:,None,None]*n + np.arange(-1,2)[None,None,:,None]*across)
    samples = scan.sample(lines)
    samples[samples == 0] = np.nan
    return samples.mean(2)


def run(candidate, staged):
    raw = candidate.read_bytes()
    doc = json.loads(raw)
    if doc['schema'] != 'native-seam-candidates-v1':
        raise ValueError('Expected a native grid probe')
    scan = Scan(staged/'raw.zarr/0', json.loads((staged/'staged.json').read_bytes()))
    rows = []
    for row in doc['comparisons']:
        contacts = [c for c in row['contacts'] if not c['opposed']]
        if not contacts:
            continue
        faces = np.array([c['faces'] for c in contacts])
        sides = [triangles(Path(doc['mesh']), cube, digest, ix)
                 for cube, digest, ix in zip(row['cubes'], row['sha256'], faces.T)]
        for k, pair in enumerate(zip(*sides)):
            p = profiles(scan, pair, 'ZYX'.index(doc['axis']), doc['plane'])
            record = track(p) if p is not None else dict(result='tangent to cut')
            rows.append(dict(name=' / '.join(row['cubes']), witness=k, **record))
    return dict(schema='seam-ct-profiles-v1', cases_sha256=sha(raw), contacts=rows)


def supported(candidate, trace):
    """Export all two-sided matches for assembly replay, before inspecting the fit.

    This produces a review queue. A person still has to decide which examples
    belong in the permanent release fixtures. Never filter on the fit outcome.
    """
    raw = candidate.read_bytes()
    doc = json.loads(raw)
    if (trace['schema'] != 'seam-ct-profiles-v1' or doc['schema'] != 'native-seam-candidates-v1'
            or trace['cases_sha256'] != sha(raw)):
        raise ValueError('Trace does not match the native seam candidates')
    contacts = iter(trace['contacts'])
    cases = []
    for row in doc['comparisons']:
        name = ' / '.join(row['cubes'])
        pairs = []
        samples = []
        for index, hit in enumerate(h for h in row['contacts'] if not h['opposed']):
            result = next(contacts, None)
            if not result or (result['name'], result['witness']) != (name, index):
                raise ValueError('Missing, reordered or duplicate trace')
            if result['result'] == 'consistent':
                if result.get('shoulder_correlation', -1) < .5:
                    raise ValueError('Unvalidated shoulder profiles')
                pairs.append(hit['pair'])
                samples.append(index)
        if pairs:
            cases.append(dict(name=name, expect='continuous', pairs=pairs, samples=samples))
    if next(contacts, None) is not None:
        raise ValueError('Unexpected trace')
    return dict(schema='assembly-seam-cases-v1', candidates_sha256=sha(raw), cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('staged', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--supported-out', type=Path, help='Separate replay queue for manual review')
    args = parser.parse_args()
    result = run(args.candidate, args.staged)
    args.out.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    if args.supported_out:
        args.supported_out.write_text(json.dumps(supported(args.candidate, result), indent=2)+'\n', encoding='utf-8')
    from collections import Counter
    print(Counter(c['result'] for c in result['contacts']))


if __name__ == '__main__':
    main()
