"""Replay approved seam witnesses on any placement of the same scanner volume.

Usage from the repository root:
    python scripts/assemble/check_assembly_seams.py CASES.json REVIEW --out result.json

A case references scanner coordinates on original faces, never a page number
or an output pixel address. Missing and ambiguous witnesses fail closed.
This checks joins on a finished, composed review, before reader packing.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'first_letters'))
from trailfill_guard import INDEX, chart_index, mesh_info


def face_hits(point, triangles, tolerance):
    """Barycentric projection onto actual faces. Orphans are never searched."""
    a, b, c = triangles.astype(float).transpose(1, 0, 2)
    d = point - a
    u, v = b-a, c-a
    n = np.cross(u, v)
    norm = np.einsum('ij,ij->i', n, n)
    valid = norm > 1e-18
    norm[~valid] = 1
    h = np.einsum('ij,ij->i', d, n)
    s = np.einsum('ij,ij->i', np.cross(d, v), n)/norm
    t = np.einsum('ij,ij->i', np.cross(u, d), n)/norm
    pos = np.column_stack((1.-s-t, s, t))
    valid &= (pos.min(1) >= -1e-6) & (h*h <= tolerance*tolerance*norm)
    return np.flatnonzero(valid), pos[valid]


def project(layout, points, tolerance):
    mesh, rows, _, _ = chart_index(layout)
    nv, nf, vo, uo, fo = mesh_info(mesh)
    if mesh.stat().st_size != fo+12*nf:
        raise ValueError('Expected a 32-bit triangle index')
    with Path(str(mesh)+'.chartidx').open('rb') as stream:
        saved = INDEX.unpack(stream.read(INDEX.size))[-2]
    if int(mesh.stat().st_mtime) != saved:
        raise ValueError('Stale chart index')
    xyz = np.memmap(mesh, '<f4', 'r', vo, (nv, 3))
    uv = np.memmap(mesh, '<f8', 'r', uo, (nv, 2))
    faces = np.memmap(mesh, '<i4', 'r', fo, (nf, 3))
    # A tree of the probes keeps this linear in the size of the chart index.
    probes = cKDTree(points)
    hits = [[] for _ in points]
    charts = set()
    for start in range(0, len(rows), 32768):
        group = rows[start:start+32768]
        mid = (group['lo']+group['hi'])*.5
        rad = (group['hi']-group['lo']).max(1)*.5 + tolerance
        for row, ids in zip(group, probes.query_ball_point(mid, rad, p=np.inf)):
            if not ids:
                continue
            pp = points[ids]
            inside = ((pp >= row['lo']-tolerance) & (pp <= row['hi']+tolerance)).all(1)
            if not inside.any():
                continue
            tri = faces[int(row['f0']):int(row['f1'])]
            if not len(tri):
                continue
            if tri.min() < int(row['v0']) or tri.max() >= int(row['v1']):
                raise ValueError('Face crosses the indexed chart span')
            corners = xyz[tri]
            low, high = corners.min(1)-tolerance, corners.max(1)+tolerance
            chart = int(row['id'])
            for j in np.asarray(ids)[inside]:
                point = points[j]
                cand = np.flatnonzero(((point >= low) & (point <= high)).all(1))
                if not len(cand):
                    continue
                index, bary = face_hits(point, corners[cand], tolerance)
                for k, weights in zip(index, bary):
                    hits[j].append((chart, weights @ uv[tri[cand[k]]]))
                    charts.add(chart)
    regions = {}
    with (Path(layout)/'region_pack.csv').open(newline='') as file:
        reader = csv.reader(file)
        fields = next(reader)
        cid, rid = fields.index('chart'), fields.index('protected_region')
        for row in reader:
            chart = int(row[cid])
            if chart in charts:
                if chart in regions or int(row[rid]) < 0:
                    raise ValueError(f'Invalid region assignment for chart {chart}')
                regions[chart] = int(row[rid])
    result = []
    for options in hits:
        if not options:
            result.append(None)
            continue
        chart, addr = options[0]
        if any(regions[k] != regions[chart] or np.linalg.norm(addr-other) > .01 for k, other in options):
            result.append(None)
            continue
        result.append((regions[chart], addr))
    return result


def assess(cases, points, locations):
    reports = []
    off = 0
    for case in cases:
        want = case['expect']
        if want not in ('continuous', 'separate') or not case['pairs']:
            raise ValueError('Expect continuous or separate with at least one witness')
        failures = []
        for k in range(len(case['pairs'])):
            i, j = off+2*k, off+2*k+1
            a, b = locations[i], locations[j]
            reason = None
            if a is None or b is None:
                reason = 'missing or ambiguous face'
            elif want == 'separate':
                if a[0] == b[0]:
                    reason = 'conflicting material in one region'
            elif a[0] != b[0]:
                reason = 'split across regions'
            else:
                length = np.linalg.norm(points[i]-points[j])
                ratio = np.linalg.norm(a[1]-b[1])/length if length > 0 else np.nan
                if not .9 <= ratio <= 1.1:
                    reason = 'discontinuous placement'
            if reason:
                failures.append(dict(witness=k, reason=reason))
        off += 2*len(case['pairs'])
        reports.append(dict(name=case['name'], expect=want, checked=len(case['pairs']), failures=failures))
    if off != len(points) or len(points) != len(locations) or not reports:
        raise ValueError('Incomplete seam replay')
    return reports


def screen_contacts(doc):
    """Try the aligned crossings as hypotheses. Opposing faces require review."""
    if doc['schema'] != 'native-seam-candidates-v1':
        raise ValueError('Expected native rim candidates')
    cases = []
    for row in doc['comparisons']:
        if row['status'] != 'compared':
            continue
        pairs = [hit['pair'] for hit in row['contacts'] if not hit['opposed']]
        if pairs:
            cases.append(dict(name=' / '.join(row['cubes']), expect='continuous', pairs=pairs))
    return cases


def run(catalog, layout, *, screen=False):
    raw = catalog.read_bytes()
    doc = json.loads(raw)
    if screen:
        cases = screen_contacts(doc)
        if not cases:
            raise ValueError('No aligned contacts to screen')
    elif doc['schema'] == 'assembly-seam-cases-v1':
        cases = doc['cases']
    else:
        raise ValueError('Unsupported case format')
    pairs = np.asarray([pair for case in cases for pair in case['pairs']], dtype=float)
    if pairs.ndim != 3 or pairs.shape[1:] != (2, 3) or not np.isfinite(pairs).all():
        raise ValueError('Expected pairs of finite scanner ZYX points')
    points = pairs.reshape(-1, 3)
    reports = assess(cases, points, project(layout, points, .002))
    result = dict(cases_sha256=hashlib.sha256(raw).hexdigest(), layout=str(layout.resolve()), cases=reports)
    if screen:
        return dict(**result, schema='assembly-seam-screen-v1',
                    missing_sides=sum(r['status'] == 'missing' for r in doc['comparisons']),
                    opposed=sum(h['opposed'] for r in doc['comparisons'] for h in r['contacts']))
    return dict(**result, schema='assembly-seam-replay-v1', passed=all(not row['failures'] for row in reports))


def assembly_digest(record):
    """The Windows driver originally stored its digest in the sealed inventory."""
    digest = record.get('engine_sha256')
    if record.get('schema') == 'layer-assembly-driver-v2':
        if record.get('status') != 'complete' or record.get('completed_through') not in ('assembly', 'review'):
            raise ValueError('Assembly did not complete')
        identity = record['input_identity']
        raw = Path(identity['path']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != identity['sha256']:
            raise ValueError('Assembly input manifest changed')
        pinned = json.loads(raw)['engine']
        if pinned['path'] != record['engine'] or (digest and digest != pinned['sha256']):
            raise ValueError('Assembly identity disagrees with inventory')
        digest = pinned['sha256']
    if not digest:
        raise ValueError('Missing assembly identity')
    return digest


def qualification(role, candidate, plans, directory, *, previous=None):
    """Replay the tracked fixtures on the proposed build's own review.

    A take-in may pin the public record for export while the actual assembly
    came from a private binary. Use the executed stage, never that export pin.
    """
    catalogs = sorted(directory.glob('*.json'))
    if not catalogs or not plans or not isinstance(plans, (list, tuple)):
        raise ValueError(f'{role} needs candidate seam evidence. Supply --seam-plan for each '
                         f'assembly seam catalog in {directory}')
    stages = {'asm_ribbon': ('layout', 'grow'), 'asm_ribbon_assembly': ('layout',),
              'asm_ribbon_grow': ('grow',)}[role]
    def digests(entry):
        return {entry['sha256'], *(e['sha256'] for e in entry.get('twins', {}).values())}

    binaries = digests(candidate)
    if previous:
        # A twin-only update must be exercised on the updated platform.
        binaries -= digests(previous)
    inputs = []
    for plan in plans:
        raw = Path(plan).read_bytes()
        doc = json.loads(raw)
        inputs.append((doc, hashlib.sha256(raw).hexdigest()))
    results = []
    for catalog in catalogs:
        spec = json.loads(catalog.read_bytes())
        scroll = spec['scroll']
        # A recovered boundary can be completely outside the original box.
        # A second plan for the same scroll must explicitly identify its fixture.
        scope = spec.get('seam_scope')
        matches = [(p, sha) for p, sha in inputs
                   if p.get('sheet', '').casefold().startswith(scroll.casefold()+'_')
                   and p.get('seam_scope') == scope]
        if len(matches) != 1:
            raise ValueError(f'{role} needs exactly one matching review for {scroll} '
                             f'(seam_scope={scope!r})')
        plan, plan_sha = matches[0]
        review = Path(plan['review_dir'])
        private = plan.get('private_engines') or {}
        executed = {}
        if 'layout' in stages:
            record = json.loads((Path(plan['assembly_run'])/'run_layer_assembly.json').read_bytes())
            executed['layout'] = assembly_digest(record)
            if 'layout' in private and private['layout']['engine_sha256'] != executed['layout']:
                raise ValueError('Conflicting assembly engine identities')
        if 'grow' in stages:
            if 'grow' in private:
                executed['grow'] = private['grow']['engine_sha256']
            else:
                growth = json.loads((review/'piece_grow.json').read_bytes())
                executed['grow'] = growth.get('engine_sha256')
        if not all(executed.values()) or not set(executed.values()).issubset(binaries):
            raise ValueError(f'{scroll} seam review does not establish that the candidate ran {stages}')
        receipt = plan.get('review_copy') or {}
        if receipt.get('receipt_sha256'):
            actual = hashlib.sha256((review/receipt['receipt']).read_bytes()).hexdigest()
            if actual != receipt['receipt_sha256']:
                raise ValueError('Review receipt changed since take-in')
        proof = run(catalog, review)
        failed = [case['name'] for case in proof['cases'] if case['failures']]
        if failed or not proof['passed']:
            raise ValueError(f'{scroll} seam replay failed on {failed}')
        results.append(dict(scroll=scroll, seam_scope=scope, plan_sha256=plan_sha, engines=executed,
                            cases_sha256=proof['cases_sha256'], layout=proof['layout'],
                            witnesses=sum(case['checked'] for case in proof['cases'])))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', type=Path)
    parser.add_argument('review', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--screen', action='store_true',
                        help='Diagnose an unconfirmed grid probe without qualifying a release')
    args = parser.parse_args()
    result = run(args.cases, args.review, screen=args.screen)
    if args.out:
        args.out.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    for case in result['cases']:
        print(f"{case['name']}  {case['checked']-len(case['failures'])}/{case['checked']}  {case['expect']}")
    if args.screen:
        print('Screen only.', result['missing_sides'], 'missing cube pairs,', result['opposed'], 'opposed contacts')
        return 0
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
