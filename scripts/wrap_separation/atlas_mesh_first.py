"""F0-first, placed-hybrid-supported Atlas additions followed by one final fit.

Each tile must provide the measured and prior meshes in world ZYX, with enough
context to cover every candidate plus the clearance margin. A caller can load
from the placed layout directly via run_tiles or pass prepared NPZ tiles.
The original layout is fixed. The result is a review supplement with an
explicit owner and inferred-face channel, never an automatic weld or import.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np

from atlas_late_fit import FixedLayout, combine, compact, disjoint, fit_last, proposals, write_mesh
from atlas_mesh_sequence import Mesh


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_tile(path):
    """Read one prepared input. Empty prior layers need explicit empty arrays."""
    with np.load(path, allow_pickle=False) as arrays:
        def layer(label):
            xyz = arrays[label+'_xyz']
            owner = arrays[label+'_region'] if label != 'f0' else np.zeros(len(xyz), 'i4')
            return Mesh(xyz, arrays[label+'_faces'], owner)

        layout = FixedLayout(layer('f0'), layer('measured'), [layer('fill'), layer('grow')],
                             arrays['ct'], arrays['cuts'], arrays['origin'], profile_ct=arrays.get('profile_ct'))
        evidence = {k: arrays[k] for k in ('old', 'new', 'source', 'flags')}
    return layout, evidence


def _fingerprint(layout, evidence):
    h = hashlib.sha256()
    def add(a):
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(np.ascontiguousarray(a).view('u1'))
    for barrier in [layout.primary, layout.measured, *layout.prior]:
        for a in (barrier.mesh.xyz, barrier.mesh.faces, barrier.mesh.owner):
            add(a)
    for a in (layout.ct, layout.cuts, layout.origin, *(evidence[k] for k in ('old', 'new', 'source', 'flags'))):
        add(a)
    return h.hexdigest()


def run_tiles(tiles, load, engine, directory, threads=2, *, phases=1, propose=proposals):
    """Load fixed meshes first. Fit only after every tile has been screened."""
    dest = Path(directory)
    dest.mkdir(exist_ok=False, parents=True)
    tiles = list(tiles)
    if not tiles:
        raise ValueError("at least one tile is required")
    version = digest(engine)
    records, patches, samples, sources = [], {}, {}, {}
    seen = set()
    for idx, tile in enumerate(tiles, 1):
        layout, evidence = load(tile)
        layout.reserve(evidence)
        origin = tuple(map(int, layout.origin))
        if len(origin) != 3 or origin in seen or not np.array_equal(layout.origin, origin):
            raise ValueError("invalid or repeated tile origin")
        seen.add(origin)
        sources[idx] = dict(origin=origin, digest=_fingerprint(layout, evidence))
        for key, plan, reason in propose(layout, evidence, 100000*idx, phases=phases):
            if key >= 100000*(idx+1):
                raise ValueError("too many patches in one tile")
            row = dict(patch=key, tile=idx, decision=reason)
            records.append(row)
            if plan is None:
                continue
            test = layout.screen(plan)
            row.update(decision=test.reason, region=plan.region, span=plan.span, edges=plan.edge_count,
                       continuation=plan.kind, phase=plan.phase, trace=plan.trace)
            if test.reason == 'ok':
                patches[key] = plan
                samples[key] = test.samples
        del layout, evidence

    selected = disjoint(patches.values(), samples)
    lookup = {row['patch']: row for row in records}
    for key in patches:
        lookup[key]['decision'] = 'competing_patch'
    if selected:
        for plan in selected:
            path = dest/f'controls_{plan.patch}.npz'
            np.savez(path, terminal=plan.anchor, starts=plan.starts, source_face=plan.source_face, weights=plan.barycentric,
                     observed=plan.observed, region=plan.region, xyz=plan.mesh.xyz, uv=plan.mesh.uv, faces=plan.mesh.faces)
            lookup[plan.patch].update(controls=digest(path))
        fitted = fit_last(engine, dest/'joint', selected, threads)
        if digest(engine) != version:
            raise ValueError("the fitting engine changed during the run")

    post, survivors, parts = {}, [], {}
    for idx, tile in enumerate(tiles, 1):
        local = [p for p in selected if lookup[p.patch]['tile'] == idx]
        if not local:
            continue
        layout, evidence = load(tile)
        layout.reserve(evidence)
        if _fingerprint(layout, evidence) != sources[idx]['digest']:
            raise ValueError("the layout or evidence changed after screening")
        for plan in local:
            key = plan.patch
            measured = layout.measured.mesh
            corners = measured.xyz[measured.faces[plan.source_face]]
            anchor = np.einsum('ij,ijk->ik', plan.barycentric, corners).astype('f4')
            if not np.array_equal(anchor, plan.mesh.xyz[plan.anchor]):
                raise ValueError("unverified anchor coordinates")
            mesh, ref = fitted[key]
            screen = layout.screen(plan, mesh, ref)
            lookup[key]['decision'] = 'post_'+screen.reason
            if screen.reason == 'ok':
                parts[key] = compact(plan, mesh, ref, screen.keep)
                post[key] = screen.samples
                survivors.append(plan)
                lookup[key]['decision'] = 'post_competing_patch'
        del layout, evidence

    order = {p.patch: i for i, p in enumerate(selected)}
    final = sorted(disjoint(survivors, post), key=lambda p: (lookup[p.patch]['tile'], order[p.patch]))
    receipt = dict(stage='review_only', engine=version, sources=sources, patches=records, phases=phases,
                   selected=[p.patch for p in selected], emitted=[p.patch for p in final])
    if final:
        out = dest/'supplement'
        out.mkdir()
        mesh = combine([parts[p.patch][0] for p in final])
        inferred = np.concatenate([parts[p.patch][1] for p in final])
        write_mesh(out/'extra.vmesh', mesh)
        mesh.owner.astype('<i4').tofile(out/'extra_material_identity.i32')
        np.array([lookup[int(k)]['region'] for k in mesh.owner], '<i4').tofile(out/'extra_region.i32')
        inferred.astype('u1').tofile(out/'extra_inferred_face.u8')
        np.concatenate([parts[p.patch][2] for p in final]).astype('<i4').tofile(out/'extra_observation.i32')
        for plan in final:
            lookup[plan.patch]['decision'] = 'review'
        receipt.update(faces=len(mesh.faces), inferred=int(inferred.sum()),
                       hashes={p.name: digest(p) for p in out.iterdir()})
    receipt['decisions'] = dict(Counter(row['decision'] for row in records))
    tmp = dest/'receipt.partial'
    tmp.write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    tmp.replace(dest/'receipt.json')
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--phases', type=int, choices=(1, 4), default=1)
    parser.add_argument('tiles', type=Path, nargs='+')
    args = parser.parse_args()
    result = run_tiles(args.tiles, load_tile, args.engine, args.out, args.threads, phases=args.phases)
    print(result['decisions'])
