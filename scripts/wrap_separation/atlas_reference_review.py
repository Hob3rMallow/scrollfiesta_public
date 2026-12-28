"""Review an immutable Atlas supplement against independent registered meshes.

The caller supplies a triangle-distance routine nearest(queries, meshes, r)
returning fields d (linear distance) and cos (signed normal dot product).
Queries are [Z,Y,X,nZ,nY,nX]. Review never changes the fit or adds geometry.
"""
import json
from pathlib import Path

import numpy as np

from atlas_augment import _connected, _direct
from atlas_late_fit import _read_mesh, lattice
from atlas_mesh_first import digest
from atlas_mesh_sequence import Mesh


def review_faces(receipt, reference, nearest, query, query_ids, winding, gaps, aligned):
    """Require a unique signed winding, local support and an observed gap hit."""
    receipt = Path(receipt)
    stamp = digest(receipt)
    rec = json.loads(receipt.read_bytes())
    if rec['stage'] != 'review_only':
        raise ValueError("expected frozen supplement for review")
    result = dict(receipt=stamp, approved={}, decisions={})
    if not rec['emitted']:
        return result
    folder = receipt.parent/'supplement'
    if any(digest(folder/k) != v for k, v in rec['hashes'].items()):
        raise ValueError("supplement changed")
    x, u, t = _read_mesh(folder/'extra.vmesh')
    ids = np.fromfile(folder/'extra_material_identity.i32', '<i4')
    observation = np.fromfile(folder/'extra_observation.i32', '<i4')
    inferred = np.fromfile(folder/'extra_inferred_face.u8', 'u1')
    mesh = Mesh(x, t, ids, u)
    pts, face = lattice(mesh)
    normals = np.cross(x[t[:, 1]]-x[t[:, 0]], x[t[:, 2]]-x[t[:, 0]])
    norm = np.linalg.norm(normals, axis=1)
    if not np.all(norm > 0) or query.shape != (len(query_ids), 6):
        raise ValueError("invalid surface or query")
    normals /= norm[:, None]
    owner = ids[t[face, 0]]
    rows = {entry['patch']: entry for entry in rec['patches']}
    controls = {}
    bank, keys = [], []
    for k in rec['emitted']:
        path = receipt.parent/f'controls_{k}.npz'
        if digest(path) != rows[k]['controls']:
            raise ValueError("control data changed")
        with np.load(path, allow_pickle=False) as c:
            controls[k] = dict(c)
            anchor = c['xyz'][c['terminal']]
            bank.append(anchor)
            keys.extend([k]*len(anchor))
    anchor = np.vstack(bank)
    sample = np.vstack((np.column_stack((pts, normals[face])), np.column_stack((anchor, anchor*0))))
    # Check the full component, including unpublished inference and the
    # measured controls, before trimming. Do not trim away evidence of a switch.
    near = {k: set() for k in rec['emitted']}
    match = np.zeros(len(pts), 'i1')
    seen = set()
    for label, xyz, faces in reference:
        if label in seen:
            raise ValueError("duplicate winding key")
        seen.add(label)
        if not len(faces):
            continue
        h = nearest(sample, [(xyz, None, faces, None)], 4.)
        for k in np.unique(np.r_[owner, keys][h['d'] <= 3.91]):
            near[k].add(label)
        dist, cosine = h['d'][:len(pts)], h['cos'][:len(pts)]
        strict = (dist <= 3.) & (abs(cosine) >= .8)
        match[strict] = np.sign(cosine[strict])
    failed = np.zeros(len(t), bool)
    failed[face[match == 0]] = True
    for k in rec['emitted']:
        sel = owner == k
        sign = match[sel]
        entry = result['decisions'][k] = dict(near=sorted(near[k]), samples=int(sel.sum()),
                                              agreement=int(np.count_nonzero(sign)))
        if len(near[k]) != 1:
            entry['decision'] = 'ambiguous' if near[k] else 'unconfirmed'
            continue
        if ((sign > 0).any() and (sign < 0).any()) or np.count_nonzero(sign) < .75*len(sign):
            entry['decision'] = 'inconsistent_surface'
            continue
        w = next(iter(near[k]))
        keep = np.flatnonzero((ids[t[:, 0]] == k) & ~failed & (inferred == 0))
        keep = keep[_direct(controls[k], observation[t[keep]])]
        keep = keep[_connected(t[keep])]
        if len(keep) < 8:
            entry['decision'] = 'insufficient_direct_faces'
            continue
        h = nearest(query, [(x, u, t[keep], ids)], 6.)
        hits = gaps & (h['d'] <= 3.) & (abs(h['cos']) >= .8)
        if (aligned & (h['d'] <= 6.)).any() or (hits & (winding != w)).any():
            entry['decision'] = 'conflicting_query'
            continue
        if not hits.any():
            entry['decision'] = 'no_gap_witness'
            continue
        entry['decision'] = 'supported'
        result['approved'][k] = dict(faces=keep.tolist(), winding=w, queries=query_ids[hits].tolist())
    if digest(receipt) != stamp:
        raise ValueError("fit receipt changed during review")
    return result
