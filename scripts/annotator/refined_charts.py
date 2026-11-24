"""Exactly refined assembly charts (engine lqa10, src/assemble/asm_refine.c): reading them back to their source faces.

Since lqa10 (2026-11-16; the user: "the original geometry doesn't have enough DOF for SLIM to be happy", "Do exact for
now") the layer assembly may refine a lone chart's faces 1 -> 4 at their edge midpoints, 1-3 times, so SLIM can flatten it
inside the audit's band.  The surface does not move: every new vertex is an edge midpoint.  In the assembly export and the
proposal those added vertices have NO source vertex: the stage6_repaired_source_vertex.i32 label (and a chart's vid) is -1
there, and only there.  A tool that maps exported vertices to the original cube meshes must treat -1 as "no source vertex"
-- never index with it (numpy would silently take the last element).

This module recovers a refined chart's own source faces exactly as the audit does (AsmRefine_verify): the leading vertices
with a source id are the chart's own, in order; every later vertex has none; the faces come 4^level per source face
(children of (a,b,c): (a,ab,ca), (ab,b,bc), (ca,bc,c), (ab,bc,ca), level by level), so source face j's corners are vertex 0
of refined face j*p, vertex 1 of face j*p+(p-1)/3 and vertex 2 of face j*p+2(p-1)/3 (p = 4^level); and regenerating the
refinement from those faces must reproduce the faces and the positions bit for bit (each midpoint coordinate is
float32((float64(a) + float64(b)) * .5), new vertices in face order, edges ab, bc, ca).

`python refined_charts.py --selftest` runs the unit test (it writes no files)."""
import sys

import numpy as np

MAX_LEVELS = 3   # ASM_REFINE_MAX_LEVELS


def refine(xyz, faces, levels):
    """The engine's refinement (asm_refine.c), for the check: xyz float32 (n,3), faces (m,3) -> refined xyz, faces"""
    xyz = np.asarray(xyz, np.float32)
    faces = np.asarray(faces, np.int64)
    for _ in range(levels):
        mids, new, out = {}, [], np.empty((4*len(faces), 3), np.int64)
        nv = len(xyz)
        for j, (a, b, c) in enumerate(faces.tolist()):
            m = []
            for u, v in ((a, b), (b, c), (c, a)):
                key = (u, v) if u < v else (v, u)
                if key not in mids:
                    mids[key] = nv+len(new)
                    new.append(((xyz[u].astype(np.float64)+xyz[v].astype(np.float64))*.5).astype(np.float32))
                m.append(mids[key])
            ab, bc, ca = m
            out[4*j:4*j+4] = ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))
        if new:
            xyz = np.concatenate([xyz, np.array(new, np.float32).reshape(-1, 3)])
        faces = out
    return xyz, faces


def source_chart(xyz, faces, vid):
    """One chart's local arrays (xyz float32 (n,3); faces (m,3) chart-local; vid (n,) source ids, -1 = none) ->
    (level, nv0, source faces (m0,3) chart-local).  level 0: every vertex has a source id, the faces are the source
    faces.  ValueError: vertices without a source id, but no exact refinement of 1..MAX_LEVELS levels reproduces the
    chart -- never guess."""
    vid = np.asarray(vid)
    faces = np.asarray(faces, np.int64)
    if len(vid) and np.all(vid >= 0):
        return 0, len(vid), faces
    derived = np.flatnonzero(vid < 0)
    nv0 = int(derived[0]) if len(derived) else len(vid)
    if nv0 < 3 or np.any(vid[nv0:] >= 0):
        raise ValueError('vertices without a source id are not the trailing ones: not an exact refinement')
    xyz = np.asarray(xyz, np.float32)
    for level in range(1, MAX_LEVELS+1):
        p = 4**level
        off = (p-1)//3
        if len(faces) % p:
            continue
        j = np.arange(len(faces)//p)*p
        f0 = np.stack([faces[j, 0], faces[j+off, 1], faces[j+2*off, 2]], axis=1)
        if not len(f0) or f0.min() < 0 or f0.max() >= nv0:
            continue
        gx, gf = refine(xyz[:nv0], f0, level)
        if len(gx) == len(xyz) and np.array_equal(gf, faces) and np.array_equal(gx.view(np.uint32), xyz.view(np.uint32)):
            return level, nv0, f0
    raise ValueError('vertices without a source id, but no exact refinement of the source faces reproduces the chart')


def export_refined_charts(face_ids, faces, xyz, vid, chart):
    """Refined charts in an assembly export (memmaps of stage6_repaired.vmesh's faces and xyz, and its
    stage6_repaired_source_vertex / _chart labels).  face_ids: global face ids with a corner without a source id (every
    face of a refined chart has one).  Each refined chart's faces and vertices are one contiguous run in the export; this
    reads the whole run (so the faces passed may be any subset of it).  Yields dicts: chart, level, first_vertex,
    first_face, faces (its face count), source_faces (global vertex ids, (m0,3)), and children(j) -> the global face ids
    refining source face j."""
    face_ids = np.unique(np.asarray(face_ids, np.int64))
    if not len(face_ids):
        return
    owner = np.asarray(chart[np.asarray(faces[face_ids, 0], np.int64)])
    nf = len(faces)
    for c in np.unique(owner):
        some = face_ids[owner == c]
        lo, hi = int(some.min()), int(some.max())+1   # widen to the chart's whole contiguous face run
        while lo > 0 and int(chart[int(faces[lo-1, 0])]) == c:
            lo -= 1
        while hi < nf and int(chart[int(faces[hi, 0])]) == c:
            hi += 1
        f = np.asarray(faces[lo:hi], np.int64)
        v0, v1 = int(f.min()), int(f.max())+1
        if not np.all(np.asarray(chart[v0:v1]) == c):
            raise ValueError(f'chart {int(c)}: its vertices are not one contiguous run in the export')
        level, nv0, f0 = source_chart(np.asarray(xyz[v0:v1]), f-v0, np.asarray(vid[v0:v1]))
        p = 4**level

        def children(j, lo=lo, p=p):
            return np.arange(lo+j*p, lo+(j+1)*p)
        yield dict(chart=int(c), level=level, first_vertex=v0, first_face=lo, faces=hi-lo, source_faces=f0+v0,
                   children=children)


def _selftest():
    fails = 0
    sq = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], np.float32)
    sqf = np.array([[0, 1, 2], [1, 3, 2]])
    rx, rf = refine(sq, sqf, 1)
    fails += not (len(rx) == 9 and len(rf) == 8)
    fan = np.array([[.1, .2, .3], [1.37, .11, .29], [.53, 1.21, .47], [-.71, .93, .61], [-.89, -.37, .13], [.41, -1.13, .77]],
                   np.float32)
    fanf = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5], [0, 5, 1]])
    for level in (1, 2, 3):
        x, f = refine(fan, fanf, level)
        vid = np.r_[np.arange(10, 16), -np.ones(len(x)-6, np.int64)]
        got = source_chart(x, f, vid)
        fails += not (got[0] == level and got[1] == 6 and np.array_equal(got[2], fanf))
    fails += source_chart(fan, fanf, np.arange(6))[0] != 0
    x, f = refine(fan, fanf, 2)
    vid = np.r_[np.arange(6), -np.ones(len(x)-6, np.int64)]
    for tamper in ('moved', 'rewired', 'source id late'):
        tx, tf, tv = x.copy(), f.copy(), vid.copy()
        if tamper == 'moved':
            tx[-1, 0] += 1e-3
        elif tamper == 'rewired':
            tf[7, [1, 2]] = tf[7, [2, 1]]
        else:
            tv[-1] = 9
        try:
            source_chart(tx, tf, tv)
            fails += 1
        except ValueError:
            pass
    # an export of two charts: chart 4 plain, chart 7 refined twice; the refined faces passed are a subset of its run
    gx = np.concatenate([fan, x]).astype(np.float32)
    gf = np.concatenate([fanf, f+len(fan)])
    gvid = np.concatenate([np.arange(6), np.arange(6), -np.ones(len(x)-6, np.int64)])
    gchart = np.concatenate([np.full(len(fan), 4), np.full(len(x), 7)])
    rows = list(export_refined_charts(np.array([len(fanf)+3, len(fanf)+40]), gf, gx, gvid, gchart))
    fails += not (len(rows) == 1 and rows[0]['chart'] == 7 and rows[0]['level'] == 2 and rows[0]['faces'] == len(f) and
                  np.array_equal(rows[0]['source_faces'], fanf+len(fan)) and
                  np.array_equal(rows[0]['children'](1), np.arange(len(fanf)+16, len(fanf)+32)))
    print('refined_charts selftest:', 'ok' if not fails else f'{fails} FAILURE(S)')
    return fails


if __name__ == '__main__':
    if sys.argv[1:] == ['--selftest']:
        sys.exit(1 if _selftest() else 0)
    print(__doc__)
