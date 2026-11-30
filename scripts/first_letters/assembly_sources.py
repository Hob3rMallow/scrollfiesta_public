"""Frozen original pieces and physical carry checks for reviewed assembly imports.

Pieces can come from different strip lines. Their complete source rectangles,
not the placement rectangle on the destination line, are the removal obligations.
This module only reads metadata and samples existing native geometry.
"""
from copy import deepcopy
import hashlib
from pathlib import Path
import struct

import numpy as np
from scipy.spatial import cKDTree


def restored_original(cu, sheet, patch, fragment, originals, pieces):
    """An exact depth-only restoration is still the same original geometry.

    Use its current served samples as the carry obligation, and retire that
    restoration only when the complete original is selected. Geometric edits
    require a separate preservation proof and remain refused here.
    """
    selected = set(map(int, patch.get('drop_pieces', [])))
    if len(selected) != 1 or not selected <= set(pieces):
        raise ValueError('Assembly replacement touches previously edited pieces')
    cid = patch['id']; piece = next(iter(selected))
    request = cu.H.read(cu.cdir(cid)/'request.json')
    state = cu.state(cid)
    if (request.get('operation') != 'depth-restore' or request.get('sheet') != sheet
            or state.get('state') != 'accepted' or state.get('patch') != patch):
        raise ValueError('Assembly replacement touches previously edited pieces')
    from depth_restoration import qualify
    proof = qualify(cid)
    if not proof.get('exact_world_grid') or not proof.get('all_supported_cells_clean'):
        raise ValueError('Depth restoration lacks exact source geometry')
    original = [f for f in originals if f.get('piece') == piece]
    if (len(original) != 1 or fragment.get('closeup') != cid or
            fragment['crop'] != original[0]['crop'] or fragment['page'] != original[0]['page'] or
            fragment['source'] != patch['source'] or patch.get('rot180') or patch.get('flip') or patch.get('layers_reversed')):
        raise ValueError('Restored original no longer has its complete original placement')
    path = cu.OUT/cid/'restoration_verification.json'
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream,'sha256').hexdigest()
    obligation=dict(deepcopy(fragment),piece=piece)
    # crop_to_sheet deliberately skips general close-ups. This is a certified
    # original-source obligation pointing at the restoration's current columns;
    # keep its actual close-up identity separately for retirement and validation.
    obligation.pop('closeup')
    return dict(fragment=obligation,
                restored_closeup=cid,restoration_verification_sha256=digest,
                native_fragment=deepcopy(fragment))


def capture(cu, reg, pieces):
    pieces = sorted(set(map(int, pieces)))
    if not pieces:
        raise ValueError('An assembly replacement must name its original pieces')
    cfg, W = cu.A.config(), cu.ws()
    se = next((s for s in cfg.get('sheets', []) if s['sheet'] == reg['sheet']), None)
    if se is None:
        raise ValueError('Assembly source sheet is no longer active')
    edited = {int(p) for patch in se.get('patches', []) for p in patch.get('drop_pieces', [])}
    patches = {p['id']:p for p in se.get('patches', []) if p.get('id')}
    cs = cu.A.sheet_cfg(cfg, se)
    ledger = cu.A.sheet_input(cfg, se, 'strip_ledger')
    sources = []
    for row in cu.H.read(W / 'workspace.json')['regions']:
        if row.get('sheet') != reg['sheet'] or row.get('preview') or row.get('pipeline_preview'):
            continue
        current = cu.H.read(W / row['dir'] / 'region.json')
        selected = [f for f in current.get('fragments', []) if
                    (not f.get('closeup') and f.get('piece') in pieces) or
                    (f.get('closeup') in patches and
                     set(patches[f['closeup']].get('drop_pieces', [])).intersection(pieces))]
        if not selected:
            continue
        originals = cu.A.line_fragments(ledger, current['page_box'], current['line'])
        for fragment in selected:
            if fragment.get('closeup'):
                restored = restored_original(cu,reg['sheet'],patches[fragment['closeup']],fragment,originals,pieces)
                sources.append(dict(line=row['name'],page_box=current['page_box'],
                                    line_index=current['line'],box=current['box'],**restored))
                continue
            # Exact ledger rectangles also reject partial, repacked or reoriented
            # remnants that merely retained the old numerical piece identifier.
            if fragment['piece'] in edited:
                raise ValueError('Assembly replacement touches previously edited pieces')
            if fragment not in originals:
                raise ValueError(f"{row['name']}: piece {fragment['piece']} is no longer an original fragment")
            sources.append(dict(line=row['name'], page_box=current['page_box'],
                                line_index=current['line'], box=current['box'],
                                fragment=deepcopy(fragment)))
    found = {int(s['fragment']['piece']) for s in sources}
    if edited.intersection(pieces) - {int(s['fragment']['piece']) for s in sources if s.get('restored_closeup')}:
        raise ValueError('Assembly replacement touches previously edited pieces')
    if found != set(pieces) or not any(s['line'] == reg['name'] for s in sources):
        raise ValueError('Every replacement piece must be live, including one on the destination line')
    return sources


def validate_current(cu, req):
    sources = req.get('assembly_replacement_sources')
    if sources is None:
        return
    current = capture(cu, req['source_region'], req['drop_pieces'])
    key = lambda s: (s['line'], s['fragment']['piece'], tuple(s['fragment']['crop']))
    if sorted(current, key=key) != sorted(sources, key=key):
        raise ValueError('An assembly source changed since the request; prepare a new replacement')


def mesh_coverage(cu, req, mesh):
    """Fail early on wrong source identity, before any import, rendering or preview.

    This conservative vertex-distance preflight is additional evidence only.
    Exact native source-face preservation and the final cell/normal carry check
    are still required. VESMESH1 stores Z,Y,X; served cells use X,Y,Z.
    """
    with Path(mesh).open('rb') as stream:
        header = struct.unpack('<8sIIIIQQQQQ', stream.read(64))
    magic, version, endian, flags, size, nv, nf, vo, uo, fo = header
    if (magic, version, endian, size) != (b'VESMESH1', 1, 0x01020304, 64) or not nv or not nf:
        raise ValueError('Invalid native assembly mesh header')
    xyz = np.memmap(mesh, mode='r', dtype='<f4', offset=vo, shape=(nv,3))
    try:
        tree = cKDTree(xyz[:,::-1])
    finally:
        xyz._mmap.close()
    sheet = cu.LP.Sheet(cu.ws(), req['sheet'])
    checks = []
    for source in req['assembly_replacement_sources']:
        fragment = source['fragment']; x0,y0,x1,y1 = fragment['crop']
        yy,xx = np.mgrid[y0+cu.SAMPLE_PX//2:y1:cu.SAMPLE_PX, x0+cu.SAMPLE_PX//2:x1:cu.SAMPLE_PX]
        u,v = cu.crop_to_sheet([fragment],xx.ravel(),yy.ravel())
        P,n = sheet.cells(v,sheet.node_col(u))
        good = (u>=0)&np.isfinite(P).all(1)&np.isfinite(n).all(1)
        distances,_ = tree.query(P[good])
        share = float(np.mean(distances<=cu.MATCH_VOX)) if len(distances) else 0
        checks.append(dict(line=source['line'],piece=fragment['piece'],samples=len(distances),
            within_vox=cu.MATCH_VOX,share=share,passed=share>=cu.CARRY_MIN,
            distance_pcts=np.percentile(distances,[0,5,50,95,100]).tolist() if len(distances) else []))
    return dict(passed=bool(checks) and all(c['passed'] for c in checks),sources=checks,
                coordinate_order='mesh Z,Y,X converted to served X,Y,Z',
                scope='Early source-identity check; final exact provenance and physical cell/normal checks still required')


def measure(cu, req, X, ok, fit, support, rotated=False):
    """Measure every selected original fragment, including material on other lines."""
    sources = req.get('assembly_replacement_sources')
    if sources is None:
        return fit
    validate_current(cu, req)
    sheet = cu.LP.Sheet(cu.ws(), req['sheet'])
    labels, points, normals, source_x, source_y, source_lines = [], [], [], [], [], []
    for source in sources:
        f = source['fragment']
        x0, y0, x1, y1 = f['crop']
        yy, xx = np.mgrid[y0 + cu.SAMPLE_PX//2:y1:cu.SAMPLE_PX,
                          x0 + cu.SAMPLE_PX//2:x1:cu.SAMPLE_PX]
        u, v, pc = cu.crop_to_sheet([f], xx.ravel(), yy.ravel(), pieces=True)
        P, n = sheet.cells(v, sheet.node_col(u))
        good = (u >= 0) & np.isfinite(P).all(1) & np.isfinite(n).all(1)
        points.append(P[good]); normals.append(n[good]); labels.append(pc[good])
        source_x.append(xx.ravel()[good]);source_y.append(yy.ravel()[good])
        source_lines.extend([source['line']]*int(good.sum()))
    P, n, labels = np.concatenate(points), np.concatenate(normals), np.concatenate(labels)
    rr, cc, shift, sign = cu.physical_matches(cu.ws(), X, ok, P, n)
    # Independent old UV pieces can have opposite depth frames. Keep the
    # conservative same-direction gate unless exact native source preservation
    # and the full CT profiles prove the measured frame reversal.
    hit = (rr >= 0) & (sign * fit['side'] > 0)
    frame_audit=None
    if np.any((rr>=0)&~hit):
        from assembly_frames import reconcile
        certified,frame_audit=reconcile(cu,req,labels,np.concatenate(source_x),np.concatenate(source_y),
            np.asarray(source_lines),rr,cc,shift,sign,fit['side'],rotated)
        hit|=certified
    measured = cu.carried(labels, hit)
    for piece in req['drop_pieces']:
        measured.setdefault(str(piece), dict(samples=0, carried=0))
    result = dict(fit, pieces=dict(fit.get('pieces', {}), **measured), coverage='physical',
                  assembly_source_pieces=measured, assembly_source_samples=len(P),
                  assembly_source_matches=int(hit.sum()))
    if frame_audit is not None:result['assembly_frame_reconciliation']=frame_audit
    if support is not None:
        support.clear()
        support.extend(np.column_stack((labels[hit], cc[hit], rr[hit])).tolist())
    return result


def signal_audit(cu, cid, req, patch, X, ok):
    """Run the existing scale, depth, CT and carry audit over every full fragment."""
    reports = []
    for source in req['assembly_replacement_sources']:
        fragment = source['fragment']
        selected = dict(req, line=source['line'], rect=fragment['crop'], box=source['box'],
                        page_box=source['page_box'], line_index=source['line_index'],
                        drop_pieces=[fragment['piece']], source_region=dict(fragments=[fragment]))
        report = cu.signal_audit(cid, patch, X, ok, _source_request=selected)
        report['source_piece'] = fragment['piece']
        reports.append(report)
    result = dict(reports[0], line=req['line'], rect=req['rect'], assembly_sources=reports,
                  problems=[f"{r['line']} piece {r['source_piece']}: {p}"
                            for r in reports for p in r['problems']])
    pieces = {}
    for report in reports:
        for piece, measured in report['pieces'].items():
            total = pieces.setdefault(piece, dict(samples=0, matched=0))
            total['samples'] += measured['samples']
            total['matched'] += measured['samples'] * measured['carried']
    result['pieces'] = {p: dict(samples=v['samples'], carried=v['matched']/v['samples'] if v['samples'] else 0)
                        for p, v in pieces.items()}
    cu.write_json(cu.OUT / cid / 'signal_audit.json', result)
    return result
