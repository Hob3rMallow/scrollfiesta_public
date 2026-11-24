"""Carry certified native pack identities through publication without moving pixels."""
import csv
import hashlib
import json
import math
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def layout(plan, root):
    audit = read(root / plan['qualification']) if plan.get('qualification') else {}
    certified = audit.get('components')
    if certified is not None and (not isinstance(certified, list) or not certified):
        raise ValueError('Invalid native component audit')
    count = plan.get('component_count', len(certified) if certified else 1)
    if not isinstance(count, int) or count < 1:
        raise ValueError('Invalid assembly component count')
    if certified and len(certified) != count:
        raise ValueError('Assembly component count disagrees with native audit')
    if not plan.get('component_layout'):
        if count != 1:
            raise ValueError('A multi-component assembly requires its native component layout')
        return None
    pack = read(root / plan['component_layout'])
    if pack.get('schema') != 'native-disjoint-cover-pack-v1' or len(pack.get('pieces', [])) != count:
        raise ValueError('Assembly component layout disagrees with manifest')
    if certified:
        for piece, proof in zip(pack['pieces'], certified):
            if any(piece.get(key) != proof.get(key) for key in ('root', 'vertices', 'faces', 'bbox')):
                raise ValueError('Assembly component layout disagrees with native audit')
    seen = set()
    offsets = [0, 0, 0]
    for p in pack['pieces']:
        if p['root'] in seen:
            raise ValueError('Duplicate assembly component identity')
        seen.add(p['root'])
        for k, (off, size) in enumerate(zip(('vertex_offset', 'face_offset', 'chart_offset'),
                                           ('vertices', 'faces', 'charts'))):
            if p[off] != offsets[k] or p[size] <= 0:
                raise ValueError('Incomplete assembly component ownership')
            offsets[k] += p[size]
        b = p['bbox']
        if len(b) != 4 or not all(math.isfinite(v) for v in b) or b[0] >= b[2] or b[1] >= b[3]:
            raise ValueError('Invalid assembly component bounds')
    return pack


def require_single_component(plan, root):
    """A close-up replacement is one surface, not a collection of retained scraps.

    The native cover packer is useful for inspecting rejected/partial repairs,
    but preserving all faces in that pack does not certify a successful join.
    Read the audited layout rather than trusting a manifest's claimed count.
    """
    pack = layout(plan, root)
    count = len(pack['pieces']) if pack is not None else 1
    if count != 1:
        raise ValueError(f'Close-up assembly is fragmented: {count} output components; '
                         'one connected, larger component is required. Retain the original '
                         'surface and rerun the join without splitting it into remnants.')
    audit = read(root / plan['qualification']) if plan.get('qualification') else {}
    if 'continuity_components' not in audit:
        raise ValueError('Close-up assembly requires a native continuity audit')
    if audit['continuity_components'] != 1:
        raise ValueError('Close-up assembly has disconnected source geometry inside its packed component')
    seed = plan.get('seed')
    if not seed:
        raise ValueError('Close-up assembly requires its original seed charts and measured area')
    before, after = seed.get('area', 0), audit.get('represented_area', 0)
    if not all(isinstance(a, (int, float)) and math.isfinite(a) and a > 0 for a in (before, after)):
        raise ValueError('Close-up growth requires measured source and output areas')
    if after <= before + 1e-12 * max(1, before):
        raise ValueError('Close-up must be larger than its intact source component')
    charts = set(seed.get('charts', []))
    with (root / plan['chart_map']).open(newline='') as stream:
        output = [int(row['source']) for row in csv.DictReader(stream)]
    if not charts or len(output) != len(set(output)) or not charts <= set(output):
        raise ValueError('Close-up does not retain every source chart exactly once')
    return pack


def verify_mesh(pack, uv, faces):
    """Check that native ownership and bounds describe the imported, unchanged mesh."""
    import numpy as np
    nv = nf = 0
    for p in pack['pieces']:
        a, b = p['vertex_offset'], p['vertex_offset'] + p['vertices']
        c, d = p['face_offset'], p['face_offset'] + p['faces']
        if b > len(uv) or d > len(faces):
            raise ValueError('Assembly component exceeds its mesh')
        got = [*np.min(uv[a:b], axis=0), *np.max(uv[a:b], axis=0)]
        if not np.allclose(got, p['bbox'], rtol=0, atol=1e-8):
            raise ValueError('Assembly component bounds do not match its mesh')
        if np.min(faces[c:d]) < a or np.max(faces[c:d]) >= b:
            raise ValueError('A face crosses native component ownership')
        nv += p['vertices']; nf += p['faces']
    if nv != len(uv) or nf != len(faces):
        raise ValueError('Assembly component layout omits geometry')


def window_components(pack, translation, meta, patch, valid):
    """Exact raster-frame rectangles, clipped to the existing publication window.

    The two-pixel edge margin includes raster boundary slivers. A coverage check
    rejects unexpected pixels outside these disjoint rectangles, including tiny
    components; no component is discarded on an area threshold.
    """
    import numpy as np
    h, w = valid.shape
    origin = meta['uv_origin']; scale = meta['scale']
    if not all(math.isfinite(v) for v in [*origin, *translation, *scale]) or min(scale) <= 0:
        raise ValueError('Invalid component raster frame')
    win = patch['window_canvas']; result = []; covered = 0
    for p in pack['pieces']:
        b = p['bbox']
        xy = [(b[i] + translation[i % 2] - origin[i % 2]) / scale[i % 2] for i in range(4)]
        a, c = max(0, math.floor(xy[0])-2), min(w, math.ceil(xy[2])+2)
        b0, d = max(0, math.floor(xy[1])-2), min(h, math.ceil(xy[3])+2)
        turn = patch.get('flip') or ('rot180' if patch.get('rot180') else None)   # closeup_splice.patch_turn
        if turn in ('rot180', 'flip_lr'):
            a, c = w-c, w-a
        if turn in ('rot180', 'flip_ud'):
            b0, d = h-d, h-b0
        a, b0, c, d = max(a,win[0]), max(b0,win[1]), min(c,win[2]), min(d,win[3])
        if a >= c or b0 >= d:
            continue
        rect = [a-win[0], b0-win[1], c-win[0], d-win[1]]
        for previous in result:
            q = previous['rect']
            if max(rect[0],q[0]) < min(rect[2],q[2]) and max(rect[1],q[1]) < min(rect[3],q[3]):
                raise ValueError('Assembly display components overlap')
        pixels = int(np.count_nonzero(valid[b0:d,a:c]))
        covered += pixels
        result.append(dict(id='root:'+str(p['root']), rect=rect, valid_pixels=pixels))
    expected = int(np.count_nonzero(valid[max(0,win[1]):min(h,win[3]),max(0,win[0]):min(w,win[2])]))
    if not result or covered != expected:
        raise ValueError(f'Assembly display components omit material: {covered} of {expected} pixels')
    return result


def for_patch(CU, req, cid, patch, valid):
    source = req.get('assembly_import')
    if not source:
        return None
    plan = source['sources']; pack = layout(plan, CU.ROOT)
    if pack is None:
        return None
    path = CU.ROOT / plan['component_layout']
    with path.open('rb') as f:
        sha = hashlib.file_digest(f, 'sha256').hexdigest()
    if source['sha256'].get('component_layout') != sha:
        raise ValueError('Native assembly component layout is not pinned to this import')
    _, sub, _, _ = CU.closeup_outputs(cid)
    index = read(sub / 'mesh/tifxyz_index.json')
    if not index.get('combined_canvas') or len(index['pieces']) != 1:
        raise ValueError('Assembly components require one unchanged raster canvas')
    meta = read(sub / 'mesh' / index['pieces'][0]['dir'] / 'meta.json')
    native = read(CU.OUT / cid / 'grow0' / (cid+'_grow0_surface_report.json'))
    return window_components(pack, native['uv_translation'], meta, patch, valid)
