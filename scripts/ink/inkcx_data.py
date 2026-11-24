"""inkcx (2026-10-07): the public matched pairs (surface volumes + ink annotations) as ONE training corpus.

User 2026-10-07: "make sure your plan incorporates whatever publically available data from scrollprize.org we have
in terms of matched pairs and annotations. we don't really want to distil an existing model. we want to retrain
based on the good annotations".

Sources (config 'data'; every segment becomes the same in-RAM object, native pitch, no resampling):
  ink9um    scrollprize `hf://buckets/scrollprize/datasets/ink_9um/labels/aligned-scrollprizeorg-21slices`: human
            annotations transferred onto the public 2.399 um surface volumes and pooled 4x to ~9.6 um; the README's
            table names the source volume of each label set. We rebuild the team's 21-slice stack: level-2 chunks of
            the 2.399 um zarr (XY /4; only the chunks under the supervision bbox + margin are fetched), z mean-pooled
            4x (27 pooled slices from the first 108), the central 21 kept (plane 10 = the annotated plane = source
            slices 52-55 = the render's centre). Labels: inklabels > 0 on plane 10, supervised = supervision mask
            (validation masks stay out of supervision). kind 'human'.
  human0139 the 5 native 9.362 um PHerc0139 wraps (w035 w039 w040 w041 w044) already on disk as the challenger's
            kind 'human' items (data/0139h). kind 'human'.
  v8pack    Youssef Nader's `YoussefMoNader/ink-8um-v8-patchpack` (CC BY-NC like all scan data): 508,006 windows of
            64x64x24 uint8 on a 32-px grid from 256-px super-tiles with ink, 16 segments (Scroll 1 x2, Scroll 5 =
            PHerc0172 x6, PHerc1667, PHerc0139 w033/w035/w041/w044, PHerc0814 46527, PHerc0500P2 front, Frag1 with
            infrared labels). Windows are painted into 128-px TILES (identical where they overlap), the 21 central
            layers kept (pack_layers), labels: ink = label >= 128, supervised = painted & papyrus & (label >= 128 or
            <= 64) (the anti-aliased edge band is ignored). kind 'human' ('ir' for Frag1). Layer order = outermost
            first = our inward order (measured 2026-09-29), never reversed.
  teacher   the reader-v2-labels corpus (output/ink_challenger_20261002/data: 70 train + 15 extra segments; team
            canon-model maps of the 2.4 um scans resampled onto the native renders, ink >= 128, supervised >= 128 or
            <= 64). Pseudo-labels, capped by the trainer's mix. kind 'teacher'.
  pherc1447 Youssef's `ink-8um-pherc1447-surfaces` (w058 / w060 labelled, 24 layers at 8.64 um): PHerc1447 is a
            prize scroll -> HELD OUT, recorded as the suite test '1447h', never trained on.

Gate (gate.json, every candidate): (1) held out = any segment of the challenger suite / blind checks / sf21 windows,
PHerc1447 w058-w062, and every annotator claim scroll (PHerc0211 / 0343 / 1203 have no public pairs here; the
rule is recorded); the same WRAP in another source is held out too (ink_9um pherc0814-46527 and the pack's
0814_46527n9 are the blind 0814h test); (2) twin = a teacher segment whose wrap has annotations is dropped (the
annotations win; the pixels would otherwise be drawn twice with conflicting labels); (3) 3-D overlap = Scroll 5
pack segments against the PHerc0172 tests through inkch_overlap (tifxyz on the native volume), dropped when more
than overlap_drop_within10 of a test's surface lies within 10 vox. Aligned PHerc0139 segments live in the 2.4 um
frame (no cheap 3-D test); they are the wraps reader-v2 itself trained on while being judged on w047/w053, so the
suite's premise is unchanged -- recorded in NOTES.md.

Cache (<exp>/seg_cache, one sequential read per segment at training time; the D: RAID starves random reads):
dense = <key>.vol.npy (21, H, W) + <key>.lab.npz; tiled = <key>.tiles.npy (T, 21, 128, 128) + <key>.tidx.npy +
<key>.cov.npy + <key>.lab.npz. `Seg.window(z0, nz, y0, x0, S)` cuts a (nz, S, S) uint8 window and its (S, S) int8
labels (1 ink / 0 not / -1 ignore, -1 outside the segment) from either layout.

    python/.venv/Scripts/python.exe scripts/ink/inkcx_data.py plan | fetch | labels [name...] | gate | status | all
    python/.venv/Scripts/python.exe scripts/ink/inkcx_data.py selftest
    (INKCX_CONFIG=<config> overrides configs/ink/inkcx.json)

Analysis / ML side (user 2026-09-29): Python; nothing here is a deliverable.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'first_letters'))
import inkdn_common as C  # noqa: E402

ROOT = C.ROOT
CONFIG = ROOT / os.environ.get('INKCX_CONFIG', 'configs/ink/inkcx.json')
TS = 128                                  # tile size of the tiled (patch pack) segments
KEEP = 21                                 # layers kept per segment: the 17-window +- 2 of z jitter
POOL_Z = 4                                # ink_9um aligned stacks: 4x z mean-pooling of the level-2 2.399 um volume
POOL_KEEP = (3, 24)                       # ... the central 21 of the 27 pooled slices (plane 10 = source 52-55)
ALIGNED_UM = 2.399 * 4
UM = {'Scroll1': 7.91, 'Scroll5': 7.91, 'PHerc1667': 7.91, 'PHerc0139': 9.362, 'PHerc0814': 9.362,
      'PHerc0500P2': 9.362, 'Frags': 8.0, 'PHercParis4': 7.91, 'PHerc0172': 7.91, 'PHerc0009B': 8.64,
      'PHerc0343P': 8.64}
SCROLL_OF_GROUP = {'Scroll1': 'PHercParis4', 'Scroll5': 'PHerc0172', 'PHerc1667': 'PHerc1667',
                   'PHerc0139': 'PHerc0139', 'PHerc0814': 'PHerc0814', 'PHerc0500P2': 'PHerc0500P2',
                   'Frags': 'Fragments'}
SCROLL_OF_OBJ = {'0139': 'PHerc0139', '0139h': 'PHerc0139', '0814': 'PHerc0814', '0500P2': 'PHerc0500P2',
                 '0009B': 'PHerc0009B', '0343P': 'PHerc0343P', '0172': 'PHerc0172'}
CLAIM_SCROLLS = ('PHerc0211', 'PHerc0343', 'PHerc1203', 'PHerc1447')     # annotator / prize scrolls: never train


def cfg():
    return C.read_json(CONFIG)


def exp_dir(c=None):
    return C.rel((c or cfg())['experiment'])


def data_dir(c=None):
    return exp_dir(c) / 'data'


def cache_dir(c=None):
    return exp_dir(c) / 'seg_cache'


def rel_str(p):
    """A path for the plan: repo-relative when it lies in the repo, else absolute (2026-10-12: the revived corpus
    lives on C:/vesuvius_data); C.rel reads both."""
    p = Path(p)
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


# ------------------------------------------------------------------------------------------------- the plan
def wrap_key(scroll, name):
    """The papyrus a segment name refers to, for twin / held-out matching across sources: PHerc0139 wraps by their
    w-number ('20260112000000-w043_2026011217', '0139_w033v5', 'pherc0139-w016' -> 'w043' / 'w033' / public id);
    PHerc0814 by its 5-digit segment id in the '-46527_' / '_46527n' / '-46527' shapes (never a timestamp tail);
    PHerc0500P2 'front'; otherwise the 14-digit segment id wherever it sits ('1667_20240304144031' and
    '20240304144031-w018_...' share a key)."""
    s = str(name)
    if scroll == 'PHerc0139':
        m = re.search(r'-?(w\d{3})(?:[_v]|$)', s)
        if m:
            return f'{scroll}:{m.group(1)}'
    if scroll == 'PHerc0814':
        m = re.search(r'(?:^|[-_])(\d{5})(?=[_n]|$)', s)
        if m:
            return f'{scroll}:{m.group(1)}'
    if scroll == 'PHerc0500P2' and 'front' in s:
        return f'{scroll}:front'
    m = re.search(r'(?<!\d)(\d{14})(?!\d)', s)
    return f'{scroll}:{m.group(1) if m else s}'


def held_out_keys(c):
    """Every papyrus that must never train: the challenger suite + blind checks (inkch_fetch.EVAL / BLIND), the
    sf21 windows, PHerc1447 w058-w062. Returned as wrap keys plus a note per key."""
    import inkch_fetch as IF
    keys = {}
    for test, (scroll, _, _, prefixes, _) in list(IF.EVAL.items()) + list(IF.BLIND.items()):
        for p in prefixes:
            keys[wrap_key(scroll, p)] = f'suite test {test}'
    try:
        for seg in C.sheet_spec('sf21C', C.cfg())['segments']:
            keys[wrap_key('PHerc0139', seg)] = 'sf21C calibration window'
    except Exception as e:                                    # the sf21 config is read only; never a silent skip
        raise RuntimeError(f'sf21C segments unavailable: {e}')
    for w in ('w058', 'w060', 'w062'):
        keys[f'PHerc1447:{w}'] = 'PHerc1447 prize scroll (Youssef labels, test 1447h)'
    return keys


def aligned_table(readme):
    """The ink_9um README's aligned table: [(name, scroll, public segment id, S3 zarr prefix)]."""
    rows = []
    for line in readme.splitlines():
        m = re.match(r'\|\s*(pherc[\w-]+)\s*\|\s*([^|]+?)\s*\|\s*\[([^\]]+?)\s*·[^\]]*\]\(https://[^#]+#([^)]+\.zarr)/?\)', line)
        if m:
            name, scroll_txt, seg, key = m.groups()
            scroll = key.split('/')[0]
            rows.append((name, scroll, seg, key.rstrip('/') + '/'))
    return rows


def stage_plan(c=None):
    c = c or cfg()
    d = data_dir(c)
    d.mkdir(parents=True, exist_ok=True)
    items = []
    # teacher + human0139 from the challenger corpus
    ch = C.read_json(C.rel(c['data']['challenger_plan']))
    for it in ch:
        if it['kind'] in ('train', 'extra') and 'error' not in it:
            scroll = SCROLL_OF_OBJ[it['object']]
            if it.get('test') == 'human':                     # the TEAM maps of the human-labelled wraps (F12k)
                continue                                      # -> those wraps enter as human0139
            items.append(dict(name=f"t_{it['object']}_{it['segment'][:40]}", source='teacher', kind='teacher',
                              scroll=scroll, obj=it['object'], um=float(UM[scroll]), public_id=it['segment'],
                              wrap=wrap_key(scroll, it['segment']), ch_item=it))
        elif it['kind'] == 'human' and 'error' not in it:
            items.append(dict(name=f"h_0139_{it['segment'][:40]}", source='human0139', kind='human',
                              scroll='PHerc0139', obj='0139h', um=9.362, public_id=it['segment'],
                              wrap=wrap_key('PHerc0139', it['segment']), ch_item=it))
    # ink_9um aligned
    rd = C.rel(c['data']['ink9um_dir'])
    readme = (rd / 'README.md').read_text(encoding='utf-8') if (rd / 'README.md').exists() else ''
    for name, scroll, seg, key in aligned_table(readme):
        items.append(dict(name=f'a_{name}', source='ink9um', kind='human', scroll=scroll, obj=name, um=ALIGNED_UM,
                          public_id=seg, wrap=wrap_key(scroll, seg), sv_key=key,
                          label_dir=rel_str(rd / 'labels' / 'aligned-scrollprizeorg-21slices' / name)))
    # the v8 patch pack
    pd = C.rel(c['data']['v8pack_dir'])
    if (pd / 'segments.json').exists():
        segs = C.read_json(pd / 'segments.json')['train']
        for i, s in enumerate(segs):
            scroll = SCROLL_OF_GROUP[s['group']]
            items.append(dict(name=f"p_{s['id']}", source='v8pack', kind='ir' if s['group'] == 'Frags' else 'human',
                              scroll=scroll, obj=s['group'], um=float(UM[s['group']]), public_id=s['id'],
                              wrap=wrap_key(scroll, s['id']), seg_index=i, patch_start=int(s['patch_start']),
                              patch_end=int(s['patch_end']), layer_range=list(s['layer_range']),
                              canvas_shape=list(s['canvas_shape'])))
    # PHerc1447: held out, a test
    sd = C.rel(c['data']['pherc1447_dir'])
    for w in ('w058', 'w060'):
        items.append(dict(name=f'x_1447_{w}', source='pherc1447', kind='heldout', scroll='PHerc1447', obj='1447',
                          um=8.64, public_id=w, wrap=f'PHerc1447:{w}', dir=rel_str(sd / w)))
    plan = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), config=rel_str(CONFIG),
                held_out=held_out_keys(c), claim_scrolls=list(CLAIM_SCROLLS), items=items)
    C.write_json(d / 'plan.json', plan)
    by = {}
    for it in items:
        by[it['source']] = by.get(it['source'], 0) + 1
    C.log('plan: ' + ', '.join(f'{k} {v}' for k, v in sorted(by.items())) + f' -> {d / "plan.json"}')
    return plan


def read_plan(c=None):
    p = data_dir(c) / 'plan.json'
    if not p.exists():
        raise FileNotFoundError(f'{p}: run `inkcx_data.py plan` first')
    return C.read_json(p)


# ------------------------------------------------------------------------------------------------------ gate
def stage_gate(c=None):
    """gate.json: per item use / reasons (held out, twin, 3-D overlap)."""
    c = c or cfg()
    plan = read_plan(c)
    held = plan['held_out']
    items = plan['items']
    annotated_wraps = {it['wrap'] for it in items if it['kind'] in ('human', 'ir')}
    gate = {}
    for it in items:
        reasons = []
        if it['kind'] == 'heldout' or it['wrap'] in held:
            reasons.append('held out: ' + held.get(it['wrap'], 'test segment'))
        if it['scroll'] in CLAIM_SCROLLS:
            reasons.append(f"claim scroll {it['scroll']}")
        if it['kind'] == 'teacher' and it['wrap'] in annotated_wraps:
            reasons.append('twin: the wrap has annotations')
        gate[it['name']] = dict(use=not reasons, reasons=reasons, wrap=it['wrap'], kind=it['kind'],
                                source=it['source'], scroll=it['scroll'])
    # 3-D overlap: every pack and teacher segment of a scroll with held-out tests against each test's surface. A
    # candidate that IS a test's papyrus (more than overlap_drop_within3 of the test's points within 3 vox, e.g.
    # Youssef's 0500P2 'front' = 89 % of a 0500P2 test) is dropped; a neighbouring wrap (points within 10 vox at
    # the wrap gaps only) is recorded and kept. No public geometry on a scroll with tests = dropped.
    thr3 = float(c['data'].get('overlap_drop_within3', 0.05))
    gate_teacher = bool(c['data'].get('gate_teacher_overlap', True))
    tests_by_scroll = {}
    for k, note in held.items():
        scroll, seg = k.split(':', 1)
        if note.startswith('suite test'):
            tests_by_scroll.setdefault(scroll, []).append(seg)
    for it in items:
        if it['source'] not in ('v8pack', 'teacher') or (it['source'] == 'teacher' and not gate_teacher):
            continue
        if not gate[it['name']]['use'] or it['scroll'] not in tests_by_scroll:
            continue
        res = overlap_with_tests(it, tests_by_scroll[it['scroll']], c)
        gate[it['name']]['overlap'] = res
        vals = [r for r in res.values() if r]
        if not vals:
            gate[it['name']]['use'] = False
            gate[it['name']]['reasons'].append('3-D overlap untestable (no public geometry) on a scroll with tests')
            continue
        w3, w10 = max(r['within3'] for r in vals), max(r['within10'] for r in vals)
        gate[it['name']]['within3_max'], gate[it['name']]['within10_max'] = w3, w10
        if w3 > thr3:
            gate[it['name']]['use'] = False
            gate[it['name']]['reasons'].append(f'same papyrus as a test: within3 {w3:.3f} > {thr3}')
    C.write_json(data_dir(c) / 'gate.json', dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                                                 plan_sha=sha_of(data_dir(c) / 'plan.json'), items=gate))
    n_use = sum(g['use'] for g in gate.values())
    C.log(f'gate: {n_use} of {len(gate)} usable; dropped: ' +
          '; '.join(f"{n} ({'; '.join(g['reasons'])})" for n, g in gate.items() if not g['use']))
    return gate


DL = 'https://dl.ash2txt.org/full-scrolls/'
VOLPKG = {'PHerc0172': 'Scroll5/PHerc172.volpkg', 'PHercParis4': 'Scroll1/PHercParis4.volpkg'}


def obj_points(scroll, seg_id, c):
    """Mesh points of a segment from the data server's volpkg paths (older segment ids absent from the open-data
    bucket; same volume frame, voxel units): vertices plus face centroids and edge midpoints (denser than the
    vertex grid for the 10-vox test). Cached under <data>/obj/<scroll>/<id>.obj; None when absent."""
    if scroll not in VOLPKG:
        return None
    loc = data_dir(c) / 'obj' / scroll / f'{seg_id}.obj'
    if not loc.exists():
        import urllib.request
        loc.parent.mkdir(parents=True, exist_ok=True)
        tmp = loc.with_suffix('.part')
        got = False
        for fname in (f'{seg_id}.obj', f'{seg_id}_flat.obj'):         # the 2024 Scroll 5 paths carry *_flat.obj
            url = f'{DL}{VOLPKG[scroll]}/paths/{seg_id}/{fname}'
            try:
                with urllib.request.urlopen(url, timeout=120) as r, open(tmp, 'wb') as f:
                    while True:
                        b = r.read(1 << 22)
                        if not b:
                            break
                        f.write(b)
                os.replace(tmp, loc)
                got = True
                break
            except Exception as e:
                C.log(f'{seg_id}: no mesh at {url} ({str(e)[:80]})')
        if not got:
            return None
    v, faces = [], []
    with open(loc, 'r', encoding='utf-8', errors='replace') as fh:
        for line in fh:
            if line.startswith('v '):
                p = line.split()
                v.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith('f '):
                faces.append([int(t.split('/')[0]) - 1 for t in line.split()[1:4]])
    v = np.asarray(v, np.float64).reshape(-1, 3)
    if len(v) == 0:                                      # an HTML page or a truncated body is not a mesh: never
        C.log(f'{seg_id}: {loc} holds no vertices; discarded')   # cache it, never pass the gate on it
        try:
            os.remove(loc)
        except OSError:
            pass
        return None
    if faces:
        f = np.asarray(faces, np.int64)
        a, b, cc = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        v = np.concatenate([v, (a + b + cc) / 3, (a + b) / 2, (b + cc) / 2, (a + cc) / 2])
    return v


def public_name_of_wrap(scroll, wrap):
    """The open-data segment of a wrap named only by its papyrus ('PHerc0139:w033' -> '20260219000000-w033_...';
    'PHerc0500P2:front' -> '20250628074500-500P2_front'); None when no public segment carries that wrap."""
    from team_ink_inventory import ls
    key = wrap.split(':', 1)[1]
    names = [s.rstrip('/').split('/')[-1] for s in ls(f'{scroll}/segments/')[0]]
    hits = [n for n in names if (f'-{key}_' in n or n.endswith(f'-{key}') or (key == 'front' and n.endswith('_front')))]
    return sorted(hits)[0] if hits else None


def overlap_with_tests(it, tests, c):
    """{test prefix: {within3, within10} | None}: the pack segment's geometry (the public tifxyz, else the data
    server's mesh) against each test segment's tifxyz (inkch_overlap: densified grids, share of the TEST's points
    within 3 / 10 vox of the candidate's)."""
    import inkch_overlap as O
    um = {'PHerc0172': '7.91um', 'PHerc0139': '9.362um', 'PHerc0814': '9.362um', 'PHerc0500P2': '9.362um',
          'PHerc0009B': '8.64um', 'PHerc0343P': '8.64um', 'PHerc0841': '9.366um'}[it['scroll']]
    out = {}
    cand_name = O.find_segment_name(it['scroll'], it['public_id']) or public_name_of_wrap(it['scroll'], it['wrap'])
    cand = O.fetch_tifxyz(it['scroll'], cand_name, um) if cand_name else None
    if cand is not None:
        cand_pts = O.densify(*cand)
    else:
        cand_pts = obj_points(it['scroll'], it['public_id'], c)
    if cand_pts is None or len(cand_pts) == 0:          # no geometry = untestable, never 'no overlap'
        return {t: None for t in tests}
    C.log(f"{it['name']}: {len(cand_pts):,} candidate points ({'tifxyz' if cand is not None else 'mesh'})")
    for t in tests:
        tn = O.find_segment_name(it['scroll'], t) or public_name_of_wrap(it['scroll'], f"{it['scroll']}:{t}")
        tt = O.fetch_tifxyz(it['scroll'], tn, um) if tn else None
        out[t] = O.overlap(O.densify(*tt), cand_pts) if tt is not None else None
        if tt is None:
            C.log(f"{it['name']}: test {t} has no public tifxyz ({tn})")
    return out


def sha_of(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ----------------------------------------------------------------------------------------------------- fetch
def zarr_array(p):
    import zarr
    g = zarr.open(str(p), mode='r')
    return g['0'] if hasattr(g, 'keys') and '0' in g else g


def label_planes(it, c):
    """(ink, sup, val) bool planes of an aligned item at the annotated plane (10 of 21); val None when absent."""
    ld = C.rel(it['label_dir'])
    name = it['obj']

    def plane(suffix):
        p = ld / f'{name}_{suffix}.zarr'
        if not p.exists():
            return None
        a = zarr_array(p)
        z = a.shape[0] // 2 if a.ndim == 3 else None
        return (np.asarray(a[z]) if z is not None else np.asarray(a)) > 0
    ink, sup, val = plane('inklabels'), plane('supervision_mask'), plane('validation_mask')
    if ink is None or sup is None:
        raise FileNotFoundError(f'{ld}: inklabels / supervision_mask missing (job inkcx_fetch_ink9um_labels?)')
    return ink, sup, val


def bbox_of(mask, margin, shape):
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    return (max(0, int(ys.min()) - margin), max(0, int(xs.min()) - margin),
            min(shape[0], int(ys.max()) + 1 + margin), min(shape[1], int(xs.max()) + 1 + margin))


def fetch_aligned(it, c, threads=32):
    """Level-2 chunks of the item's 2.399 um surface volume under the supervision bbox (+ crop_margin) into a local
    single-level zarr (<data>/aligned/<name>/sv2.zarr); missing chunks are the fill value. Resumable."""
    import inkch_fetch as IF
    ink, sup, _ = label_planes(it, c)
    margin = int(c['data'].get('crop_margin', 256))
    bb = bbox_of(sup | ink, margin, sup.shape)
    loc = data_dir(c) / 'aligned' / it['obj'] / 'sv2.zarr'
    loc.mkdir(parents=True, exist_ok=True)
    key = it['sv_key'] + '2/'
    za = loc / '.zarray'
    if not za.exists():
        IF.chunk_download(key + '.zarray', za)
    meta = json.loads(za.read_text())
    shape, chunks = meta['shape'], meta['chunks']
    if tuple(shape[1:]) != tuple(sup.shape):
        raise RuntimeError(f"{it['name']}: label canvas {sup.shape} != level-2 canvas {shape[1:]}")
    if bb is None:
        C.write_json(loc / 'bbox.json', dict(bbox=None))
        return 0
    y0, x0, y1, x1 = bb
    cy0, cy1 = y0 // chunks[1], (y1 - 1) // chunks[1]
    cx0, cx1 = x0 // chunks[2], (x1 - 1) // chunks[2]
    sep = meta.get('dimension_separator', '.')
    # 2026-10-12 revival: data.fetch_selective_chunks = k fetches only the chunks within k chunks of a labelled px
    # (k = 2 at 128 px = 256 px, the crop margin) instead of the whole bbox: a training window reaches at most
    # jitter 64 + source 192 / 2 = 160 px from a labelled px, so the chunks left out are never read (they stay the
    # fill value 0 in the cache). The remaining 12 aligned volumes: 16,699 chunks (~30 GB) instead of 62,276.
    k = int(c['data'].get('fetch_selective_chunks', 0))
    want = chunk_set(sup | ink, (chunks[1], chunks[2]), k, (cy0, cy1, cx0, cx1))
    jobs = []
    for cy, cx in want:
        name = f'0{sep}{cy}{sep}{cx}'
        dst = loc / (f'0/{cy}/{cx}' if sep == '/' else name)
        if not dst.exists() and not (loc / f'{name}.missing').exists():
            jobs.append((key + name, dst, loc / f'{name}.missing'))
    C.write_json(loc / 'bbox.json', dict(bbox=[y0, x0, y1, x1], chunks_total=len(want), chunk=chunks, sep=sep,
                                          selective_chunks=k))

    def one(j):
        k, dst, miss = j
        try:
            IF.chunk_download(k, dst)
            return 1
        except FileNotFoundError:
            miss.parent.mkdir(parents=True, exist_ok=True)
            miss.write_text('404')
            return 0
    t = time.time()
    n = 0
    if jobs:
        with ThreadPoolExecutor(threads) as ex:
            n = sum(ex.map(one, jobs))
    # completion = every chunk of the bbox is either present or recorded as missing (404); build_aligned refuses
    # anything else, so an interrupted fetch can never be baked into the cache as a zero-filled volume
    present = sum(1 for cy, cx in want if (loc / (f'0/{cy}/{cx}' if sep == '/' else f'0{sep}{cy}{sep}{cx}')).exists())
    missing = sum(1 for cy, cx in want if (loc / f'0{sep}{cy}{sep}{cx}.missing').exists())
    total = len(want)
    done = present + missing == total
    C.write_json(loc / 'fetch_complete.json', dict(complete=done, present=present, missing=missing, total=total))
    C.log(f"{it['name']}: {n} of {len(jobs)} chunks fetched ({time.time() - t:.0f} s); bbox {bb}; "
          f"{'complete' if done else 'INCOMPLETE'} ({present} present, {missing} missing of {total})")
    return n


HF_BUCKET = 'hf://buckets/scrollprize/datasets/ink_9um'
PACK_REPO, PHERC1447_REPO = 'YoussefMoNader/ink-8um-v8-patchpack', 'YoussefMoNader/ink-8um-pherc1447-surfaces'
PACK_FILES = ['README.md', 'SHA256SUMS', 'segments.json', 'train_images.npy', 'train_labels.npy', 'train_xyxys.npy',
              'train_seg_idx.npy']


def stage_public(c=None):
    """The public downloads the round-1 lane ran as separate orchestrator jobs (2026-10-07), now one resumable stage
    (2026-10-12 revival; the 10-09 cleanup deleted the first copy): the ink_9um README + aligned label zarrs (hf
    buckets sync), Youssef's v8 patch pack (train arrays only; val_* is not used) and his PHerc1447 surfaces (the
    held-out 1447h test). Existing files are kept (sync / hf_hub_download skip complete files)."""
    import subprocess
    from huggingface_hub import hf_hub_download, snapshot_download
    c = c or cfg()
    hf = Path(sys.executable).with_name('hf.exe' if os.name == 'nt' else 'hf')
    rd = C.rel(c['data']['ink9um_dir'])
    rd.mkdir(parents=True, exist_ok=True)
    t = time.time()
    if not (rd / 'README.md').exists():
        subprocess.run([str(hf), 'buckets', 'cp', f'{HF_BUCKET}/README.md', str(rd / 'README.md')], check=True)
    lab = rd / 'labels' / 'aligned-scrollprizeorg-21slices'
    lab.mkdir(parents=True, exist_ok=True)
    segs = [ln.split('/')[-2] for ln in subprocess.run(
        [str(hf), 'buckets', 'ls', f'{HF_BUCKET}/labels/aligned-scrollprizeorg-21slices'], capture_output=True,
        text=True, check=True).stdout.split() if ln.rstrip('/').count('/') >= 3 and ln.endswith('/')]
    # one sync per segment, INKCX_SYNC_PAR at once: the per-file request latency, not the bandwidth, bounds a single
    # sync (~40 files/s); 8 at once drew HTTP 429 from the unauthenticated xet CAS server (2026-10-12), 3 is the default.
    # --ignore-times: a re-run skips every file already present at its size, so an interrupted sync resumes.
    procs = []
    for i, sg in enumerate(segs):
        procs.append(subprocess.Popen([str(hf), 'buckets', 'sync', f'{HF_BUCKET}/labels/aligned-scrollprizeorg-21slices/{sg}',
                                       str(lab / sg), '--ignore-times', '--format', 'quiet']))
        while sum(p.poll() is None for p in procs) >= int(os.environ.get('INKCX_SYNC_PAR', '3')):
            time.sleep(2)
    bad = [p.wait() for p in procs]
    if any(bad):
        raise RuntimeError(f'label sync failed for {sum(1 for b in bad if b)} segments')
    C.log(f'ink_9um README + aligned labels: {sum(1 for _ in lab.rglob("*"))} files ({time.time() - t:.0f} s)')
    sd = C.rel(c['data']['pherc1447_dir'])
    t = time.time()
    snapshot_download(PHERC1447_REPO, repo_type='dataset', local_dir=str(sd), max_workers=8)
    C.log(f'PHerc1447 surfaces -> {sd} ({time.time() - t:.0f} s)')
    pd = C.rel(c['data']['v8pack_dir'])
    for f in PACK_FILES:
        t = time.time()
        p = hf_hub_download(PACK_REPO, f, repo_type='dataset', local_dir=str(pd))
        C.log(f'v8pack {f}: {Path(p).stat().st_size / 1e9:.2f} GB ({time.time() - t:.0f} s)')


def chunk_set(mask, chunk_hw, k, span):
    """[(cy, cx)] chunks to fetch inside span = (cy0, cy1, cx0, cx1) (inclusive): all of them for k = 0, else only
    those within k chunks (8-connected dilation) of a chunk holding a mask pixel."""
    cy0, cy1, cx0, cx1 = span
    keep = None
    if k > 0:
        from scipy import ndimage
        keep = np.zeros((mask.shape[0] // chunk_hw[0] + 1, mask.shape[1] // chunk_hw[1] + 1), bool)
        ys, xs = np.nonzero(mask)
        keep[ys // chunk_hw[0], xs // chunk_hw[1]] = True
        keep = ndimage.binary_dilation(keep, structure=np.ones((3, 3), bool), iterations=k)
    return [(cy, cx) for cy in range(cy0, cy1 + 1) for cx in range(cx0, cx1 + 1) if keep is None or keep[cy, cx]]


def stage_fetch(c=None, only=None):
    """Aligned source volumes (chunk-selective) + presence / checksum of the orchestrator-fetched sets."""
    c = c or cfg()
    plan = read_plan(c)
    pd = C.rel(c['data']['v8pack_dir'])
    for f in ('train_images.npy', 'train_labels.npy', 'segments.json'):
        C.log(f'v8pack {f}: ' + ('present' if (pd / f).exists() else 'MISSING (orchestrator job inkcx_fetch_v8pack)'))
    sd = C.rel(c['data']['pherc1447_dir'])
    C.log('pherc1447 w058 labels: ' + ('present' if (sd / 'w058/labels/inklabels.png').exists() else 'MISSING'))
    for it in plan['items']:
        if it['source'] != 'ink9um' or (only and it['name'] not in only):
            continue
        fetch_aligned(it, c, int(c['data'].get('threads', 32)))


def verify_pack(c=None):
    """SHA256SUMS of the pack (the big arrays take minutes): {file: ok}."""
    c = c or cfg()
    pd = C.rel(c['data']['v8pack_dir'])
    out = {}
    for line in (pd / 'SHA256SUMS').read_text().splitlines():
        h, f = line.split()
        p = pd / f
        out[f] = p.exists() and C.sha256_file(p) == h
        C.log(f'{f}: {"ok" if out[f] else "BAD / missing"}')
    return out


# --------------------------------------------------------------------------------------------- the segment
class Seg:
    """One segment in RAM (dense or tiled). Attributes the trainer uses: name, obj, scroll, kind, um, D, H, W,
    ink / sup (H, W) bool, sup_idx / ink_idx (N, 2) int32, n_sup (the draw weight), window()."""
    tiles = None

    def __getstate__(self):
        """Pickled WITHOUT its memory-mapped layers when it knows their files (vol_path / tiles_path, load_seg):
        a spawn DataLoader worker (Windows, 2026-10-14) reopens them instead of receiving a copy of the corpus. Such
        a segment's labels travel as bits and its index arrays not at all (the worker's finish(sup_stride) rebuilds
        them identically), unless override_labels fixed the draw pool (sup_idx_custom: sup_idx and n_sup travel)."""
        st = dict(self.__dict__)
        cached = False
        for key in ('vol', 'tiles'):
            if isinstance(st.get(key), np.memmap) and st.get(key + '_path'):
                st[key] = None
                cached = True
        if cached:
            st['ink'] = ('bits', np.packbits(self.ink))
            st['sup'] = ('bits', np.packbits(self.sup))
            st.pop('ink_idx', None)
            if not st.get('sup_idx_custom'):
                st.pop('sup_idx', None)
        return st

    def __setstate__(self, st):
        self.__dict__.update(st)
        for key in ('vol', 'tiles'):
            if self.__dict__.get(key) is None and self.__dict__.get(key + '_path'):
                setattr(self, key, np.load(self.__dict__[key + '_path'], mmap_mode='r'))
        n = int(self.H) * int(self.W)
        for key in ('ink', 'sup'):
            v = self.__dict__.get(key)
            if isinstance(v, tuple) and v[0] == 'bits':
                setattr(self, key, np.unpackbits(v[1], count=n).reshape(self.H, self.W).astype(bool))
        if 'ink_idx' not in self.__dict__:
            if self.__dict__.get('sup_idx_custom'):           # the fixed pool and its weight stay as they came
                ys, xs = np.nonzero(self.ink & self.sup)
                self.ink_idx = np.stack([ys, xs], 1).astype(np.int32)
            else:
                self.finish(int(self.__dict__.get('sup_stride', 1)))

    def window(self, z0, nz, y0, x0, S):
        """(nz, S, S) uint8 layers and (S, S) int8 labels of the window with top-left (y0, x0): zero / -1 outside."""
        X = np.zeros((nz, S, S), np.uint8)
        L = np.full((S, S), -1, np.int8)
        a0, b0, a1, b1 = max(0, y0), max(0, x0), min(self.H, y0 + S), min(self.W, x0 + S)
        if a1 <= a0 or b1 <= b0:
            return X, L
        L[a0 - y0:a1 - y0, b0 - x0:b1 - x0] = np.where(self.sup[a0:a1, b0:b1], self.ink[a0:a1, b0:b1], -1)
        if self.tiles is None:
            X[:, a0 - y0:a1 - y0, b0 - x0:b1 - x0] = self.vol[z0:z0 + nz, a0:a1, b0:b1]
            return X, L
        for ty in range(a0 // TS, (a1 - 1) // TS + 1):
            for tx in range(b0 // TS, (b1 - 1) // TS + 1):
                t = self.tmap.get((ty, tx))
                if t is None:
                    continue
                ya, yb = max(a0, ty * TS), min(a1, (ty + 1) * TS)
                xa, xb = max(b0, tx * TS), min(b1, (tx + 1) * TS)
                X[:, ya - y0:yb - y0, xa - x0:xb - x0] = self.tiles[t, z0:z0 + nz, ya - ty * TS:yb - ty * TS,
                                                                    xa - tx * TS:xb - tx * TS]
        return X, L

    def finish(self, sup_stride=1):
        ys, xs = np.nonzero(self.sup)
        self.sup_idx = np.stack([ys, xs], 1).astype(np.int32)
        self.n_sup = int(len(self.sup_idx))
        ys, xs = np.nonzero(self.ink & self.sup)
        self.ink_idx = np.stack([ys, xs], 1).astype(np.int32)
        if sup_stride > 1 and len(self.sup_idx) > sup_stride:
            off = int(hashlib.md5(self.name.encode()).hexdigest(), 16) % sup_stride
            self.sup_idx = self.sup_idx[off::sup_stride].copy()
        self.sup_stride = int(sup_stride)                    # a pickled copy rebuilds the same pool
        return self


def pack_layer_range(c):
    """The 21 kept layers of the pack's 24-layer windows: the label plane is window index 12 (render z D//2 lands
    there for every segment), so [2, 23) centres the kept stack on it like build_teacher's D//2 - 21//2 rule."""
    l0, l1 = (int(v) for v in c['data'].get('pack_layers', [2, 23]))
    return l0, l1


def cache_key(it, c):
    """Cache file stem. The content-affecting data keys are part of it where they change the arrays: keep_layers for
    every segment, the pack layer range for the tiled pack segments (so a change forces their rebuild)."""
    kl, st = int(c['data'].get('keep_layers', KEEP)), int(c['data'].get('sup_stride', 1))
    key = f"inkcx__{it['name']}__k{kl}_s{st}"
    if it.get('source') == 'v8pack':
        l0, l1 = pack_layer_range(c)
        key += f'_pl{l0}-{l1}'
    return ''.join(ch if ch.isalnum() or ch in '-_.' else '_' for ch in key)


def cache_paths(it, c):
    """The item's cache files: in the corpus's own seg_cache, else in the first of data.cache_dirs (read-only
    corpora this one extends, 2026-10-12: corpus v2 reads v1's caches in place) that has them; new builds always
    go to the own seg_cache."""
    k = cache_key(it, c)
    d = cache_dir(c)
    if not (d / f'{k}.lab.npz').exists():
        for x in c['data'].get('cache_dirs') or ():
            if (C.rel(x) / f'{k}.lab.npz').exists():
                d = C.rel(x)
                break
    return dict(vol=d / f'{k}.vol.npy', tiles=d / f'{k}.tiles.npy', tidx=d / f'{k}.tidx.npy',
                cov=d / f'{k}.cov.npy', lab=d / f'{k}.lab.npz')


def save_seg(s, paths):
    cache_dir().mkdir(parents=True, exist_ok=True)
    meta = dict(ink=np.packbits(s.ink), sup=np.packbits(s.sup), shape=np.array([s.H, s.W]), um=np.array(s.um),
                name=np.array(s.name), obj=np.array(s.obj), scroll=np.array(s.scroll), kind=np.array(s.kind),
                D=np.array(s.D), tiled=np.array(s.tiles is not None), origin=np.array(getattr(s, 'origin', (0, 0))))
    tmp = paths['lab'].with_name(paths['lab'].name + '.tmp.npz')
    np.savez(tmp, **meta)
    if s.tiles is None:
        tv = paths['vol'].with_name(paths['vol'].name + '.tmp.npy')
        np.save(tv, s.vol)
        os.replace(tv, paths['vol'])
    else:
        for k, arr in (('tiles', s.tiles), ('tidx', s.tidx), ('cov', np.packbits(s.cov))):
            tv = paths[k].with_name(paths[k].name + '.tmp.npy')
            np.save(tv, arr)
            os.replace(tv, paths[k])
    os.replace(tmp, paths['lab'])


def load_seg(paths, sup_stride=1, mmap=False):
    """mmap: the layers (vol / tiles) stay memory-mapped files (2026-10-12 revival; user 10-08: the corpus must
    not sit in RAM, <= 40 GB resident) -- Seg.window copies only the window it cuts; labels and indices are
    resident either way."""
    mode = 'r' if mmap else None
    z = np.load(paths['lab'])
    s = Seg()
    s.H, s.W = (int(v) for v in z['shape'])
    n = s.H * s.W
    s.ink = np.unpackbits(z['ink'], count=n).reshape(s.H, s.W).astype(bool)
    s.sup = np.unpackbits(z['sup'], count=n).reshape(s.H, s.W).astype(bool)
    s.um, s.name, s.obj, s.scroll, s.kind = float(z['um']), str(z['name']), str(z['obj']), str(z['scroll']), str(z['kind'])
    s.D = int(z['D'])
    s.origin = tuple(int(v) for v in z['origin'])
    if bool(z['tiled']):
        s.tiles = np.load(paths['tiles'], mmap_mode=mode)
        s.tiles_path = str(paths['tiles']) if mmap else None
        s.tidx = np.load(paths['tidx'])
        s.cov = np.unpackbits(np.load(paths['cov']), count=len(s.tidx) * TS * TS).reshape(len(s.tidx), TS, TS).astype(bool)
        s.tmap = {(int(a), int(b)): i for i, (a, b) in enumerate(s.tidx)}
        assert s.tiles.shape[1] == s.D
    else:
        s.vol = np.load(paths['vol'], mmap_mode=mode)
        s.vol_path = str(paths['vol']) if mmap else None
        assert s.vol.shape == (s.D, s.H, s.W), (paths['vol'], s.vol.shape, (s.D, s.H, s.W))
    return s.finish(sup_stride)


def cached(it, c):
    p = cache_paths(it, c)
    return p['lab'].exists() and (p['vol'].exists() or p['tiles'].exists())


# ------------------------------------------------------------------------------------------------- builders
def crop_to(s, bb):
    """Crop a dense segment's arrays to bbox (y0, x0, y1, x1); origin remembered."""
    y0, x0, y1, x1 = bb
    s.vol = np.ascontiguousarray(s.vol[:, y0:y1, x0:x1])
    s.ink, s.sup = np.ascontiguousarray(s.ink[y0:y1, x0:x1]), np.ascontiguousarray(s.sup[y0:y1, x0:x1])
    s.H, s.W = s.ink.shape
    s.origin = (y0, x0)
    return s


def build_teacher(it, c):
    """A challenger-corpus segment (teacher map or the native human wraps) through inkch_train.Segment, slimmed to
    the central keep_layers (inkssl_train.slim_segment's rule) and cropped to the supervised bbox + margin."""
    import inkch_train as IT
    src = IT.Segment(it['ch_item'])
    s = Seg()
    s.name, s.obj, s.scroll, s.kind, s.um = it['name'], it['obj'], it['scroll'], it['kind'], it['um']
    kl = int(c['data'].get('keep_layers', KEEP))
    D = src.vol.shape[0]
    a = D // 2 - kl // 2 if D > kl else 0
    s.vol = np.ascontiguousarray(src.vol[a:a + kl]) if D > kl else src.vol
    s.D = s.vol.shape[0]
    s.ink, s.sup = src.ink, src.sup & (s.vol[s.D // 2] > 0)
    s.H, s.W = s.ink.shape
    bb = bbox_of(s.sup, int(c['data'].get('crop_margin', 256)), s.ink.shape)
    if bb is None:
        raise RuntimeError(f"{it['name']}: no supervised pixel")
    return crop_to(s, bb)


def pooled_stack(z, bb, pool=POOL_Z, keep=POOL_KEEP, rows=256):
    """The team's ~9.6 um stack from a level-2 (109, H, W) array under bbox: 4x z mean-pooling of the first 108
    slices, the central 21 pooled slices kept; row stripes keep the float buffer small."""
    y0, x0, y1, x1 = bb
    nz = (z.shape[0] // pool)
    k0, k1 = keep
    out = np.zeros((k1 - k0, y1 - y0, x1 - x0), np.uint8)
    for r in range(y0, y1, rows):
        r1 = min(y1, r + rows)
        blk = np.asarray(z[:nz * pool, r:r1, x0:x1]).astype(np.float32)
        pooled = blk.reshape(nz, pool, r1 - r, x1 - x0).mean(1)
        out[:, r - y0:r1 - y0] = np.clip(np.rint(pooled[k0:k1]), 0, 255).astype(np.uint8)
    return out


def build_aligned(it, c):
    ink, sup, val = label_planes(it, c)
    loc = data_dir(c) / 'aligned' / it['obj'] / 'sv2.zarr'
    bbj = C.read_json(loc / 'bbox.json') if (loc / 'bbox.json').exists() else None
    if not bbj or not bbj.get('bbox'):
        raise FileNotFoundError(f"{it['name']}: level-2 chunks not fetched (inkcx_data.py fetch)")
    fc = C.read_json(loc / 'fetch_complete.json') if (loc / 'fetch_complete.json').exists() else None
    if not fc or not fc.get('complete'):
        raise FileNotFoundError(f"{it['name']}: level-2 fetch incomplete ({fc}); rerun inkcx_data.py fetch")
    z = zarr_array(loc)
    bb = tuple(bbj['bbox'])
    s = Seg()
    s.name, s.obj, s.scroll, s.kind, s.um = it['name'], it['obj'], it['scroll'], it['kind'], it['um']
    s.vol = pooled_stack(z, bb)
    s.D = s.vol.shape[0]
    y0, x0, y1, x1 = bb
    s.ink = np.ascontiguousarray(ink[y0:y1, x0:x1])
    s.sup = np.ascontiguousarray(sup[y0:y1, x0:x1]) & (s.vol[s.D // 2] > 0)
    if val is not None:
        s.sup &= ~val[y0:y1, x0:x1]
    s.H, s.W = s.ink.shape
    s.origin = (y0, x0)
    return s


def build_pack(it, c, images=None, labels=None, xyxys=None):
    """The pack's windows of one segment painted into 128-px tiles (identical where windows overlap); the
    pack_layers kept; labels from the window labels; coverage = painted pixels."""
    if images is None:
        pd = C.rel(c['data']['v8pack_dir'])
        images = np.load(pd / 'train_images.npy', mmap_mode='r')
        labels = np.load(pd / 'train_labels.npy', mmap_mode='r')
        xyxys = np.load(pd / 'train_xyxys.npy')
    l0, l1 = pack_layer_range(c)
    a, b = it['patch_start'], it['patch_end']
    xy = xyxys[a:b]
    H, W = (int(v) for v in it['canvas_shape'])
    ty0, tx0 = int(xy[:, 1].min()) // TS, int(xy[:, 0].min()) // TS
    ty1, tx1 = (int(xy[:, 3].max()) - 1) // TS, (int(xy[:, 2].max()) - 1) // TS
    tmap, tiles, lab_t, cov = {}, [], [], []
    for i in range(a, b):
        x1, y1, x2, y2 = (int(v) for v in xyxys[i])
        img = np.asarray(images[i])[:, :, l0:l1]                 # (64, 64, 24) -> layers last
        lab = np.asarray(labels[i])
        for ty in range(y1 // TS, (y2 - 1) // TS + 1):
            for tx in range(x1 // TS, (x2 - 1) // TS + 1):
                k = (ty - ty0, tx - tx0)
                t = tmap.get(k)
                if t is None:
                    t = len(tiles)
                    tmap[k] = t
                    tiles.append(np.zeros((l1 - l0, TS, TS), np.uint8))
                    lab_t.append(np.zeros((TS, TS), np.uint8))
                    cov.append(np.zeros((TS, TS), bool))
                ya, yb = max(y1, ty * TS), min(y2, (ty + 1) * TS)
                xa, xb = max(x1, tx * TS), min(x2, (tx + 1) * TS)
                sub = img[ya - y1:yb - y1, xa - x1:xb - x1]
                tiles[t][:, ya - ty * TS:yb - ty * TS, xa - tx * TS:xb - tx * TS] = np.moveaxis(sub, -1, 0)
                lab_t[t][ya - ty * TS:yb - ty * TS, xa - tx * TS:xb - tx * TS] = lab[ya - y1:yb - y1, xa - x1:xb - x1]
                cov[t][ya - ty * TS:yb - ty * TS, xa - tx * TS:xb - tx * TS] = True
    s = Seg()
    s.name, s.obj, s.scroll, s.kind, s.um = it['name'], it['obj'], it['scroll'], it['kind'], it['um']
    s.tiles = np.stack(tiles) if tiles else np.zeros((0, l1 - l0, TS, TS), np.uint8)
    s.tidx = np.array([[k[0], k[1]] for k, _ in sorted(tmap.items(), key=lambda kv: kv[1])], np.int32).reshape(-1, 2)
    s.cov = np.stack(cov) if cov else np.zeros((0, TS, TS), bool)
    s.tmap = tmap
    s.D = l1 - l0
    s.H, s.W = (ty1 - ty0 + 1) * TS, (tx1 - tx0 + 1) * TS
    s.origin = (ty0 * TS, tx0 * TS)
    s.ink = np.zeros((s.H, s.W), bool)
    s.sup = np.zeros((s.H, s.W), bool)
    mid = s.D // 2
    for (ty, tx), t in tmap.items():
        lb = lab_t[t]
        paper = cov[t] & (s.tiles[t, mid] > 0)
        s.ink[ty * TS:(ty + 1) * TS, tx * TS:(tx + 1) * TS] = lb >= 128
        s.sup[ty * TS:(ty + 1) * TS, tx * TS:(tx + 1) * TS] = paper & ((lb >= 128) | (lb <= 64))
    return s


def stage_labels(c=None, only=None):
    """Build the cache for every usable item (gate.json) that is not cached yet."""
    c = c or cfg()
    plan, gate = read_plan(c), C.read_json(data_dir(c) / 'gate.json')['items']
    st = int(c['data'].get('sup_stride', 1))
    pack = None
    for it in plan['items']:
        if it['kind'] == 'heldout' or not gate.get(it['name'], {}).get('use') or (only and it['name'] not in only):
            continue
        if cached(it, c):
            continue
        t = time.time()
        try:
            if it['source'] in ('teacher', 'human0139'):
                s = build_teacher(it, c)
            elif it['source'] == 'ink9um':
                s = build_aligned(it, c)
            elif it['source'] == 'v8pack':
                if pack is None:
                    pd = C.rel(c['data']['v8pack_dir'])
                    pack = (np.load(pd / 'train_images.npy', mmap_mode='r'), np.load(pd / 'train_labels.npy', mmap_mode='r'),
                            np.load(pd / 'train_xyxys.npy'))
                s = build_pack(it, c, *pack)
            else:
                continue
        except FileNotFoundError as e:
            C.log(f"{it['name']}: not built ({e})")
            continue
        s.finish(st)
        save_seg(s, cache_paths(it, c))
        C.log(f"{it['name']} [{it['source']}/{it['kind']}] {s.D}x{s.H}x{s.W}{' tiled' if s.tiles is not None else ''}: "
              f"sup {int(s.sup.sum()):,} ink {int((s.ink & s.sup).sum()):,} ({time.time() - t:.0f} s)")


def cached_bytes(it, c):
    p = cache_paths(it, c)
    return sum(q.stat().st_size for q in (p['vol'], p['tiles'], p['cov'], p['tidx']) if q.exists())


def shift_labels(s, dy, dx, sup_stride=1):
    """Move a dense segment's labels by integer (dy, dx) px, zero-filled, so a label at c lands on the CT feature at
    c + (dy, dx); supervision stays on papyrus (the middle layer > 0); indices rebuilt (2026-10-12: the teacher maps
    sit ~7 native px off their CT, hecate_reinvest.py teacher_reg)."""
    def mv(a):
        a = np.asarray(a)
        out = np.zeros_like(a)
        H, W = a.shape
        ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
        xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
        out[yd, xd] = a[ys, xs]
        return out
    assert s.tiles is None, f'{s.name}: label shifts apply to dense segments only'
    s.ink, s.sup = mv(s.ink), mv(s.sup)
    s.sup = s.sup & (np.asarray(s.vol[s.D // 2]) > 0)
    return s.finish(sup_stride)


def override_labels(s, path):
    """Replace a dense segment's labels with a uint8 probability map of its render canvas (ink24_pairs'
    <id>_hires_teacher.tif: the 2.4 um teacher through the geometric correspondence, Track C 2026-10-13), cut at the
    cache's origin: ink = map >= 128, supervised = papyrus & (map >= 128 | map <= 64). The DRAW pool (sup_idx) stays
    as loaded, so a label arm samples exactly the control's windows. Returns the label stats."""
    import tifffile
    assert s.tiles is None, f'{s.name}: label overrides apply to dense segments only'
    m = tifffile.imread(path)
    y0, x0 = (int(v) for v in getattr(s, 'origin', (0, 0)))
    if m.shape[0] < y0 + s.H or m.shape[1] < x0 + s.W:
        raise ValueError(f'{s.name}: override map {m.shape} does not cover the cached canvas at origin {(y0, x0)} + {(s.H, s.W)}')
    m = np.asarray(m[y0:y0 + s.H, x0:x0 + s.W])
    paper = np.asarray(s.vol[s.D // 2]) > 0
    s.ink = m >= 128
    s.sup = paper & ((m >= 128) | (m <= 64))
    s.ink_idx = np.stack(np.nonzero(s.ink & s.sup), 1).astype(np.int32)
    s.sup_idx_custom = True                                  # the pool is the control's: a pickled copy keeps it
    drawn = float(s.sup[s.sup_idx[:, 0], s.sup_idx[:, 1]].mean()) if len(s.sup_idx) else 0.0
    return dict(sup=int(s.sup.sum()), ink=int((s.ink & s.sup).sum()), draws=int(len(s.sup_idx)), drawn_supervised=drawn)


def load_corpus(c=None, log=True):
    """Every usable, cached segment as Seg (the trainer's input). max_per_source (smoke) limits each source;
    ram_budget_gb (default 120) bounds the resident volumes: the annotated segments (human / ir) load first, the
    teacher-map segments after them in plan order until the budget is reached (the trainer caps their draw share
    anyway); what was left out is logged."""
    c = c or cfg()
    plan, gate = read_plan(c), C.read_json(data_dir(c) / 'gate.json')['items']
    st = int(c['data'].get('sup_stride', 1))
    cap = c['data'].get('max_per_source')
    budget = float(c['data'].get('ram_budget_gb', 120)) * 2**30
    items = [it for it in plan['items'] if it['kind'] != 'heldout' and gate.get(it['name'], {}).get('use') and cached(it, c)]
    items.sort(key=lambda it: 0 if it['kind'] in ('human', 'ir') else 1)        # annotations first, plan order kept
    segs, per, used, skipped = [], {}, 0, []
    # data.label_shift: a JSON {segment name: [dy, dx]} (hecate_reinvest.py label_shifts) applied at load time
    shifts = C.read_json(C.rel(c['data']['label_shift'])) if c['data'].get('label_shift') else {}
    for it in items:
        if cap and per.get(it['source'], 0) >= int(cap):
            continue
        nbytes = cached_bytes(it, c)
        if used + nbytes > budget:
            skipped.append(it['name'])
            continue
        t = time.time()
        segs.append(load_seg(cache_paths(it, c), st, mmap=bool(c['data'].get('mmap', False))))
        if it['name'] in shifts and tuple(shifts[it['name']]) != (0, 0):
            shift_labels(segs[-1], int(shifts[it['name']][0]), int(shifts[it['name']][1]), st)
        used += nbytes
        per[it['source']] = per.get(it['source'], 0) + 1
        if log:
            C.log(f"loaded {it['name']} {segs[-1].D}x{segs[-1].H}x{segs[-1].W} sup {segs[-1].n_sup:,} "
                  f"({nbytes / 2**30:.2f} GB, total {used / 2**30:.1f} GB, {time.time() - t:.0f} s)")
    if skipped and log:
        C.log(f'ram_budget_gb {budget / 2**30:.0f}: {len(skipped)} segments left out: ' + ', '.join(skipped[:12]) +
              (' ...' if len(skipped) > 12 else ''))
    if log and shifts:
        C.log(f"label shifts: {sum(1 for x in segs if x.name in shifts)} segments moved ({c['data']['label_shift']})")
    if log:
        C.log('corpus: ' + ', '.join(f'{k} {v}' for k, v in sorted(per.items())) +
              f"; {used / 2**30:.1f} GB {'memory-mapped' if c['data'].get('mmap') else 'resident'}")
    return segs


def stage_status(c=None):
    c = c or cfg()
    plan, gate = read_plan(c), C.read_json(data_dir(c) / 'gate.json')['items']
    rows = []
    for it in plan['items']:
        g = gate.get(it['name'], {})
        rows.append(dict(name=it['name'], source=it['source'], kind=it['kind'], scroll=it['scroll'], use=g.get('use'),
                         cached=cached(it, c) if it['kind'] != 'heldout' else None,
                         reasons='; '.join(g.get('reasons', []))))
    for r in rows:
        print(f"{r['name']:48s} {r['source']:10s} {r['kind']:8s} {r['scroll']:12s} use {str(r['use']):5s} "
              f"cached {str(r['cached']):5s} {r['reasons']}")
    print(f"{sum(bool(r['use']) for r in rows)} usable, {sum(bool(r['cached']) for r in rows)} cached, {len(rows)} items")


# ------------------------------------------------------------------------------------------------ selftest
def selftest():
    import tempfile
    ok = 0
    # 1: wrap keys across sources
    assert wrap_key('PHerc0139', '20260112000000-w043_2026011217') == 'PHerc0139:w043'
    assert wrap_key('PHerc0139', '0139_w033v5') == 'PHerc0139:w033' and wrap_key('PHerc0139', 'w035') == 'PHerc0139:w035'
    assert wrap_key('PHerc0139', '20260206000001-w047') == 'PHerc0139:w047'
    assert wrap_key('PHerc0814', '20260226000000-46527_2um_try2') == 'PHerc0814:46527'
    assert wrap_key('PHerc0814', '0814_46527n9') == 'PHerc0814:46527'
    assert wrap_key('PHerc0814', '20260226000000-46527') == 'PHerc0814:46527'
    assert wrap_key('PHerc0500P2', '0500P2_front') == wrap_key('PHerc0500P2', '20250628074500-500P2_front')
    assert wrap_key('PHerc0172', '20241030152031') == 'PHerc0172:20241030152031'
    assert wrap_key('PHerc0172', '20250926122938-w082') == 'PHerc0172:20250926122938'
    assert wrap_key('PHerc1667', '1667_20240304144031') == wrap_key('PHerc1667', '20240304144031-w018_20240304144031_flatboi')
    assert wrap_key('PHerc0814', '20250925182632-auto_grown_20250925182632') == 'PHerc0814:20250925182632'
    assert wrap_key('PHerc0814', '20251111146527-auto_grown_x') == 'PHerc0814:20251111146527'      # not '46527'
    ok += 1
    # 2: the README table parser
    line = ('| pherc0139-w016 | PHerc. 0139 | [20250108000004-w029_2025010827 · 2.399 µm](https://vesuvius-challenge-'
            'open-data.s3.amazonaws.com/index.html#PHerc0139/segments/20250108000004-w029_2025010827/surface-volumes/'
            '2.399um-0.22m-78keV-volume-20260102150214.zarr/) |')
    rows = aligned_table(line)
    assert rows == [('pherc0139-w016', 'PHerc0139', '20250108000004-w029_2025010827',
                     'PHerc0139/segments/20250108000004-w029_2025010827/surface-volumes/2.399um-0.22m-78keV-volume-20260102150214.zarr/')], rows
    ok += 1
    # 3: tiled segment from synthetic pack windows reproduces the canvas; dense window padding; labels
    rng = np.random.default_rng(0)
    H, W, D = 300, 420, 24
    canvas = (rng.random((H, W, D)) * 254 + 1).astype(np.uint8)    # papyrus everywhere (no zero voxel)
    lab = np.zeros((H, W), np.uint8)
    lab[100:140, 150:260] = 255
    lab[60:62, 20:25] = 100                                # the anti-aliased band -> ignored
    wins = [(x, y, x + 64, y + 64) for y in range(32, 192, 32) for x in range(64, 320, 32)]
    xyxys = np.array(wins, np.int32)
    images = np.stack([canvas[y1:y2, x1:x2] for x1, y1, x2, y2 in wins])
    labels = np.stack([lab[y1:y2, x1:x2] for x1, y1, x2, y2 in wins])
    it = dict(name='p_toy', obj='Scroll5', scroll='PHerc0172', kind='human', um=7.91, patch_start=0, patch_end=len(wins),
              canvas_shape=[H, W], source='v8pack')
    c = dict(data=dict(keep_layers=21, sup_stride=1, crop_margin=16))       # pack_layers default = [2, 23)
    assert pack_layer_range(c) == (2, 23) and 'pl2-23' in cache_key(it, c) and 'pl' not in cache_key(dict(it, source='teacher'), c)
    s = build_pack(it, c, images, labels, xyxys).finish(1)
    assert s.D == 21 and s.tiles.shape[1:] == (21, TS, TS) and s.origin == (0, 0)
    oy, ox = s.origin
    X, L = s.window(0, 21, 96 - oy, 160 - ox, 128)
    ref = np.moveaxis(canvas[96:224, 160:288, 2:23], -1, 0)
    assert np.array_equal(X, ref)
    assert np.array_equal(X[10], canvas[96:224, 160:288, 12])              # the kept centre IS the label plane
    # the ink block covers window rows 4..43 and cols 0..99; everything else in the window is labelled not-ink
    assert (L[4:44, :100] == 1).all() and (L[4:44, 100:] == 0).all() and (L[44:] == 0).all() and (L[:4] == 0).all()
    X2, L2 = s.window(2, 17, -40 - oy, 600 - ox, 128)      # partly outside the canvas: zeros / -1 there
    assert (X2[:, :40] == 0).all() and (L2[:40] == -1).all()
    assert s.n_sup == int(s.sup.sum()) and len(s.ink_idx) == int((s.ink & s.sup).sum()) and len(s.ink_idx) > 0
    assert not s.sup[60 - oy:62 - oy, 20 - ox:25 - ox].any()         # the band is not supervised
    ok += 1
    # 4: dense segment windows, slimming and the cache round trip (dense and tiled), sup_stride
    d = Seg()
    d.name, d.obj, d.scroll, d.kind, d.um = 'dense_toy', '0139', 'PHerc0139', 'teacher', 9.362
    d.vol = (rng.random((21, 150, 170)) * 255).astype(np.uint8)
    d.D = 21
    d.ink = np.zeros((150, 170), bool)
    d.ink[50:70, 40:90] = True
    d.sup = np.ones((150, 170), bool)
    d.H, d.W = 150, 170
    d.finish(1)
    X, L = d.window(2, 17, 40, 30, 64)
    assert np.array_equal(X, d.vol[2:19, 40:104, 30:94]) and (L[10:30, 10:60] == 1).all() and (L == 0).any()
    with tempfile.TemporaryDirectory() as td:
        pth = {k: Path(td) / f'x.{k}.npy' for k in ('vol', 'tiles', 'tidx', 'cov')}
        pth['lab'] = Path(td) / 'x.lab.npz'
        save_seg(d, pth)
        d2 = load_seg(pth, sup_stride=8)
        assert np.array_equal(d2.vol, d.vol) and np.array_equal(d2.ink, d.ink) and d2.n_sup == d.n_sup
        assert len(d2.sup_idx) <= d.n_sup // 8 + 1 and d2.kind == 'teacher' and d2.um == 9.362
        pt = {k: Path(td) / f't.{k}.npy' for k in ('vol', 'tiles', 'tidx', 'cov')}
        pt['lab'] = Path(td) / 't.lab.npz'
        save_seg(s, pt)
        s2 = load_seg(pt, 1)
        Xa, La = s.window(0, 21, 96, 160, 128)
        Xb, Lb = s2.window(0, 21, 96, 160, 128)
        assert np.array_equal(Xa, Xb) and np.array_equal(La, Lb) and s2.tiles.shape == s.tiles.shape
        # the lazy corpus (2026-10-12): memory-mapped layers give the same windows, dense and tiled
        d3, s3 = load_seg(pth, sup_stride=8, mmap=True), load_seg(pt, 1, mmap=True)
        assert isinstance(d3.vol, np.memmap) and isinstance(s3.tiles, np.memmap)
        assert np.array_equal(d3.window(2, 17, 40, 30, 64)[0], X)
        Xc, Lc = s3.window(0, 21, 96, 160, 128)
        assert np.array_equal(Xc, Xa) and np.array_equal(Lc, La)
        del d3, s3, d2, s2                                    # release the mapped files before the folder goes
    ok += 1
    # 5: the pooled stack rule: 109 -> 27 pooled -> the central 21; plane 10 = source slices 52-55
    z = np.zeros((109, 20, 30), np.uint8)
    for k in range(109):
        z[k] = k
    ps = pooled_stack(z, (0, 0, 20, 30))
    assert ps.shape == (21, 20, 30) and int(ps[10, 0, 0]) == 54 and int(ps[0, 0, 0]) == 14 and int(ps[20, 0, 0]) == 94
    ok += 1
    # 5b: the selective chunk set (2026-10-12): k = 0 is the whole span; k = 2 keeps the chunks within 2 (8-connected)
    # of a labelled chunk, never one outside the span
    m = np.zeros((1000, 1000), bool)
    m[300, 300] = True
    assert len(chunk_set(m, (100, 100), 0, (0, 9, 0, 9))) == 100
    sel = chunk_set(m, (100, 100), 2, (0, 9, 0, 9))
    assert sorted(sel) == [(cy, cx) for cy in range(1, 6) for cx in range(1, 6)], sel
    assert all(0 <= cy <= 4 for cy, _ in chunk_set(m, (100, 100), 2, (0, 4, 0, 9)))
    ok += 1
    # 6: gate logic on a toy plan (held out, claim scroll, twin)
    held = {'PHerc0814:46527': 'suite test 0814h', 'PHerc0139:w047': 'suite test 113keV'}
    items = [dict(name='t_w047', kind='teacher', wrap='PHerc0139:w047', scroll='PHerc0139', source='teacher'),
             dict(name='t_w033', kind='teacher', wrap='PHerc0139:w033', scroll='PHerc0139', source='teacher'),
             dict(name='p_w033', kind='human', wrap='PHerc0139:w033', scroll='PHerc0139', source='v8pack'),
             dict(name='p_46527', kind='human', wrap='PHerc0814:46527', scroll='PHerc0814', source='v8pack'),
             dict(name='t_w025', kind='teacher', wrap='PHerc0139:w025', scroll='PHerc0139', source='teacher'),
             dict(name='x_1447', kind='heldout', wrap='PHerc1447:w058', scroll='PHerc1447', source='pherc1447')]
    annotated = {i['wrap'] for i in items if i['kind'] in ('human', 'ir')}
    use = {}
    for i in items:
        r = []
        if i['kind'] == 'heldout' or i['wrap'] in held:
            r.append('held')
        if i['scroll'] in CLAIM_SCROLLS:
            r.append('claim')
        if i['kind'] == 'teacher' and i['wrap'] in annotated:
            r.append('twin')
        use[i['name']] = not r
    assert use == {'t_w047': False, 't_w033': False, 'p_w033': True, 'p_46527': False, 't_w025': True, 'x_1447': False}, use
    ok += 1
    # group 10 (2026-10-12): shift_labels moves a label at c to c + (dy, dx), keeps supervision on papyrus
    sg = Seg()
    sg.name, sg.D = 'shift_toy', 5
    sg.vol = np.ones((5, 20, 30), np.uint8)
    sg.vol[2, 5, 1] = 0
    sg.ink, sg.sup = np.zeros((20, 30), bool), np.zeros((20, 30), bool)
    sg.ink[10, 15] = sg.sup[10, 15] = sg.sup[12, 3] = True
    shift_labels(sg, -7, -2)
    assert sg.ink[3, 13] and sg.ink.sum() == 1 and not sg.sup[5, 1] and sg.n_sup == 1 and len(sg.ink_idx) == 1
    shift_labels(sg, 7, 2)
    assert sg.ink[10, 15] and sg.n_sup == 1
    ok += 1
    # group 11 (2026-10-12): data.cache_dirs -- an item cached only in a read-only corpus this one extends is read
    # there; an item cached in the own seg_cache wins; an item cached nowhere builds into the own seg_cache
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import selftest_scratch as SS
    with SS.scratch('inkcx_data_cache_dirs') as root:
        own, old = root / 'v2', root / 'v1'
        cc = dict(experiment=str(own), data=dict(keep_layers=21, sup_stride=8, cache_dirs=[str(old / 'seg_cache')]))
        a, b, n = dict(name='t_a', source='teacher'), dict(name='t_b', source='teacher'), dict(name='q_n', source='paired')
        for it, d in ((a, old), (b, old), (b, own)):
            (d / 'seg_cache').mkdir(parents=True, exist_ok=True)
            (d / 'seg_cache' / f'{cache_key(it, cc)}.lab.npz').write_bytes(b'x')
        assert cache_paths(a, cc)['lab'].parent == old / 'seg_cache'
        assert cache_paths(b, cc)['lab'].parent == own / 'seg_cache'
        assert cache_paths(n, cc)['lab'].parent == own / 'seg_cache'
        assert cache_paths(a, dict(cc, data=dict(keep_layers=21, sup_stride=8)))['lab'].parent == own / 'seg_cache'
    ok += 1
    # group 13 (2026-10-14): a memory-mapped segment pickles without its layers and reopens them (spawn workers);
    # an in-RAM segment pickles whole
    import pickle
    with SS.scratch('inkcx_data_pickle') as root:
        big = np.arange(21 * 300 * 400, dtype=np.uint8).reshape(21, 300, 400)
        np.save(root / 'v.npy', big)
        m = Seg()
        m.name, m.obj, m.scroll, m.kind, m.um, m.D, m.H, m.W = 'm', 'x', 'PHerc0139', 'teacher', 9.362, 21, 300, 400
        m.vol = np.load(root / 'v.npy', mmap_mode='r')
        m.vol_path = str(root / 'v.npy')
        m.ink = np.zeros((300, 400), bool)
        m.sup = np.ones((300, 400), bool)
        m.finish(1)
        assert m.__getstate__()['vol'] is None                      # the layers stay out of the pickle
        m.ink[50:60, 50:60] = True
        m.finish(8)
        blob = pickle.dumps(m)
        assert len(blob) < 60_000, len(blob)                        # labels as bits (30 KB), no index arrays
        m2 = pickle.loads(blob)
        assert isinstance(m2.vol, np.memmap) and np.array_equal(m2.vol[7, 10:12, 20:24], big[7, 10:12, 20:24])
        assert np.array_equal(m2.sup_idx, m.sup_idx) and np.array_equal(m2.ink_idx, m.ink_idx) and m2.n_sup == m.n_sup
        assert m2.ink.dtype == bool and np.array_equal(m2.ink, m.ink) and m2.sup_stride == 8
        X, L = m2.window(5, 3, 100, 100, 64)
        assert np.array_equal(X, big[5:8, 100:164, 100:164]) and (L[:10, :10] == 0).all() and (L[:, 0] == 0).all()
        # a fixed draw pool (override_labels) travels as it is, with its weight
        m.sup_idx = m.sup_idx[:7].copy()
        m.n_sup = 123456
        m.sup_idx_custom = True
        m3 = pickle.loads(pickle.dumps(m))
        assert np.array_equal(m3.sup_idx, m.sup_idx) and m3.n_sup == 123456 and np.array_equal(m3.ink_idx, m.ink_idx)
        r = Seg()
        r.name, r.obj, r.scroll, r.kind, r.um, r.D, r.H, r.W = 'r', 'x', 'PHerc0139', 'teacher', 9.362, 2, 8, 8
        r.vol = np.ones((2, 8, 8), np.uint8)
        r.ink, r.sup = np.zeros((8, 8), bool), np.ones((8, 8), bool)
        r.finish(1)
        assert np.array_equal(pickle.loads(pickle.dumps(r)).vol, r.vol)
    ok += 1
    # group 12 (2026-10-13, Track C): override_labels swaps a dense segment's labels for a canvas map cut at the
    # cache's origin, keeps the draw pool, and refuses a map that does not cover the cached canvas
    import tifffile
    with SS.scratch('inkcx_data_override') as root:
        o = Seg()
        o.name, o.obj, o.scroll, o.kind, o.um = 'o', 'x', 'PHerc0139', 'teacher', 9.362
        o.D, o.H, o.W = 3, 40, 50
        o.vol = np.full((3, 40, 50), 100, np.uint8)
        o.vol[1, :, 45:] = 0                                            # no papyrus in the last columns
        o.ink = np.zeros((40, 50), bool)
        o.sup = np.ones((40, 50), bool)
        o.origin = (10, 20)
        o.finish(1)
        draws = o.sup_idx.copy()
        full = np.full((60, 80), 96, np.uint8)                          # the corridor: neither class
        full[10:50, 20:45] = 255                                        # ink over the whole cached canvas's left part
        full[10:30, 20:70] = 0                                          # not-ink in the top rows
        tifffile.imwrite(root / 'm.tif', full)
        st = override_labels(o, root / 'm.tif')
        assert o.ink[25, 10] and not o.ink[5, 10] and not o.ink[25, 30] and o.sup[25, 10] and o.sup[5, 30]
        assert not o.sup[25, 30] and not o.sup[5, 48]                   # corridor; no papyrus
        assert np.array_equal(o.sup_idx, draws) and st['draws'] == 2000 and st['drawn_supervised'] < 1.0
        tifffile.imwrite(root / 'small.tif', full[:40])
        try:
            override_labels(o, root / 'small.tif')
            raise AssertionError('an undersized map was accepted')
        except ValueError:
            pass
    ok += 1
    print(f'inkcx_data selftest: {ok} groups passed')


def main():
    a = sys.argv[1:]
    if not a or a[0] == 'selftest':
        return selftest()
    stages = a[0].split(',') if a[0] != 'all' else ['plan', 'fetch', 'gate', 'labels']
    only = set(a[1:]) or None
    c = cfg()
    for st in stages:
        if st == 'public':
            stage_public(c)
        elif st == 'plan':
            stage_plan(c)
        elif st == 'fetch':
            stage_fetch(c, only)
        elif st == 'gate':
            stage_gate(c)
        elif st == 'labels':
            stage_labels(c, only)
        elif st == 'status':
            stage_status(c)
        elif st == 'verify':
            verify_pack(c)
        else:
            raise SystemExit(__doc__)


if __name__ == '__main__':
    main()
