"""Build the paired fine-to-coarse label corpus used by the ScrollFiesta ink reader.

Corpus v1 (output/ink-training/corpus_v1/stage: the inkcx revival corpus) + the PAIRED coarse segments it lacks:
public segments with a team ink map computed on a fine (2.2-2.4 um) render AND a coarse (7.5-10 um) render of the same
surface (models/main_p30m/training/paired_segments_20261012.json, from the scrollprize data browser index). Each becomes a
teacher segment the way reader-v2 built its own: the team map resized onto the coarse render's canvas (INTER_AREA,
inkch_eval.map_on_canvas), ink >= 128, supervised = >= 128 or <= 64 on papyrus (the middle layer > 0), the central
21 layers, cropped to the supervised bbox + margin, cached in v1's format (inkcx_data.save_seg). Labels are stored
UNshifted; every segment's CT-measured fine->coarse offset (hecate_reinvest.teacher_offset: the fine render's level 2
against the coarse render, NCC of high-passed central slabs) goes into label_shifts_v2.json next to v1's teacher
shifts and is applied at load, like v1's. v1's caches are read in place (data.cache_dirs).

Gate (inkcx_data's rules, the paired items only; v1's verdicts are copied): held-out wraps (the suite, the blind
checks, sf21C, PHerc1447), claim scrolls, twins (a wrap with annotations), and the 3-D overlap test against every
held-out test of the scroll (tifxyz; untestable on a scroll with tests = dropped). Wraps already in v1 never enter.

    python scripts/ink/inkcx_paired.py plan|gate|fetch|register|build|shifts|status|make|all [name...] [--config C]
    python scripts/ink/inkcx_paired.py selftest
Default config: models/main_p30m/training/corpus_v2.json. Network stages (plan, gate, fetch, register) run on the worker.
Analysis / ML data (user 2026-09-29: Python for the ML side); nothing here is a deliverable.
"""
from __future__ import annotations

import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (HERE, ROOT / 'scripts'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import inkcx_data as DATA  # noqa: E402
import inkdn_common as C  # noqa: E402

CONFIG = ROOT / 'models' / 'main_p30m' / 'training' / 'corpus_v2.json'
FINE_MAX_UM, COARSE_MIN_UM, COARSE_MAX_UM = 3.0, 7.5, 10.0
NCC_OK = 0.3                    # a registration below this falls back to its scroll's median (hecate_reinvest's rule)


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def cfg(path=None):
    return C.read_json(Path(path) if path else CONFIG)


def um_of(name):
    m = re.match(r'([0-9.]+)um-', name.split('/')[-1])
    return float(m.group(1)) if m else None


def coarse_render(renders):
    """The coarse render among a segment's surface volumes (7.5-10 um); the finest of them if several."""
    cs = [r for r in renders if um_of(r) and COARSE_MIN_UM < um_of(r) < COARSE_MAX_UM]
    return sorted(cs, key=um_of)[0] if cs else None


def domain_of(it):
    """3e's audit domains: B = pooled 2.4 um (ink9um), else by the native voxel size: A >= 8.5 um, C below."""
    if it.get('source') == 'ink9um':
        return 'B'
    return 'A' if float(it.get('um') or 0) >= 8.5 else 'C'


def fine_volume_id(map_key):
    """'...-2.215um-0.4m-111keV-volume-20250526151718-...' -> '2.215um-0.4m-111keV-volume-20250526151718'."""
    m = re.search(r'-([0-9.]+um-[0-9.]+m-[0-9]+keV-volume-[0-9]+)-', map_key.split('/')[-1])
    return m.group(1) if m else None


def pick_map(files, renders):
    """The team map: a .tif under ink-detection/ computed on one of the segment's FINE renders, 'new_canon' first,
    then the largest (the full map, not a preview). files: [(key, size)]."""
    fine_ids = {r[:-5] if r.endswith('.zarr') else r for r in renders if um_of(r) and um_of(r) < FINE_MAX_UM}
    cand = [(k, s) for k, s in files if k.endswith('.tif') and fine_volume_id(k) in fine_ids]
    if not cand:
        return None
    return sorted(cand, key=lambda ks: ('new_canon' not in ks[0], -ks[1]))[0][0]


def item_of(x, map_key):
    """A paired plan item from a paired.json entry and its chosen map key."""
    scroll = x['scroll']
    seg = x['segment'].split('/')[-1]
    obj = scroll.replace('PHerc', '')
    coarse = coarse_render(x['renders'])
    fid = fine_volume_id(map_key)
    return dict(name=f'q_{obj}_{seg[:40]}', source='paired', kind='teacher', scroll=scroll, obj=obj,
                um=um_of(coarse), public_id=seg, wrap=DATA.wrap_key(scroll, seg),
                sv=f"{x['segment']}/surface-volumes/{coarse}", fine_sv=f"{x['segment']}/surface-volumes/{fid}.zarr",
                map=map_key, domain='A' if um_of(coarse) >= 8.5 else 'C')


def data_dir(c):
    return DATA.data_dir(c)


def fetch_dir(c):
    return C.rel(c['data']['fetch_dir'])


def item_dir(it, c):
    return fetch_dir(c) / it['obj'] / it['public_id'][:60]


# ------------------------------------------------------------------------------------------------------ plan
def stage_plan(c):
    from team_ink_inventory import ls
    v1 = C.read_json(C.rel(c['data']['v1']) / 'plan.json')
    items = [dict(it, domain=it.get('domain') or domain_of(it)) for it in v1['items']]
    have = {it['wrap'] for it in v1['items']}
    paired = [x for x in C.read_json(C.rel(c['data']['paired_json'])) if x.get('paired')]
    todo = [x for x in paired if DATA.wrap_key(x['scroll'], x['segment'].split('/')[-1]) not in have]
    log(f'plan: {len(paired)} paired public segments, {len(paired) - len(todo)} already in v1 by wrap, '
        f'{len(todo)} to add')

    def one(x):
        try:
            _, files = ls(x['segment'] + '/ink-detection/', delimiter=False)
        except Exception as e:                       # noqa: BLE001
            return x, None, f'listing failed: {e}'
        mk = pick_map(files, x['renders'])
        return x, mk, None if mk else 'no team map on a fine render'
    new, skipped = [], []
    with ThreadPoolExecutor(8) as ex:
        for x, mk, err in ex.map(one, todo):
            if err or not coarse_render(x['renders']):
                skipped.append((x['segment'], err or 'no coarse render'))
                continue
            new.append(item_of(x, mk))
    names = [it['name'] for it in items + new]
    assert len(names) == len(set(names)), 'duplicate item names'
    plan = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), v1=c['data']['v1'],
                held_out=DATA.held_out_keys(c), claim_scrolls=list(DATA.CLAIM_SCROLLS), items=items + new,
                skipped=skipped)
    data_dir(c).mkdir(parents=True, exist_ok=True)
    C.write_json(data_dir(c) / 'plan.json', plan)
    by = {}
    for it in new:
        by[it['scroll']] = by.get(it['scroll'], 0) + 1
    log(f'plan: +{len(new)} paired ({by}); {len(skipped)} skipped -> {data_dir(c) / "plan.json"}')
    return plan


# ------------------------------------------------------------------------------------------------------ gate
def gate_reasons(it, held, annotated, exclude_scrolls=()):
    r = []
    if it['kind'] == 'heldout' or it['wrap'] in held:
        r.append('held out: ' + held.get(it['wrap'], 'test segment'))
    if it['scroll'] in DATA.CLAIM_SCROLLS:
        r.append(f"claim scroll {it['scroll']}")
    if it['scroll'] in exclude_scrolls:
        r.append(f"evaluation scroll {it['scroll']} (data.exclude_scrolls)")
    if it['kind'] == 'teacher' and it['wrap'] in annotated:
        r.append('twin: the wrap has annotations')
    return r


def tests_by_scroll(held):
    out = {}
    for k, note in held.items():
        scroll, seg = k.split(':', 1)
        if note.startswith('suite test'):
            out.setdefault(scroll, []).append(seg)
    return out


def overlap_verdict(res, thr3):
    """(use, reason, w3, w10) from overlap_with_tests' {test: {within3, within10} | None}."""
    vals = [r for r in res.values() if r]
    if not vals:
        return False, '3-D overlap untestable (no public geometry) on a scroll with tests', None, None
    w3, w10 = max(r['within3'] for r in vals), max(r['within10'] for r in vals)
    if w3 > thr3:
        return False, f'same papyrus as a test: within3 {w3:.3f} > {thr3}', w3, w10
    return True, None, w3, w10


def stage_gate(c, overlap_fn=None):
    plan = C.read_json(data_dir(c) / 'plan.json')
    v1_gate = C.read_json(C.rel(c['data']['v1']) / 'gate.json')['items']
    held = plan['held_out']
    annotated = {it['wrap'] for it in plan['items'] if it['kind'] in ('human', 'ir')}
    thr3 = float(c['data'].get('overlap_drop_within3', 0.05))
    tests = tests_by_scroll(held)
    overlap_fn = overlap_fn or (lambda it, ts: DATA.overlap_with_tests(it, ts, c))
    gate = {}
    for it in plan['items']:
        if it['source'] != 'paired':
            gate[it['name']] = v1_gate[it['name']]
            continue
        r = gate_reasons(it, held, annotated, tuple(c['data'].get('exclude_scrolls') or ()))
        g = dict(use=not r, reasons=r, wrap=it['wrap'], kind=it['kind'], source=it['source'], scroll=it['scroll'],
                 domain=it['domain'])
        if g['use'] and it['scroll'] in tests:
            res = overlap_fn(it, tests[it['scroll']])
            use, why, w3, w10 = overlap_verdict(res, thr3)
            g.update(overlap=res, within3_max=w3, within10_max=w10)
            if not use:
                g['use'] = False
                g['reasons'].append(why)
        gate[it['name']] = g
        log(f"gate {it['name']}: {'use' if g['use'] else 'DROP (' + '; '.join(g['reasons']) + ')'}")
    C.write_json(data_dir(c) / 'gate.json', dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                                                 plan_sha=DATA.sha_of(data_dir(c) / 'plan.json'), items=gate))
    q = [n for n, g in gate.items() if g['source'] == 'paired']
    log(f'gate: {sum(gate[n]["use"] for n in q)} of {len(q)} paired segments usable')
    return gate


def gated_paired(c, names=None):
    plan = C.read_json(data_dir(c) / 'plan.json')
    gate = C.read_json(data_dir(c) / 'gate.json')['items']
    its = [it for it in plan['items'] if it['source'] == 'paired' and gate.get(it['name'], {}).get('use')]
    return [it for it in its if not names or it['name'] in names]


# ----------------------------------------------------------------------------------------------------- fetch
def central_range(D, keep):
    a = D // 2 - keep // 2 if D > keep else 0
    return a, min(D, a + keep)


def stage_fetch(c, names=None):
    """Per gated paired segment: the team map and every stored level-0 chunk of the coarse render that intersects
    the central keep layers (its .zarray kept: a local zarr reads absent chunks as the fill value)."""
    import inkch_fetch as IF
    from team_ink_inventory import download, ls
    keep = int(c['data'].get('keep_layers', DATA.KEEP))
    for it in gated_paired(c, names):
        d = item_dir(it, c)
        done = d / 'fetched.json'
        if done.exists():
            continue
        t = time.time()
        download(it['map'], d / 'map.tif')
        za = d / 'sv.zarr' / '0' / '.zarray'
        download(it['sv'] + '/0/.zarray', za)
        meta = json.loads(za.read_text())
        D, cz = int(meta['shape'][0]), int(meta['chunks'][0])
        a, b = central_range(D, keep)
        zcs = set(range(a // cz, (b - 1) // cz + 1))
        _, files = ls(it['sv'] + '/0/', delimiter=False)
        pre = it['sv'] + '/0/'
        jobs = []
        for k, s in files:
            rel_k = k[len(pre):]
            if rel_k.startswith('.') or int(rel_k.split('/')[0]) not in zcs:
                continue
            jobs.append((k, d / 'sv.zarr' / '0' / rel_k, s))
        with ThreadPoolExecutor(int(c['data'].get('threads', 16))) as ex:
            list(ex.map(lambda j: IF.chunk_download(*j), jobs))
        missing = [p for _, p, s in jobs if not (p.exists() and p.stat().st_size == s)]
        rec = dict(name=it['name'], chunks=len(jobs), bytes=sum(s for _, _, s in jobs), missing=len(missing),
                   shape=meta['shape'], chunk_shape=meta['chunks'], seconds=round(time.time() - t, 1))
        if not missing:
            C.write_json(done, rec)
        log(f"fetch {it['name']}: {rec['chunks']} chunks {rec['bytes'] / 1e9:.2f} GB + map, missing {rec['missing']}, "
            f"{rec['seconds']} s ({rec['bytes'] / 1e6 / max(rec['seconds'], 1):.1f} MB/s)")


def open_local(it, c):
    import zarr
    return zarr.open(str(item_dir(it, c) / 'sv.zarr' / '0'), mode='r')


def map_on_canvas(it, c, shape):
    """The team map resized onto the coarse canvas exactly as reader-v2 (inkch_eval.map_on_canvas: INTER_AREA)."""
    import tifffile
    import inkch_eval as EV
    cache = item_dir(it, c) / 'map_on_canvas.npy'
    if cache.exists():
        return np.load(cache)
    m = tifffile.imread(str(item_dir(it, c) / 'map.tif'))
    if m.ndim == 3:
        m = m[..., 0]
    if m.shape != tuple(shape):
        m = EV.resize_area(m, shape)
    m = np.asarray(m).astype(np.uint8)
    np.save(cache, m)
    return m


# -------------------------------------------------------------------------------------------------- register
def stage_register(c, names=None):
    """The fine->coarse canvas offset per segment (hecate_reinvest.teacher_offset on the local coarse render;
    fallback sample points when the centre is empty) -> <data>/registration_v2.json, in coarse px."""
    import hecate_reinvest as HR
    out_p = data_dir(c) / 'registration_v2.json'
    res = C.read_json(out_p) if out_p.exists() else {}
    scratch = fetch_dir(c) / '_teacher_reg'
    for it in gated_paired(c, names):
        if it['name'] in res or not (item_dir(it, c) / 'fetched.json').exists():
            continue
        ch = dict(map=it['map'], sv=it['sv'], object=it['obj'], segment=it['public_id'])
        zl = open_local(it, c)
        t = time.time()
        r = HR.teacher_offset(ch, scratch, zl=zl)
        if 'error' in r and r['error'] == 'region mostly empty':
            for fy, fx in ((0.35, 0.4), (0.65, 0.6), (0.3, 0.7), (0.7, 0.3)):
                r = HR.teacher_offset(ch, scratch, fy=fy, fx=fx, zl=zl)
                if 'error' not in r:
                    break
        r.update(scroll=it['scroll'], segment=it['public_id'])
        res[it['name']] = r
        C.write_json(out_p, res)
        log(f"register {it['name']}: " + (r['error'] if 'error' in r else
            f"({r['dy']:+.1f}, {r['dx']:+.1f}) coarse px, ncc {r['ncc0']:.3f} -> {r['ncc']:.3f}") +
            f' ({time.time() - t:.0f} s)')


# ----------------------------------------------------------------------------------------------------- build
def build_paired(it, c, zl=None, m=None):
    """The cached Seg of a paired segment: central keep layers, team-map labels on papyrus, cropped."""
    keep = int(c['data'].get('keep_layers', DATA.KEEP))
    zl = zl if zl is not None else open_local(it, c)
    D, H, W = zl.shape
    a, b = central_range(D, keep)
    vol = np.asarray(zl[a:b])
    m = m if m is not None else map_on_canvas(it, c, (H, W))
    s = DATA.Seg()
    s.name, s.obj, s.scroll, s.kind, s.um = it['name'], it['obj'], it['scroll'], it['kind'], float(it['um'])
    s.vol, s.D = vol, vol.shape[0]
    s.ink = m >= 128
    s.sup = ((m >= 128) | (m <= 64)) & (vol[s.D // 2] > 0)
    s.H, s.W = s.ink.shape
    bb = DATA.bbox_of(s.sup, int(c['data'].get('crop_margin', 256)), s.ink.shape)
    if bb is None:
        raise RuntimeError(f"{it['name']}: no supervised pixel")
    return DATA.crop_to(s, bb)


def stage_build(c, names=None):
    for it in gated_paired(c, names):
        if DATA.cached(it, c) or not (item_dir(it, c) / 'fetched.json').exists():
            continue
        t = time.time()
        s = build_paired(it, c)
        paths = DATA.cache_paths(it, c)
        paths['lab'].parent.mkdir(parents=True, exist_ok=True)
        DATA.save_seg(s, paths)
        log(f"build {it['name']}: {s.D}x{s.H}x{s.W}, sup {int(s.sup.sum()):,} px, ink {int(s.ink.sum()):,} px "
            f"({time.time() - t:.0f} s)")


# ---------------------------------------------------------------------------------------------------- shifts
def merged_shifts(v1_shifts, reg, items):
    """label_shifts for corpus v2: v1's teacher shifts as they are + every paired segment's registration, rounded
    (ncc < NCC_OK or an error: the median of its scroll's good registrations, else of its scroll's v1 shifts)."""
    out = dict(v1_shifts)
    good = {}
    for r in reg.values():
        if 'error' not in r and r['ncc'] >= NCC_OK:
            good.setdefault(r['scroll'], []).append((r['dy'], r['dx']))
    v1_by = {}
    for n, v in v1_shifts.items():
        sc = 'PHerc' + n.split('_')[1]
        v1_by.setdefault(sc, []).append(tuple(v))
    for it in items:
        r = reg.get(it['name'])
        if r and 'error' not in r and r['ncc'] >= NCC_OK:
            dy, dx = r['dy'], r['dx']
        else:
            pool = good.get(it['scroll']) or v1_by.get(it['scroll'])
            if not pool:
                continue                                   # no estimate at all: the segment stays unshifted
            dy, dx = float(np.median([p[0] for p in pool])), float(np.median([p[1] for p in pool]))
        out[it['name']] = [int(round(dy)), int(round(dx))]
    return out


def stage_shifts(c):
    v1_shifts = C.read_json(C.rel(c['data']['v1']) / 'label_shifts_v2.json')
    reg_p = data_dir(c) / 'registration_v2.json'
    reg = C.read_json(reg_p) if reg_p.exists() else {}
    items = [it for it in gated_paired(c) if DATA.cached(it, c)]
    out = merged_shifts(v1_shifts, reg, items)
    C.write_json(data_dir(c) / 'label_shifts_v2.json', out)
    log(f'shifts: {len(v1_shifts)} from v1 + {len(out) - len(v1_shifts)} paired -> {data_dir(c) / "label_shifts_v2.json"}')
    return out


def stage_status(c):
    its = gated_paired(c)
    reg_p = data_dir(c) / 'registration_v2.json'
    reg = C.read_json(reg_p) if reg_p.exists() else {}
    n_f = sum((item_dir(it, c) / 'fetched.json').exists() for it in its)
    n_r = sum(it['name'] in reg for it in its)
    n_b = sum(DATA.cached(it, c) for it in its)
    log(f'status: {len(its)} gated paired; fetched {n_f}, registered {n_r}, built {n_b}')


# -------------------------------------------------------------------------------------------------- selftest
def selftest():
    import selftest_scratch as SS
    import tifffile
    ok = 0
    # 1: render / map choice, item fields, domains
    renders = ['2.215um-0.4m-111keV-volume-20250526151718.zarr', '4.317um-1.2m-111keV-volume-20250528085330.zarr',
               '9.362um-1.2m-113keV-volume-20250820143440.zarr']
    assert coarse_render(renders) == '9.362um-1.2m-113keV-volume-20250820143440.zarr'
    assert coarse_render(renders[:2]) is None
    seg = 'PHerc0500P2/segments/20250911000000--1'
    mk = f'{seg}/ink-detection/PHerc0500P2-20250911000000-2.215um-0.4m-111keV-volume-20250526151718-20260417190342-new_canon_x.tif'
    files = [(mk, 21_000_000), (mk.replace('.tif', '_small.tif'), 290_000),
             (f'{seg}/ink-detection/PHerc0500P2-x-9.362um-1.2m-113keV-volume-20250820143440-1-old.tif', 99_000_000)]
    assert pick_map(files, renders) == mk                 # fine-render map, new_canon, the full one
    assert pick_map(files[2:], renders) is None           # a map on the coarse render is no teacher
    it = item_of(dict(scroll='PHerc0500P2', segment=seg, renders=renders), mk)
    assert it['name'] == 'q_0500P2_20250911000000--1' and it['um'] == 9.362 and it['domain'] == 'A'
    assert it['fine_sv'] == f'{seg}/surface-volumes/2.215um-0.4m-111keV-volume-20250526151718.zarr'
    assert domain_of(dict(source='ink9um', um=9.6)) == 'B' and domain_of(dict(source='v8pack', um=7.91)) == 'C'
    ok += 1
    # 2: gate rules and the overlap verdict (the overlap test itself is injected)
    held = {'PHerc0500P2:20250825181859': 'suite test 0500P2h', 'PHerc0139:w047': 'suite test 113keV'}
    mk_it = lambda n, sc, w, k='teacher': dict(name=n, scroll=sc, wrap=w, kind=k, source='paired', domain='A')
    assert gate_reasons(mk_it('a', 'PHerc0500P2', 'PHerc0500P2:20250825181859'), held, set())[0].startswith('held out')
    assert gate_reasons(mk_it('b', 'PHerc0343', 'PHerc0343:x'), held, set()) == ['claim scroll PHerc0343']
    assert gate_reasons(mk_it('c', 'PHerc0139', 'PHerc0139:w033'), held, {'PHerc0139:w033'})[0].startswith('twin')
    assert gate_reasons(mk_it('d', 'PHerc0139', 'PHerc0139:w099'), held, set()) == []
    assert gate_reasons(mk_it('e', 'PHerc0841', 'PHerc0841:x'), held, set(), ('PHerc0841',))[0].startswith('evaluation')
    assert tests_by_scroll(held) == {'PHerc0500P2': ['20250825181859'], 'PHerc0139': ['w047']}
    assert overlap_verdict({'t': dict(within3=0.2, within10=0.5)}, 0.05)[0] is False
    assert overlap_verdict({'t': dict(within3=0.01, within10=0.3)}, 0.05)[:2] == (True, None)
    assert overlap_verdict({'t': None}, 0.05)[0] is False                    # untestable = dropped
    ok += 1
    # 3: build from a local uncompressed zarr + a 4x-finer map: labels, papyrus, central layers, crop, cache round trip
    with SS.scratch('inkcx_paired') as root:
        c = dict(experiment=str(root / 'v2'), data=dict(keep_layers=21, sup_stride=8, crop_margin=16,
                                                       fetch_dir=str(root / 'paired')))
        it = dict(name='q_0500P2_toy', source='paired', kind='teacher', scroll='PHerc0500P2', obj='0500P2', um=9.362,
                  public_id='toy', wrap='PHerc0500P2:toy', domain='A')
        D, H, W = 28, 200, 260
        z = np.zeros((D, H, W), np.uint8)
        for k in range(D):
            z[k] = k + 10
        z[:, :, :40] = 0                                   # no papyrus on the left
        d0 = item_dir(it, c) / 'sv.zarr' / '0'
        d0.mkdir(parents=True)
        (d0 / '.zarray').write_text(json.dumps(dict(zarr_format=2, shape=[D, H, W], chunks=[D, 128, 128], dtype='|u1',
                                                    compressor=None, fill_value=0, order='C', filters=None,
                                                    dimension_separator='/')))
        for a in range(0, H, 128):
            for b in range(0, W, 128):
                blk = np.zeros((D, 128, 128), np.uint8)
                part = z[:, a:a + 128, b:b + 128]
                blk[:, :part.shape[1], :part.shape[2]] = part
                (d0 / '0' / str(a // 128)).mkdir(parents=True, exist_ok=True)
                (d0 / '0' / str(a // 128) / str(b // 128)).write_bytes(blk.tobytes())
        fine = np.full((H * 4, W * 4), 30, np.uint8)       # not ink
        fine[200:400, 400:800] = 250                       # ink at coarse rows 50-99, cols 100-199
        fine[600:640, 600:640] = 100                       # the ambiguous band: unsupervised
        tifffile.imwrite(str(item_dir(it, c) / 'map.tif'), fine)
        m = map_on_canvas(it, c, (H, W))
        assert m.shape == (H, W) and m[70, 150] >= 128 and m[10, 150] <= 64 and 64 < m[155, 155] < 128
        s = build_paired(it, c)
        assert s.D == 21 and int(s.vol[s.D // 2].max()) == 14 + 10       # central 21 of 28: layers 4..24, middle 14
        oy, ox = s.origin
        assert ox == 40 - 16 and oy == 0                                   # crop: supervised bbox (papyrus) + 16
        assert s.ink[70 - oy, 150 - ox] and not s.ink[10 - oy, 150 - ox] and s.sup[10 - oy, 150 - ox]
        assert not s.sup[155 - oy, 155 - ox]                               # ambiguous band unsupervised
        assert not s.sup[:, :40 - ox].any()                                # no supervision off papyrus
        paths = DATA.cache_paths(it, c)
        paths['lab'].parent.mkdir(parents=True, exist_ok=True)
        DATA.save_seg(s, paths)
        s2 = DATA.load_seg(paths, 1)
        assert np.array_equal(s2.ink, s.ink) and np.array_equal(s2.sup, s.sup) and s2.origin == s.origin
    ok += 1
    # 4: merged shifts: good registrations rounded, bad ones take the scroll median, v1 kept as is
    v1s = {'t_0500P2_a': [-8, -8], 't_0500P2_b': [-9, -8], 't_0139_c': [-7, -7]}
    reg = {'q_0500P2_x': dict(scroll='PHerc0500P2', dy=-7.6, dx=-8.4, ncc=0.7, ncc0=0.1),
           'q_0500P2_y': dict(scroll='PHerc0500P2', dy=3.0, dx=2.0, ncc=0.1, ncc0=0.05),
           'q_0814_z': dict(error='region mostly empty', scroll='PHerc0814')}
    items = [dict(name='q_0500P2_x', scroll='PHerc0500P2'), dict(name='q_0500P2_y', scroll='PHerc0500P2'),
             dict(name='q_0814_z', scroll='PHerc0814'), dict(name='q_0139_w', scroll='PHerc0139')]
    out = merged_shifts(v1s, reg, items)
    assert out['q_0500P2_x'] == [-8, -8] and out['q_0500P2_y'] == [-8, -8]   # good one; median of the good ones
    assert 'q_0814_z' not in out and out['q_0139_w'] == [-7, -7]              # no estimate; v1's scroll median
    assert all(out[k] == v for k, v in v1s.items())
    ok += 1
    print(f'inkcx_paired selftest: {ok} groups passed')


def main():
    a = sys.argv[1:]
    conf = a[a.index('--config') + 1] if '--config' in a else None
    rest = [x for i, x in enumerate(a) if x != '--config' and (i == 0 or a[i - 1] != '--config')]
    cmd, names = (rest[0] if rest else 'selftest'), rest[1:] or None
    if cmd == 'selftest':
        selftest()
        return
    c = cfg(conf)
    stages = dict(plan=lambda: stage_plan(c), gate=lambda: stage_gate(c), fetch=lambda: stage_fetch(c, names),
                  register=lambda: stage_register(c, names), build=lambda: stage_build(c, names),
                  shifts=lambda: stage_shifts(c), status=lambda: stage_status(c))
    if cmd in ('all', 'make'):                         # make = everything after a reviewed plan + gate
        for k in (('plan', 'gate') if cmd == 'all' else ()) + ('fetch', 'register', 'build', 'shifts', 'status'):
            stages[k]()
    elif cmd in stages:
        stages[cmd]()
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main()
