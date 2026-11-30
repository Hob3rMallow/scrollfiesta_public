"""Generate dense pseudo-labels on the binned-fine (~9.6 um) stacks for the ink reader.

Why: the lineage's stage 1 (dense9um-all7, from scratch) trained PHerc0139 pherc0139-w016/w017/w028/w029, PHerc1667
w028/w029 and PHerc0814 46527 on DENSE pseudo-labels (its config: data/pseudo/aligned-scrollprizeorg-21slices), never
published (the ink_9um bucket holds only the sparse human sets, 2-25 % of a canvas). Our B0 stage 1 had only the sparse
human versions and trailed all7 by .063 E1 / .129 0343 AP. These are rebuilt here the way the canvases make obvious:
the team map (computed on the same 2.399 um render) area-resized (INTER_AREA) onto that render's level-2 canvas, which
IS the ~9.6 um stack's canvas -- no registration. The volume is the aligned recipe (inkcx_data: level-2 chunks, 4x z
mean-pool of the first 108 slices, the central 21 kept) over the WHOLE segment, not the human bbox. Labels: ink >= 128,
supervised = >= 128 or <= 64 on papyrus (the teacher rule), cropped to the supervised bbox + margin, cached in v1's
format. Items 'z_<ink9um name>' (source 'pseudo9', kind 'pseudo', domain B) are appended to corpus v2's plan and gate
(the twin rule is the teacher's only: a run that wants the pseudo version of a wrap excludes its human item itself).

    python scripts/ink/inkcx_pseudo.py plan [a_name ...] | fetch | build | status   [--config C]
    python scripts/ink/inkcx_pseudo.py selftest
Default targets: the lineage's pseudo set without PHerc0814 46527 (the blind 0814h test).
"""
from __future__ import annotations

import json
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
import inkcx_paired as PR  # noqa: E402
import inkdn_common as C  # noqa: E402

LINEAGE = ['a_pherc0139-w016', 'a_pherc0139-w017', 'a_pherc0139-w028', 'a_pherc0139-w029', 'a_pherc1667-w028',
           'a_pherc1667-w029']


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def item_dir(it, c):
    return PR.fetch_dir(c) / 'pseudo9' / it['obj']


def item_of(a, map_key):
    """The pseudo item of an ink9um ('a_') item and its team map key."""
    return dict(name='z_' + a['name'][2:], source='pseudo9', kind='pseudo', scroll=a['scroll'], obj=a['obj'],
                um=float(a['um']), public_id=a['public_id'], wrap=a['wrap'], sv_key=a['sv_key'], map=map_key,
                human_twin=a['name'], domain='B')


def stage_plan(c, targets=None):
    from team_ink_inventory import ls
    pp = PR.data_dir(c) / 'plan.json'
    gp = PR.data_dir(c) / 'gate.json'
    plan, gate = C.read_json(pp), C.read_json(gp)
    by = {it['name']: it for it in plan['items']}
    held = plan['held_out']
    new = []
    for n in targets or LINEAGE:
        a = by[n]
        seg = a['sv_key'].split('/surface-volumes/')[0]
        render = a['sv_key'].rstrip('/').split('/')[-1]
        _, files = ls(seg + '/ink-detection/', delimiter=False)
        mk = PR.pick_map(files, [render])
        if not mk:
            log(f'{n}: no team map on {render}; skipped')
            continue
        it = item_of(a, mk)
        reasons = []
        if it['wrap'] in held:
            reasons.append('held out: ' + held[it['wrap']])
        if it['scroll'] in DATA.CLAIM_SCROLLS:
            reasons.append(f"claim scroll {it['scroll']}")
        new.append(it)
        gate['items'][it['name']] = dict(use=not reasons, reasons=reasons, wrap=it['wrap'], kind=it['kind'],
                                         source=it['source'], scroll=it['scroll'], domain='B')
        log(f"plan {it['name']} ({it['public_id']}): map {mk.split('/')[-1][-70:]}; "
            f"{'use' if not reasons else 'DROP ' + '; '.join(reasons)}")
    keep = [it for it in plan['items'] if it['name'] not in {x['name'] for x in new}]
    plan['items'] = keep + new
    C.write_json(pp, plan)
    gate['plan_sha'] = DATA.sha_of(pp)
    C.write_json(gp, gate)
    return new


def items(c, names=None):
    plan = C.read_json(PR.data_dir(c) / 'plan.json')
    gate = C.read_json(PR.data_dir(c) / 'gate.json')['items']
    its = [it for it in plan['items'] if it['source'] == 'pseudo9' and gate.get(it['name'], {}).get('use')]
    return [it for it in its if not names or it['name'] in names]


def stage_fetch(c, names=None):
    """The team map and every stored level-2 chunk of the 2.399 um render (resumable; absent = fill value)."""
    import inkch_fetch as IF
    from team_ink_inventory import download, ls
    for it in items(c, names):
        d = item_dir(it, c)
        done = d / 'fetched.json'
        if done.exists():
            continue
        t = time.time()
        download(it['map'], d / 'map.tif')
        key = it['sv_key'].rstrip('/') + '/2/'
        za = d / 'sv2.zarr' / '.zarray'
        download(key + '.zarray', za)
        meta = json.loads(za.read_text())
        _, files = ls(key, delimiter=False)
        jobs = [(k, d / 'sv2.zarr' / k[len(key):], s) for k, s in files if not k[len(key):].startswith('.')]
        with ThreadPoolExecutor(int(c['data'].get('threads', 16))) as ex:
            list(ex.map(lambda j: IF.chunk_download(*j), jobs))
        missing = [p for _, p, s in jobs if not (p.exists() and p.stat().st_size == s)]
        rec = dict(name=it['name'], chunks=len(jobs), bytes=sum(s for _, _, s in jobs), missing=len(missing),
                   shape=meta['shape'], chunk_shape=meta['chunks'], seconds=round(time.time() - t, 1))
        if not missing:
            C.write_json(done, rec)
        log(f"fetch {it['name']}: {rec['chunks']} chunks {rec['bytes'] / 1e9:.2f} GB + map, missing {rec['missing']}, "
            f"{rec['seconds']} s ({rec['bytes'] / 1e6 / max(rec['seconds'], 1):.1f} MB/s)")


def labels_from_map(m):
    """(ink, sup-before-papyrus) from a team map on the canvas: the teacher rule."""
    return m >= 128, (m >= 128) | (m <= 64)


def build_pseudo(it, c, z=None, m=None):
    import tifffile
    import inkch_eval as EV
    d = item_dir(it, c)
    z = z if z is not None else DATA.zarr_array(d / 'sv2.zarr')
    D, H, W = z.shape
    if m is None:
        cache = d / 'map_on_canvas.npy'
        if cache.exists():
            m = np.load(cache)
        else:
            m = tifffile.imread(str(d / 'map.tif'))
            m = m[..., 0] if m.ndim == 3 else m
            m = np.asarray(EV.resize_area(m, (H, W)) if m.shape != (H, W) else m).astype(np.uint8)
            np.save(cache, m)
    s = DATA.Seg()
    s.name, s.obj, s.scroll, s.kind, s.um = it['name'], it['obj'], it['scroll'], it['kind'], float(it['um'])
    s.vol = DATA.pooled_stack(z, (0, 0, H, W))
    s.D = s.vol.shape[0]
    s.ink, sup = labels_from_map(m)
    s.sup = sup & (s.vol[s.D // 2] > 0)
    s.H, s.W = s.ink.shape
    bb = DATA.bbox_of(s.sup, int(c['data'].get('crop_margin', 256)), s.ink.shape)
    if bb is None:
        raise RuntimeError(f"{it['name']}: no supervised pixel")
    return DATA.crop_to(s, bb)


def stage_build(c, names=None):
    for it in items(c, names):
        if DATA.cached(it, c) or not (item_dir(it, c) / 'fetched.json').exists():
            continue
        t = time.time()
        s = build_pseudo(it, c)
        paths = DATA.cache_paths(it, c)
        paths['lab'].parent.mkdir(parents=True, exist_ok=True)
        DATA.save_seg(s, paths)
        log(f"build {it['name']}: {s.D}x{s.H}x{s.W}, sup {int(s.sup.sum()):,} px ({s.sup.mean():.0%} of the crop), "
            f"ink {int((s.ink & s.sup).sum()):,} px ({time.time() - t:.0f} s)")


def stage_status(c):
    its = items(c)
    log(f"status: {len(its)} pseudo items; fetched {sum((item_dir(i, c) / 'fetched.json').exists() for i in its)}, "
        f"built {sum(DATA.cached(i, c) for i in its)}")


def selftest():
    import selftest_scratch as SS
    ok = 0
    a = dict(name='a_pherc0139-w016', scroll='PHerc0139', obj='pherc0139-w016', um=9.596,
             public_id='20250108000004-w029_2025010827', wrap='PHerc0139:w029',
             sv_key='PHerc0139/segments/20250108000004-w029_2025010827/surface-volumes/2.399um-0.22m-78keV-volume-20260102150214.zarr/')
    it = item_of(a, 'x.tif')
    assert it['name'] == 'z_pherc0139-w016' and it['kind'] == 'pseudo' and it['domain'] == 'B'
    assert it['wrap'] == a['wrap'] and it['human_twin'] == a['name']
    ink, sup = labels_from_map(np.array([[0, 64, 65, 127, 128, 255]], np.uint8))
    assert ink.tolist() == [[False, False, False, False, True, True]]
    assert sup.tolist() == [[True, True, False, False, True, True]]
    ok += 1
    # the aligned recipe over a whole synthetic level-2 canvas: 109 slices pooled 4x, the central 21 of 27 kept
    with SS.scratch('inkcx_pseudo') as root:
        c = dict(experiment=str(root / 'v2'), data=dict(keep_layers=21, sup_stride=8, crop_margin=8,
                                                       fetch_dir=str(root / 'fetch')))
        D, H, W = 109, 96, 120
        z = np.zeros((D, H, W), np.uint8)
        for k in range(D):
            z[k] = 1 + k // 4                        # pooled slice j = 1 + j
        z[:, :, :20] = 0                             # off papyrus on the left
        m = np.full((H, W), 20, np.uint8)
        m[40:60, 50:90] = 240
        s = build_pseudo(dict(it, name='z_toy'), c, z=z, m=m)
        assert s.D == 21 and int(s.vol[s.D // 2].max()) == 1 + 13          # plane 10 = pooled slice 13 (keep 3..24)
        oy, ox = s.origin
        assert ox == 20 - 8 and oy == 0
        assert s.ink[50 - oy, 60 - ox] and not s.ink[10 - oy, 60 - ox] and s.sup[10 - oy, 60 - ox]
        assert not s.sup[:, :20 - ox].any()
    ok += 1
    print(f'inkcx_pseudo selftest: {ok} groups passed')


def main():
    a = sys.argv[1:]
    conf = a[a.index('--config') + 1] if '--config' in a else None
    rest = [x for i, x in enumerate(a) if x != '--config' and (i == 0 or a[i - 1] != '--config')]
    cmd, names = (rest[0] if rest else 'selftest'), rest[1:] or None
    if cmd == 'selftest':
        selftest()
        return
    c = PR.cfg(conf)
    if cmd == 'plan':
        stage_plan(c, names)
    elif cmd == 'fetch':
        stage_fetch(c, names)
    elif cmd == 'build':
        stage_build(c, names)
    elif cmd == 'status':
        stage_status(c)
    elif cmd == 'make':
        stage_plan(c, names)
        stage_fetch(c)
        stage_build(c)
        stage_status(c)
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main()
