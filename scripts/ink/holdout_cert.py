"""Hold-out certificate: proof, on the label arrays a fine-tune actually trains on, that a leave-one-out run never saw
the candidate's area -- and that nothing else was taken away.

Why (2026-10-09 / 10, PHerc0211): the first hold-out rule (every label within 4 vox in 3-D of the region) LEAKED --
41,659 ink and 146,026 not-ink pixels inside candidate 5's box were trained on, because the close-up surface leaves
the sheet geometry by more than that -- and nothing noticed until the arrays were checked by hand. The rect rule that
replaced it (the candidate's crop rectangle grown by plane_px on its own line, nothing elsewhere) was then verified by
hand for all five candidates. This makes that check a certificate written into every hold-out run, so a leak stops
the run before it trains.

    certify(run_dir[, plan]) -> dict(ok, checks, ...)   also writes <run_dir>/holdout_certificate.json
    python scripts/ink/holdout_cert.py <run_dir> [plan.json]      exit 1 when the certificate fails
    python scripts/ink/holdout_cert.py --selftest

The run directory holds labels.json (its `regions` totals are the replay BEFORE the hold-out; `leave_one_out` names
the candidate, its line, the rule's plan.json and the held pixels) and labels_<region>.npz (pos / neg after it). The
plan (loo_0211.plan_rect) holds the candidate's crop_rects and rule.plane_px; *_cand<n>.npz beside it the held indices.
Checks:
  1. the plan names exactly this run's candidate (and only it);
  2. inside the candidate's rectangle(s) grown by plane_px on its line: 0 ink and 0 not-ink training pixels;
  3. that line's training pixels + the held pixels == the full replay (nothing else on the line was removed);
  4. every other line's training pixels == its full replay (no other line touched);
  5. every held index lies inside the grown rectangle (when the plan's index file is there).
"""
from __future__ import annotations

import datetime
import json
import sys
from pathlib import Path

import numpy as np


def _read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def grown_box(shape, crop_rects, plane_px):
    """bool mask of the candidate's crop rectangle(s) [x0, y0, x1, y1] grown by plane_px, clipped to the line."""
    h, w = shape
    m = np.zeros((h, w), bool)
    for x0, y0, x1, y1 in crop_rects:
        m[max(0, y0 - plane_px):min(h, y1 + plane_px), max(0, x0 - plane_px):min(w, x1 + plane_px)] = True
    return m


def certify(run_dir, plan=None, write=True):
    run_dir = Path(run_dir)
    L = _read(run_dir / 'labels.json')
    loo = L.get('leave_one_out')
    if loo and loo.get('scope') == 'all_candidate_sheets':
        import sheet_holdout
        manifest = run_dir / 'refresh/manifest.json'
        expected = _read(manifest)['candidates'] if manifest.exists() else None
        if plan is not None and Path(plan).resolve() != Path(loo['plan']).resolve():
            raise ValueError('A full-sheet round must use its frozen holdout plan')
        return sheet_holdout.certify(run_dir, expected=expected, save=write)
    checks = []

    def check(name, ok, **info):
        checks.append(dict(check=name, ok=bool(ok), **info))
        return ok

    if not loo:
        res = dict(ok=False, checks=[dict(check='the run is a hold-out run (labels.json leave_one_out)', ok=False)])
        if write:
            (run_dir / 'holdout_certificate.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
        return res
    plan_p = Path(plan or loo['plan'])
    P = _read(plan_p)
    cands = P['candidates']
    n = loo['candidate']
    check('the plan names exactly this run\'s candidate', len(cands) == 1 and cands[0]['n'] == n,
          plan_candidates=[c['n'] for c in cands], run_candidate=n)
    c = cands[0]
    line = c['region']
    pp = int(P['rule']['plane_px'])
    held = loo['held'].get(line, dict(ink=0, background=0))
    regions = L['regions']
    lab = np.load(run_dir / f'labels_{line}.npz')
    pos, neg = lab['pos'], lab['neg']
    box = grown_box(pos.shape, c['crop_rects'], pp)
    ink_in, bg_in = int(pos[box].sum()), int(neg[box].sum())
    check('no training label inside the candidate rectangle grown by plane_px', ink_in == 0 and bg_in == 0,
          line=line, crop_rects=c['crop_rects'], plane_px=pp, ink_inside=ink_in, background_inside=bg_in)
    reg = regions[line]
    check('the candidate line lost exactly the held pixels',
          int(pos.sum()) + int(held['ink']) == int(reg['ink_px']) and int(neg.sum()) + int(held['background']) == int(reg['background_px']),
          trained_ink=int(pos.sum()), held_ink=int(held['ink']), replay_ink=int(reg['ink_px']),
          trained_background=int(neg.sum()), held_background=int(held['background']), replay_background=int(reg['background_px']))
    # every other line lost exactly what the run records as held there (nothing, under the rect rule; the 3-D
    # proximity rule may hold labels on other lines -- recorded per line in leave_one_out.held)
    touched = []
    for name, rg in regions.items():
        if name == line or rg.get('empty'):
            continue
        f = run_dir / f'labels_{name}.npz'
        if not f.exists():
            continue
        z = np.load(f)
        h = loo['held'].get(name, dict(ink=0, background=0))
        if int(z['pos'].sum()) + int(h['ink']) != int(rg['ink_px']) or int(z['neg'].sum()) + int(h['background']) != int(rg['background_px']):
            touched.append(name)
    others_held = {k: v for k, v in loo['held'].items() if k != line}
    check('no other line lost more than its recorded hold-out' if others_held else 'no other line was touched', not touched,
          touched=touched, recorded_on_other_lines=others_held,
          lines_checked=sum(1 for nm, rg in regions.items() if nm != line and not rg.get('empty') and (run_dir / f'labels_{nm}.npz').exists()))
    if loo.get('proximity'):
        pr = loo['proximity']
        check(f"no training label within {pr['vox']:g} vox (3-D) of the candidate's surface", pr.get('min_remaining_vox') is None
              or pr['min_remaining_vox'] >= pr['vox'], **pr)
    idx_files = sorted(plan_p.parent.glob(f'*_cand{n}.npz'))
    if idx_files:
        z = np.load(idx_files[0])
        key = f'idx_{line}'
        if key in z:
            iy, ix = np.divmod(z[key].astype(np.int64), pos.shape[1])
            inside = bool(box[iy, ix].all()) if len(iy) else True
            check('every held index lies inside the grown rectangle', inside, held_indices=int(len(iy)), file=str(idx_files[0]))
    res = dict(ok=all(ch['ok'] for ch in checks), created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
               run=str(run_dir), candidate=n, line=line, crop_rects=c['crop_rects'], plane_px=pp, plan=str(plan_p),
               rule=P['rule'].get('text') or P['rule'].get('rule'), checks=checks)
    if write:
        (run_dir / 'holdout_certificate.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
    return res


def selftest():
    import tempfile
    fails = []

    def check(c, msg):
        if not c:
            fails.append(msg)

    with tempfile.TemporaryDirectory() as td:
        t = Path(td)
        run, hold = t / 'run', t / 'hold'
        run.mkdir()
        hold.mkdir()
        shp = (40, 100)
        full = {}
        for name, seed in (('L1', 1), ('L2', 2)):
            rng = np.random.default_rng(seed)
            pos = rng.random(shp) < 0.1
            neg = (rng.random(shp) < 0.2) & ~pos
            full[name] = (pos, neg)
        rect, pp = [30, 5, 50, 20], 4
        box = grown_box(shp, [rect], pp)
        pos1, neg1 = full['L1'][0] & ~box, full['L1'][1] & ~box
        held = dict(ink=int((full['L1'][0] & box).sum()), background=int((full['L1'][1] & box).sum()))
        np.savez(run / 'labels_L1.npz', pos=pos1, neg=neg1)
        np.savez(run / 'labels_L2.npz', pos=full['L2'][0], neg=full['L2'][1])
        idx = np.flatnonzero((full['L1'][0] | full['L1'][1]) & box)
        np.savez(hold / 'fix2_cand3.npz', idx_L1=idx)
        (hold / 'plan.json').write_text(json.dumps(dict(rule=dict(rule='rect', plane_px=pp, text='t'),
                                                        candidates=[dict(n=3, region='L1', crop_rects=[rect])])))
        regions = {k: dict(ink_px=int(v[0].sum()), background_px=int(v[1].sum())) for k, v in full.items()}
        (run / 'labels.json').write_text(json.dumps(dict(regions=regions, leave_one_out=dict(
            candidate=3, region='L1', held=dict(L1=held), plan=str(hold / 'plan.json')))))
        r = certify(run)
        check(r['ok'] and (run / 'holdout_certificate.json').exists(), f'a clean hold-out certifies {r["checks"]}')
        # a leak: one ink pixel left inside the box
        y, x = 10, 40
        leak = pos1.copy()
        leak[y, x] = True
        np.savez(run / 'labels_L1.npz', pos=leak, neg=neg1)
        r = certify(run, write=False)
        check(not r['ok'] and not next(c for c in r['checks'] if c['check'].startswith('no training label'))['ok'], 'a leak fails')
        # another line touched
        np.savez(run / 'labels_L1.npz', pos=pos1, neg=neg1)
        p2 = full['L2'][0].copy()
        p2[0, 0] = not p2[0, 0]
        np.savez(run / 'labels_L2.npz', pos=p2, neg=full['L2'][1])
        r = certify(run, write=False)
        check(not r['ok'] and next(c for c in r['checks'] if c['check'] == 'no other line was touched')['touched'] == ['L2'],
              'a touched line fails')
        # the same touch, recorded as a 3-D proximity hold-out of that line, certifies (and a proximity check rides along)
        L0 = json.loads((run / 'labels.json').read_text())
        L0['leave_one_out']['held']['L2'] = dict(ink=int(full['L2'][0].sum()) - int(p2.sum()), background=0)
        L0['leave_one_out']['proximity'] = dict(vox=20.0, min_remaining_vox=31.5, held_px=1)
        (run / 'labels.json').write_text(json.dumps(L0))
        r = certify(run, write=False)
        check(r['ok'] and any('within 20 vox' in c['check'] for c in r['checks']), f'a recorded proximity hold-out certifies {r["checks"]}')
        L0['leave_one_out']['proximity']['min_remaining_vox'] = 3.0
        (run / 'labels.json').write_text(json.dumps(L0))
        check(not certify(run, write=False)['ok'], 'a label left within the proximity bound fails')
        del L0['leave_one_out']['held']['L2'], L0['leave_one_out']['proximity']
        (run / 'labels.json').write_text(json.dumps(L0))
        np.savez(run / 'labels_L2.npz', pos=full['L2'][0], neg=full['L2'][1])
        # more removed from the candidate line than was held
        np.savez(run / 'labels_L1.npz', pos=pos1 & (np.arange(shp[1])[None, :] > 2), neg=neg1)
        r = certify(run, write=False)
        check(not r['ok'], 'extra removal on the candidate line fails')
        # a plan for another candidate
        np.savez(run / 'labels_L1.npz', pos=pos1, neg=neg1)
        (hold / 'plan.json').write_text(json.dumps(dict(rule=dict(rule='rect', plane_px=pp), candidates=[dict(n=4, region='L1', crop_rects=[rect])])))
        r = certify(run, write=False)
        check(not r['ok'], 'a plan for another candidate fails')
    print(f'holdout_cert selftest: {len(fails)} failure(s)' + ''.join(f'\n  FAIL {m}' for m in fails))
    return 0 if not fails else 1


def main():
    a = sys.argv[1:]
    if a == ['--selftest']:
        return selftest()
    r = certify(a[0], a[1] if len(a) > 1 else None)
    for c in r['checks']:
        print(f"{'PASS' if c['ok'] else 'FAIL'}  {c['check']}")
    print(f"hold-out certificate: {'OK' if r['ok'] else 'FAILED'} -> {Path(a[0]) / 'holdout_certificate.json'}")
    return 0 if r['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
