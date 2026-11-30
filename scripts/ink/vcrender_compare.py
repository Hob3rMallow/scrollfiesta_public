"""Compare villa's vc_render_tifxyz render of a sheet_layers --tifxyz export with our own sheet_layers render of the
same sheet (analysis only).

The vc_render volume lives on the export's canvas ((H+1) x (W+1), reflected pieces reversed); it is brought onto the
bake grid column by column with the ledger's rule (canvas (r, c) = sheet (r, c), or (r, col0 + col1 - 2 - c) inside a
reflected piece's canvas columns [col0 - 1, col1)).  Over the pixels both masks keep it reports, per layer k, the
Pearson r and mean |diff| against our layer k, the best depth shift d (our layer k + d), and r against the REVERSED
order (our layer 20 - k): the inward direction and the depth zero of the two renderers.

    python/.venv/Scripts/python.exe scripts/ink/vcrender_compare.py --ledger L.json --vc V.zarr --vc-mask M.tif
        --ours O_layers.zarr --ours-mask O_mask.tif --out out.json [--max-px 4000000]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile
import zarr


def sheet_columns(ledger):
    """For every sheet column t: the canvas column that shows it (-1 = none)."""
    H, W = ledger['sheet_grid']['shape_hw']
    cH, cW = ledger['node_grid']['shape_hw']
    to = np.arange(cW)
    for p in ledger['pieces']:
        col0, col1, refl = p[0], p[1], p[6]
        if not refl:
            continue
        c = np.arange(max(col0 - 1, 0), col1)
        to[c] = (col0 - 1) + col1 - 1 - c
    src = np.full(W, -1, np.int64)
    ok = (to >= 0) & (to < W)
    src[to[ok]] = np.arange(cW)[ok]
    return src


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ledger', required=True, type=Path)
    ap.add_argument('--vc', required=True, type=Path, help='vc_render_tifxyz --zarr-output (group or array)')
    ap.add_argument('--vc-mask', required=True, type=Path, help='the export\'s canvas mask (_vcrender_mask.tif)')
    ap.add_argument('--ours', required=True, type=Path, help='sheet_layers <id>_layers.zarr')
    ap.add_argument('--ours-mask', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--max-px', type=int, default=4_000_000, help='pixels sampled for the statistics')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    led = json.loads(a.ledger.read_text())
    H, W = led['sheet_grid']['shape_hw']
    vc = zarr.open(str(a.vc), mode='r')
    vc = vc['0'] if hasattr(vc, 'keys') and '0' in vc else vc
    ours = zarr.open(str(a.ours), mode='r')
    ours = ours['0'] if hasattr(ours, 'keys') and '0' in ours else ours
    D = ours.shape[0]
    assert vc.shape[0] == D, (vc.shape, ours.shape)
    src = sheet_columns(led)
    vmask = tifffile.imread(a.vc_mask) > 0
    omask = tifffile.imread(a.ours_mask) > 0
    assert omask.shape == (H, W) and vmask.shape == tuple(led['node_grid']['shape_hw'])
    both = np.zeros((H, W), bool)
    have = src >= 0
    both[:, have] = vmask[:H, src[have]] & omask[:, have]
    rr, cc = np.nonzero(both)
    rng = np.random.default_rng(a.seed)
    if rr.size > a.max_px:
        pick = rng.choice(rr.size, a.max_px, replace=False)
        rr, cc = rr[pick], cc[pick]
    # read column blocks of 4096 sheet columns (and the canvas columns they come from)
    V = np.empty((D, rr.size), np.float32)
    O = np.empty((D, rr.size), np.float32)
    order = np.argsort(cc, kind='stable')
    rr, cc = rr[order], cc[order]
    B = 4096
    for b0 in range(0, W, B):
        sel = np.nonzero((cc >= b0) & (cc < b0 + B))[0]
        if sel.size == 0:
            continue
        ob = ours[:, :, b0:b0 + B]
        O[:, sel] = ob[:, rr[sel], cc[sel] - b0]
        s = src[cc[sel]]
        lo, hi = int(s.min()), int(s.max()) + 1
        vb = vc[:, :, lo:hi]
        V[:, sel] = vb[:, rr[sel], s - lo]
    res = dict(ledger=str(a.ledger), vc=str(a.vc), ours=str(a.ours), sheet_hw=[H, W],
               both_mask_px=int(both.sum()), vc_mask_px_on_sheet=int(vmask[:H, src[have]].sum()),
               ours_mask_px=int(omask.sum()), sampled_px=int(rr.size), layers=[])

    def r_of(x, y):
        x = x - x.mean()
        y = y - y.mean()
        d = np.sqrt((x * x).sum() * (y * y).sum())
        return float((x * y).sum() / d) if d > 0 else float('nan')

    for k in range(D):
        best = max(((r_of(V[k], O[k + d]), d) for d in range(-3, 4) if 0 <= k + d < D))
        res['layers'].append(dict(k=k, r=r_of(V[k], O[k]), mad=float(np.abs(V[k] - O[k]).mean()),
                                  r_reversed=r_of(V[k], O[D - 1 - k]), best_shift=best[1], r_best=best[0]))
    res['mean_r'] = float(np.nanmean([x['r'] for x in res['layers']]))
    res['mean_r_reversed'] = float(np.nanmean([x['r_reversed'] for x in res['layers']]))
    res['mean_mad'] = float(np.mean([x['mad'] for x in res['layers']]))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(f"pixels in both masks {res['both_mask_px']:,} (vc {res['vc_mask_px_on_sheet']:,}, ours {res['ours_mask_px']:,}); "
          f"sampled {res['sampled_px']:,}")
    print(' k    r    |diff|  r(reversed)  best shift (r)')
    for x in res['layers']:
        print(f"{x['k']:2d}  {x['r']:.3f}  {x['mad']:6.2f}   {x['r_reversed']:.3f}      {x['best_shift']:+d} ({x['r_best']:.3f})")
    print(f"mean r {res['mean_r']:.3f}, reversed {res['mean_r_reversed']:.3f}, mean |diff| {res['mean_mad']:.2f}")


if __name__ == '__main__':
    main()
