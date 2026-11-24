"""Controls for the fine-tune's held-out scores (analysis only): how well does the CT the user LOOKED AT separate the
same labelled pixels? If plain brightness at the painted depth scores as well as the fine-tuned detector, the
detector has learned 'bright in the max +-4 view', not something beyond what was painted.

For each labelled pixel (ink at its stroke's painted depth k; background at its nearest ink's k), from the d864
depth stack of the same surface (1 vox per layer, layer 32 on the mesh):
  view_max      max over k-4..k+4 (exactly the explorer view the strokes were painted in)
  single        the one layer at k
  view_contrast view_max minus its local mean (Gaussian sigma 16 px), i.e. brightness relative to surroundings
Scores per site and pooled, beside the base and fine-tuned detectors from eval.json -> <EXP>/finetune/controls.json

    python fl10_ink_finetune_controls.py [--run rNN] [--maps]     (default: the latest run)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fl10_ink_finetune as F  # noqa: E402
import fl10_ink_hunt as H  # noqa: E402


def main():
    L, meta = F.load_label_arrays()
    lab = L['pos'] | L['neg']
    ink = L['pos']
    _, (iy, ix) = ndimage.distance_transform_edt(~ink, return_indices=True)
    k_pix = np.where(ink, L['depth'], L['depth'][iy, ix]).astype(np.int64)     # background: its nearest ink's k
    rec = H.read(H.render_dir(F.BASE, 'd864') / 'surface_receipt.json')
    st = np.load(rec['surface_stack'], mmap_mode='r')
    idx = H.read(H.tifxyz_root(F.BASE) / 'tifxyz_index.json')['pieces'][0]
    cx, cy, _, _ = H.REGIONS[F.BASE]['crop']
    ox, oy = cx - int(round(idx['origin_uv'][0])), cy - int(round(idx['origin_uv'][1]))
    feats = {n: np.full(lab.shape, np.nan, np.float32) for n in ('view_max', 'single', 'view_contrast')}
    for s in meta['sites']:
        x, y, w, h = s['bbox_xywh']
        x0, y0 = max(0, x - 64), max(0, y - 64)
        x1, y1 = min(lab.shape[1], x + w + 64), min(lab.shape[0], y + h + 64)
        sel = (L['site'][y0:y1, x0:x1] == s['site']) & lab[y0:y1, x0:x1]
        for k in np.unique(k_pix[y0:y1, x0:x1][sel]):
            m = sel & (k_pix[y0:y1, x0:x1] == k)
            lo = max(0, 32 + k - 4)
            block = np.asarray(st[lo:min(st.shape[0], 32 + k + 5), oy + y0:oy + y1, ox + x0:ox + x1]).astype(np.float32)
            vmax = block.max(0)
            feats['view_max'][y0:y1, x0:x1][m] = vmax[m]
            feats['single'][y0:y1, x0:x1][m] = block[32 + k - lo][m]
            valid = vmax > 0
            fill = np.where(valid, vmax, np.median(vmax[valid]) if valid.any() else 0)
            feats['view_contrast'][y0:y1, x0:x1][m] = (fill - ndimage.gaussian_filter(fill, 16))[m]
    ev = H.read(F.OUT / 'eval.json')
    out = dict(created_utc=H.now(), doc=__doc__.split('\n\n')[0], sites={}, screening_only=True)
    pooled = {n: ([], []) for n in feats}
    for s in meta['sites']:
        m = (L['site'] == s['site']) & lab
        row = {}
        for n, a in feats.items():
            v, yy = a[m], ink[m]
            ok = np.isfinite(v)
            row[n] = F.scores(v[ok], yy[ok]) if n == 'single' else dict(auc=F.auc(v[ok], yy[ok]),
                                                                        ap=F.average_precision(v[ok], yy[ok]))
            pooled[n][0].append(v[ok])
            pooled[n][1].append(yy[ok])
        for n in ('base', 'finetuned'):
            row[n] = ev['sites'][str(s['site'])][n]
        out['sites'][str(s['site'])] = row
        print(f"site {s['site']}: AUC  view_max {row['view_max']['auc']:.3f}  single {row['single']['auc']:.3f}  "
              f"contrast {row['view_contrast']['auc']:.3f} | base {row['base']['auc']:.3f}  "
              f"fine-tuned {row['finetuned']['auc']:.3f}", flush=True)
    out['pooled'] = {n: dict(auc=F.auc(np.concatenate(v[0]), np.concatenate(v[1])),
                             ap=F.average_precision(np.concatenate(v[0]), np.concatenate(v[1])))
                     for n, v in pooled.items()}
    out['pooled'].update({n: ev['pooled'][n] for n in ('base', 'finetuned')})
    p = out['pooled']
    print(f"POOLED AUC  view_max {p['view_max']['auc']:.3f}  single {p['single']['auc']:.3f}  "
          f"contrast {p['view_contrast']['auc']:.3f} | base {p['base']['auc']:.3f}  fine-tuned {p['finetuned']['auc']:.3f}",
          flush=True)
    H.write(F.OUT / 'controls.json', out)


def maps_vs_brightness():
    """Over the whole crop, per depth: Spearman of each full-region map (base, fine-tuned 'all') with the view the
    user would see at that depth (max over k-4..k+4 of the d864 stack), and of the two maps with each other. A
    fine-tuned map that is ~1 with brightness has learned brightness."""
    from scipy.stats import spearmanr
    rec = H.read(H.render_dir(F.BASE, 'd864') / 'surface_receipt.json')
    st = np.load(rec['surface_stack'], mmap_mode='r')
    idx = H.read(H.tifxyz_root(F.BASE) / 'tifxyz_index.json')['pieces'][0]
    cx, cy, cw, ch = H.REGIONS[F.BASE]['crop']
    ox, oy = cx - int(round(idx['origin_uv'][0])), cy - int(round(idx['origin_uv'][1]))
    rng = np.random.default_rng(0)
    res = {}
    for g in F.DEPTH_RENDERS:
        paths = {t: F.map_path(g, t) for t in ('base', f'ftall-{F.OUT.name}')}
        if not all(p.exists() for p in paths.values()):
            continue
        import tifffile
        maps = {t: tifffile.imread(p).astype(np.float32) for t, p in paths.items()}
        lo, hi = max(0, 32 + g - 4), min(st.shape[0], 32 + g + 5)
        view = np.asarray(st[lo:hi, oy:oy + ch, ox:ox + cw]).max(0).astype(np.float32)
        ok = (view > 0) & (maps['base'] > 0)
        sel = np.flatnonzero(ok)
        sel = rng.choice(sel, min(400000, sel.size), replace=False)
        v, b, f = view.ravel()[sel], maps['base'].ravel()[sel], maps[f'ftall-{F.OUT.name}'].ravel()[sel]
        res[str(g)] = dict(layers=[lo - 32, hi - 1 - 32], pixels=int(ok.sum()),
                           rho_base_vs_view=float(spearmanr(b, v)[0]), rho_ft_vs_view=float(spearmanr(f, v)[0]),
                           rho_ft_vs_base=float(spearmanr(f, b)[0]),
                           ft_fraction_above_half=float((f >= 127.5).mean()),
                           base_fraction_above_half=float((b >= 127.5).mean()))
        r = res[str(g)]
        print(f"depth {g:+3d}: rho(view, base) {r['rho_base_vs_view']:+.3f}  rho(view, fine-tuned) "
              f"{r['rho_ft_vs_view']:+.3f}  rho(base, fine-tuned) {r['rho_ft_vs_base']:+.3f} | p>=.5 on "
              f"{100 * r['base_fraction_above_half']:.1f}% -> {100 * r['ft_fraction_above_half']:.1f}%", flush=True)
    H.write(F.OUT / 'maps_vs_brightness.json', dict(created_utc=H.now(), doc=maps_vs_brightness.__doc__,
                                                    depths=res))


def heldout_figure():
    """Per site and depth group: the view the strokes were painted in (max over k-4..k+4), the base detector and
    the fold detector that never saw this site (both at the group's render, display (p - .25) / .5), strokes outlined
    in red -> <run>/heldout_sites.png. The eyes-on version of eval.json."""
    import torch
    from PIL import Image, ImageDraw
    L, meta = F.load_label_arrays()
    rec = H.read(H.render_dir(F.BASE, 'd864') / 'surface_receipt.json')
    st = np.load(rec['surface_stack'], mmap_mode='r')
    idx = H.read(H.tifxyz_root(F.BASE) / 'tifxyz_index.json')['pieces'][0]
    cx, cy, _, _ = H.REGIONS[F.BASE]['crop']
    ox, oy = cx - int(round(idx['origin_uv'][0])), cy - int(round(idx['origin_uv'][1]))
    dev = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(F.GPU_FRACTION, 0)
    base, _, _ = F.load_model(H.models()[F.BASE_MODEL], dev)
    base.eval()
    rows = []
    for s in meta['sites']:
        ckpt = F.OUT / f"fold_{s['site']}" / 'model.pth'
        if not ckpt.exists():
            continue
        ft, _, _ = F.load_model(ckpt, dev)
        ft.eval()
        x, y, w, h = s['bbox_xywh']
        x0, y0 = max(0, x - 60), max(0, y - 60)
        x1, y1 = min(L['pos'].shape[1], x + w + 60), min(L['pos'].shape[0], y + h + 60)
        win = np.zeros(L['pos'].shape, bool)
        win[y0:y1, x0:x1] = True
        for g in sorted(int(k) for k in s['groups']):
            geo = F.Geo(F.BASE, F.DEPTH_RENDERS[g])
            c, r = geo.sheet_to_render(np.array([x0, x1 - 1]), np.array([y0, y1 - 1]))
            r0, r1 = int(max(0, np.floor(r.min()) - 2)), int(min(geo.ho, np.ceil(r.max()) + 3))
            c0, c1 = int(max(0, np.floor(c.min()) - 2)), int(min(geo.wo, np.ceil(c.max()) + 3))
            vol = zarr_open(geo.zarr)
            panels = []
            k_paint = [k for k in s['painted_depths'] if F.depth_group(k) == g]
            k = k_paint[0] if k_paint else g
            view = np.asarray(st[max(0, 32 + k - 4):min(st.shape[0], 32 + k + 5), oy + y0:oy + y1,
                                 ox + x0:ox + x1]).max(0)
            panels.append(np.repeat(view[..., None], 3, axis=2).astype(np.float32))
            for model in (base, ft):
                prob = F.predict_window(model, vol, r0, r1, c0, c1, dev)
                v, _ = F.sample_to_sheet(geo, prob, r0, c0, win)
                img = np.clip((v.reshape(y1 - y0, x1 - x0) - 0.25) / 0.5, 0, 1) * 255
                panels.append(np.repeat(img[..., None], 3, axis=2))
            ink = L['pos'][y0:y1, x0:x1] & (L['group'][y0:y1, x0:x1] == g) & (L['site'][y0:y1, x0:x1] == s['site'])
            edge = ink & ~ndimage.binary_erosion(ink, iterations=2)
            tiles = []
            for i, pnl in enumerate(panels):
                pnl[edge] = (255, 40, 60)
                im = Image.fromarray(np.clip(pnl, 0, 255).astype(np.uint8))
                ImageDraw.Draw(im).text((4, 4), (f"site {s['site']} view depth {k:+d}", 'base (released soup)',
                                                 f"fold {s['site']} (never saw this site)")[i], fill=(255, 255, 0))
                tiles.append(im)
            rows.append(tiles)
        del ft
        torch.cuda.empty_cache()
    W = max(sum(t.width for t in r) + 8 * (len(r) - 1) for r in rows)
    Hh = sum(r[0].height for r in rows) + 8 * (len(rows) - 1)
    canvas = Image.new('RGB', (W, Hh), (0, 0, 0))
    yy = 0
    for r in rows:
        xx = 0
        for t in r:
            canvas.paste(t, (xx, yy))
            xx += t.width + 8
        yy += r[0].height + 8
    canvas.save(F.OUT / 'heldout_sites.png')
    print(f'wrote {F.OUT / "heldout_sites.png"} ({W}x{Hh})', flush=True)


def zarr_open(path):
    import zarr
    return zarr.open(path, mode='r')['0']


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default=None)
    ap.add_argument('--maps', action='store_true')
    ap.add_argument('--figure', action='store_true')
    a = ap.parse_args()
    F.use_run(a.run or F.runs()[-1])
    maps_vs_brightness() if a.maps else heldout_figure() if a.figure else main()
