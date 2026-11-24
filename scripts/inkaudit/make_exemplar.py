"""The ink audit's EXEMPLAR pack: the user's cleaned PHerc0211 "good geometry" (the VC3D edit of piece 2012,
output/pherc0211_piece2012_edit_20261008, "that piece is our winning geometry") as a line the audit tools open.

User 2026-10-08: "remember - we just want to run it on the most recent r25 cleaned pherc0211 'good geometry'
exemplar".

Written to <audit>/exemplars/PHerc0211_piece2012_edit/ (default audit = W\\audit). The pack is read-only for the
annotator: nothing is added to workspace.json.
  region.json   an annotator-style region:
                  - fragments: one identity fragment (the canvas is its own 21-layer zarr);
                  - the deep (81-layer) and back-face zarrs;
                  - the tifxyz;
                  - labels_from: line09, at canvas (r, c) = line09 crop (r, c + 19773), the same sheet UV.
  sheet_ct.tif  the edit's CT view (the middle 5 layers of the front render, the experiment's own)
  valid.png     rendered papyrus (any layer non-zero)
  ft_maps/      <name>_k+00_base_readerv2bq.tif: G12k, the experiment's map.
                <name>_k+00_ftall-<run>_readerv2bq.tif: each requested run's 'all' model on the edit's render
                (best quality: windows 0/2/4 x 4 flips, readerv2_annotate.predict).
  labels.npz    line09's labels on the canvas as of the build (cls codes 1 ink / 2 not ink / 3 unsure; pos / neg as
                label_region makes them, rings included), and labels.json (counts, time).

    python/.venv/Scripts/python.exe scripts/inkaudit/make_exemplar.py [--audit DIR] [--runs r25] [--no-maps]
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/ink'))
SRC = ROOT / 'output/pherc0211_piece2012_edit_20261008'
NAME = 'PHerc0211_piece2012_edit'
LINE = 'PHerc0211c21fix_line09'
DX, DY = 19773, 0                   # canvas (r, c) = line09 crop (r + DY, c + DX): piece 2012's fragment, same sheet UV
SEG = SRC / 'pherc0211_21cube_fix_piece2012_edit_20261008' / 'pherc0211_21cube_fix_piece2012_edit_20261008'


def build(audit, runs, maps=True):
    import inkinf as I
    import ink_round_ledger as LG
    import tifffile
    import zarr
    from PIL import Image
    R, F = I.R, I.F
    out = Path(audit) / 'exemplars' / NAME
    (out / 'ft_maps').mkdir(parents=True, exist_ok=True)
    l21 = zarr.open(str(SRC / 'piece2012_edit_l21.zarr' / '0'), mode='r')
    D_, hh, ww = l21.shape
    source_stamp = I.E.volume_stamp(SRC / 'piece2012_edit_l21.zarr' / '0')
    vol = np.asarray(l21[:])
    rendered = vol.max(0) > 0
    Image.fromarray((rendered * 255).astype(np.uint8)).save(out / 'valid.png')
    shutil.copy2(SRC / 'pherc0211_piece2012_edit_20261008_ct_front_mid5.tif', out / 'sheet_ct.tif')
    shutil.copy2(SRC / 'pherc0211_piece2012_edit_20261008_G12k_readerv2bq.tif', out / 'ft_maps' / f'{NAME}_k+00_base_readerv2bq.tif')
    region = dict(name=NAME, box=NAME, scroll='PHerc0211', sheet='PHerc0211_21cube_21x21x21_fix', width=ww, height=hh,
                  depth=21, centre=10, exemplar=True,
                  note="the user's VC3D edit of PHerc0211 piece 2012 ('our winning geometry'), "
                       "output/pherc0211_piece2012_edit_20261008",
                  zarr=str(SRC / 'piece2012_edit_l21.zarr' / '0'),
                  deep_zarr=str(SRC / 'piece2012_edit_l81.zarr' / '0'), deep_mid=40,
                  back_zarr=str(SRC / 'piece2012_edit_back_l21.zarr' / '0'),
                  tifxyz=str(SEG), tifxyz_grid='node (r, c) = sheet UV (1475487 + c, 1 + r): the canvas pixel corners',
                  fragments=[dict(piece=2012, line=0, page=[0, 0, ww, hh], crop=[0, 0, ww, hh], source=[0, 0, ww, hh])],
                  page_box=[0, 0, ww, hh], labels_from=dict(region=LINE, dx=DX, dy=DY),
                  built_utc=I.now_utc())
    I.write_json(out / 'region.json', region)
    # line09's current labels on the canvas
    ws = R.ws_dir()
    reg9 = {r['name']: r for r in R.ws_regions(ws)}[LINE]
    edits = I.load_edits(ws / 'labels' / f'{LINE}_edits.jsonl')
    cls9 = LG.replay_fast(edits, (reg9['height'], reg9['width']))
    valid9 = np.asarray(Image.open(reg9['path'] / 'valid.png')) > 0
    pos9, neg9 = LG.labels_fast(cls9, valid9)
    hcut, wcut = min(hh, reg9['height'] - DY), min(ww, reg9['width'] - DX)
    cls = np.zeros((hh, ww), np.uint8)
    pos = np.zeros((hh, ww), bool)
    neg = np.zeros((hh, ww), bool)
    cls[:hcut, :wcut] = cls9[DY:DY + hcut, DX:DX + wcut]
    pos[:hcut, :wcut] = pos9[DY:DY + hcut, DX:DX + wcut]
    neg[:hcut, :wcut] = neg9[DY:DY + hcut, DX:DX + wcut]
    pos &= rendered
    neg &= rendered
    np.savez_compressed(out / 'labels.npz', cls=cls, pos=pos, neg=neg)
    I.write_json(out / 'labels.json', dict(from_region=LINE, dx=DX, dy=DY, line09_strokes=len(edits), built_utc=I.now_utc(),
                                           ink_px=int(pos.sum()), background_px=int(neg.sum()),
                                           painted_notink_px=int(((cls == 2) & rendered).sum()),
                                           unsure_px=int(((cls == 3) & rendered).sum())))
    print(f'{NAME}: {ww} x {hh}, rendered {int(rendered.sum()):,} px; labels ink {int(pos.sum()):,} / background '
          f'{int(neg.sum()):,} / unsure {int(((cls == 3) & rendered).sum()):,} px', flush=True)
    if not maps:
        return out
    dev = I.device()
    for run in runs:
        mp = ws / 'finetune' / run / 'PHerc0211' / 'fold_all' / 'model.pth'
        t0 = time.time()
        m = F.load_model(mp, dev)[0]
        m.eval()
        prob = R.predict(m, vol, 0, hh, 0, ww, dev)
        a = np.clip(np.rint(prob * 255), 0, 255).astype(np.uint8)
        a[~rendered] = 0
        p = out / 'ft_maps' / f'{NAME}_k+00_ftall-{run}_readerv2bq.tif'
        tmp = p.with_suffix('.partial')
        tifffile.imwrite(tmp, a, compression='zlib')
        os.replace(tmp, p)
        I.E.write_map_evidence(p, region, [[0, 0, ww, hh]], rendered, np.zeros_like(rendered),
                              mp, I.E.sha256(mp), source_stamp)
        print(f'{run}: map on the exemplar in {time.time() - t0:.0f}s ({p.name}); share >= .5 of papyrus '
              f'{100 * float((a[rendered] >= 128).mean()):.1f}%', flush=True)
        del m
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--audit')
    ap.add_argument('--runs', default='r25')
    ap.add_argument('--no-maps', action='store_true')
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT / 'scripts/ink'))
    import inkinf as I
    audit = Path(a.audit) if a.audit else I.R.ws_dir() / 'audit'
    build(audit, [r for r in a.runs.split(',') if r], maps=not a.no_maps)


if __name__ == '__main__':
    main()
