"""Score an ink checkpoint against the frozen coarse-scan evaluation pack.

  E1  registered human labels on coarse scans: the Hecate experiment's h2x tiles (PHerc0841 x9, 0009B x3, the blind
      0500P2h x3), each a 21-plane crop of the suite's coarse render around a 2048^2 label tile, read at the
      CT-registered position (results/h2x_registration.json; the coarse canvas sits 60-90 um off the fine label
      canvas under plain scaling)
  E2  the Hecate experiment's 46 held-out windows (PHerc0343 x41 = the gate; PHerc0211 x5 = report only, both of its
      label sets are biased), ring labels (lab) and painted-only labels (labp)
  E4  the suite's 113 keV crops (inkch_eval.crops_113: w047 ink, w053 known blank) with a 128 px margin;
      blank_flag_w053 = share of w053 surface at or above the 20th percentile of w047's ink scores (inkch_eval)
Maps go through readerv2_annotate.predict_blocked: the annotator's best-quality path (3 depth windows x the model's
TTA); a checkpoint's declared turn mask is applied there (readerv2_annotate.turn_conditioned).

    python scripts/ink/inkcx_accept.py pack [--out DIR]                 (SPICYBOY: build the pack once)
    python scripts/ink/inkcx_accept.py verify [--pack DIR]
    python scripts/ink/inkcx_accept.py run --pack DIR --gpu G --out DIR [--ref NAME] [--only E1,E2,E4] [--limit N]
                                           name=ckpt [name=ckpt ...]
    python scripts/ink/inkcx_accept.py compare RUN_A RUN_B                (cross-card agreement of two runs)
    python scripts/ink/inkcx_accept.py selftest

--gpu is set as RV2A_GPU before readerv2_annotate is imported: '0' on the worker; a uuid or a PCI-order index on
SPICYBOY (CUDA_DEVICE_ORDER=PCI_BUS_ID: 0 = PRO 4000, 1 = PRO 6000). 'cpu' runs on the CPU.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
DEFAULT_PACK = Path(os.environ.get('INKCX_PACK', ROOT / 'models/main_p30m/holdouts'))
NBIN = 1024
BLOCK = 512
REPS = 2000
TILE = 2048
T113_MARGIN = 128
GATES = dict(e1_ci_low=0.0, e2_point=-0.01, e2_ci_low=-0.03)


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def write_json(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)))
    os.replace(tmp, p)


def read_json(p):
    return json.loads(Path(p).read_text())


# ------------------------------------------------------------------------------------------------- metrics
def hist_of(p, lab):
    """(ink, background) 1024-bin histograms of a probability map over labelled px (lab 1 / 0; -1 ignored)."""
    q = np.clip((np.asarray(p, np.float32) * NBIN).astype(np.int64), 0, NBIN - 1)
    return (np.bincount(q[lab == 1], minlength=NBIN).astype(np.float64),
            np.bincount(q[lab == 0], minlength=NBIN).astype(np.float64))


def auc_hist(P, N):
    """AUC from histograms (ties count half); vectorised over leading axes."""
    P, N = np.asarray(P, np.float64), np.asarray(N, np.float64)
    cn = np.cumsum(N, -1) - N
    num = (P * (cn + 0.5 * N)).sum(-1)
    den = P.sum(-1) * N.sum(-1)
    return np.where(den > 0, num / np.maximum(den, 1e-300), np.nan)


def ap_hist(P, N):
    """Average precision from histograms, thresholds descending; vectorised over leading axes."""
    P, N = np.asarray(P, np.float64), np.asarray(N, np.float64)
    tp = np.cumsum(P[..., ::-1], -1)
    fp = np.cumsum(N[..., ::-1], -1)
    prec = tp / np.maximum(tp + fp, 1e-300)
    rec_step = P[..., ::-1] / np.maximum(P.sum(-1, keepdims=True), 1e-300)
    return (prec * rec_step).sum(-1)


def block_hists(p, lab, block=BLOCK):
    """(nblocks, 2, NBIN) per-block histograms of the labelled px (blocks with no label dropped)."""
    q = np.clip((np.asarray(p, np.float32) * NBIN).astype(np.int64), 0, NBIN - 1)
    H, W = lab.shape
    nbx = (W + block - 1) // block
    ys, xs = np.nonzero(lab >= 0)
    b = (ys // block) * nbx + xs // block
    y = lab[ys, xs].astype(np.int64)
    nb = ((H + block - 1) // block) * nbx
    h = np.bincount((b * 2 + (1 - y)) * NBIN + q[ys, xs], minlength=nb * 2 * NBIN).reshape(nb, 2, NBIN)
    keep = h.sum((1, 2)) > 0
    return h[keep].astype(np.float64)


def paired_bootstrap(A, B, reps=REPS, seed=0):
    """Paired block bootstrap of (B - A) for AP and AUC over aligned block histograms A, B (n, 2, NBIN)."""
    assert A.shape == B.shape, (A.shape, B.shape)
    rng = np.random.default_rng(seed)
    n = len(A)
    wts = rng.multinomial(n, np.full(n, 1.0 / n), size=reps).astype(np.float64)
    out = {}
    for name, f in (('ap', ap_hist), ('auc', auc_hist)):
        a = f(wts @ A[:, 0], wts @ A[:, 1])
        b = f(wts @ B[:, 0], wts @ B[:, 1])
        full_a = float(f(A[:, 0].sum(0), A[:, 1].sum(0)))
        full_b = float(f(B[:, 0].sum(0), B[:, 1].sum(0)))
        d = b - a
        out[name] = dict(ref=full_a, chal=full_b, d=full_b - full_a,
                         ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])
    out['blocks'] = int(n)
    return out


def bilinear_grid(img, ys, xs):
    """Bilinear sample of a 2-D map at the separable grid ys x xs (float px, pixel-centre convention), edges clamped.
    numpy only, so E1 needs no cv2 on the worker."""
    img = np.asarray(img, np.float32)
    H, W = img.shape
    ys = np.clip(np.asarray(ys, np.float64), 0, H - 1)
    xs = np.clip(np.asarray(xs, np.float64), 0, W - 1)
    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    y1, x1 = np.minimum(y0 + 1, H - 1), np.minimum(x0 + 1, W - 1)
    wy = (ys - y0).astype(np.float32)[:, None]
    wx = (xs - x0).astype(np.float32)[None, :]
    top = img[y0][:, x0] * (1 - wx) + img[y0][:, x1] * wx
    bot = img[y1][:, x0] * (1 - wx) + img[y1][:, x1] * wx
    return top * (1 - wy) + bot * wy


def central21(v):
    """The 21 planes centred on the render's middle plane (inkch_eval.bq_windows / hecate_reinvest.koine21)."""
    d = v.shape[0]
    s = min(max(0, d // 2 - 10), d - 21)
    return np.ascontiguousarray(np.asarray(v)[s:s + 21])


def blank_flag(pos47, blank53):
    """inkch_eval.score_model's rule: share of w053 surface at or above the 20th percentile of w047's ink scores."""
    return float((np.asarray(blank53) >= np.percentile(np.asarray(pos47), 20)).mean())


def region_metrics(P, N, recall=0.8):
    """AUC/AP and background at at-least recall; report achieved recall for ties.

    The threshold is specific to this region/model. Missing either class is
    explicit, never silently counted as a zero false-positive rate.
    """
    P, N = np.asarray(P, np.float64), np.asarray(N, np.float64)
    out = dict(ink_px=int(P.sum()), bg_px=int(N.sum()))
    if P.sum() == 0 or N.sum() == 0:
        return dict(out, ap=None, auc=None, fpr80=None, threshold80=None, recall80=None)
    tp, fp = np.cumsum(P[::-1]), np.cumsum(N[::-1])
    j = min(len(P)-1, int(np.searchsorted(tp, recall*P.sum())))
    return dict(out, ap=float(ap_hist(P, N)), auc=float(auc_hist(P, N)),
                fpr80=float(fp[j]/N.sum()), recall80=float(tp[j]/P.sum()),
                threshold80=float((len(P)-1-j)/len(P)))


def verdicts(boot, e4):
    """Pre-registered gates (NOTES.md): E1 pooled AP CI low > 0; E2 PHerc0343 point >= -0.01 and CI low >= -0.03;
    E4 blank flag not above the reference's. Missing parts are 'n/a'."""
    v = {}
    e1 = boot.get('E1')
    v['E1'] = 'n/a' if e1 is None else ('PASS' if e1['ap']['ci'][0] > GATES['e1_ci_low'] else 'FAIL')
    e2 = boot.get('E2_PHerc0343')
    v['E2'] = 'n/a' if e2 is None else (
        'PASS' if e2['ap']['d'] >= GATES['e2_point'] and e2['ap']['ci'][0] >= GATES['e2_ci_low'] else 'FAIL')
    v['E4'] = 'n/a' if e4 is None else ('PASS' if e4['chal'] <= e4['ref'] else 'FAIL')
    return v


# ---------------------------------------------------------------------------------------------------- pack
def stage_pack(out):
    """Build the pack from the Hecate experiment (SPICYBOY): E2 windows from its cache, E1 tiles from the suite's
    coarse renders + human labels + h2x registrations, E4 crops from the suite's 113 keV items."""
    import hecate_reinvest as H
    import inkch_eval as EV
    out = Path(out)
    (out / 'windows').mkdir(parents=True, exist_ok=True)
    (out / 'tiles').mkdir(exist_ok=True)
    (out / 't113').mkdir(exist_ok=True)
    meta = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), host=platform.node(), sources=dict(
        hecate_exp=str(H.EXP), hecate_cache=str(H.CACHE), suite=str(EV.DATA)), windows=[], tiles=[], t113=[])
    # E2: held-out windows
    for w in H.plan()['windows']:
        if w['role'] != 'test':
            continue
        for s in ('ct', 'lab', 'labp'):
            src = H.CACHE / f"{w['id']}_{s}.npy"
            dst = out / 'windows' / src.name
            if not dst.exists():
                dst.write_bytes(src.read_bytes())
        meta['windows'].append(dict(id=w['id'], scroll=w['scroll'], um=w['um']))
    log(f"E2: {len(meta['windows'])} windows")
    # E1: registered hi-res tiles (the h2x set)
    regs = H.registrations()
    for sub, it in H.h2x_sets():
        rec = H.read_json(H.EXP / sub / 'tiles.json')
        seg, obj = it['segment'], it['object']
        if seg not in rec:
            continue
        ink, rev = H.h841_labels(it)
        Hc, Wc = rev.shape
        zlo = EV.open_sv(it)
        sy, sx = Hc / zlo.shape[1], Wc / zlo.shape[2]
        for y, x in rec[seg]['tiles']:
            d = regs[H.reg_key(seg, y, x)]
            M, R = H.H841_MARGIN, H.H2X_RMAX
            a0, b0 = max(0, y - M), max(0, x - M)
            a1, b1 = min(Hc, y + TILE + M), min(Wc, x + TILE + M)
            pad = R + 4 * max(sy, sx)
            r0 = max(0, int(np.floor((a0 - pad + 0.5) / sy - 0.5)) - 2)
            r1 = min(zlo.shape[1], int(np.ceil((a1 + pad + 0.5) / sy - 0.5)) + 3)
            c0 = max(0, int(np.floor((b0 - pad + 0.5) / sx - 0.5)) - 2)
            c1 = min(zlo.shape[2], int(np.ceil((b1 + pad + 0.5) / sx - 0.5)) + 3)
            v21 = central21(zlo[:, r0:r1, c0:c1])
            ly, lx = np.arange(y, y + TILE, dtype=np.float64), np.arange(x, x + TILE, dtype=np.float64)
            lys = ((ly + d['dy'] + 0.5) / sy - 0.5 - r0).astype(np.float32)
            lxs = ((lx + d['dx'] + 0.5) / sx - 0.5 - c0).astype(np.float32)
            lab = np.full((TILE, TILE), -1, np.int8)
            r_, i_ = rev[y:y + TILE, x:x + TILE], ink[y:y + TILE, x:x + TILE]
            lab[r_] = 0
            lab[r_ & i_] = 1
            key = f'{obj}_{H.reg_key(seg, y, x)}'
            np.savez_compressed(out / 'tiles' / f'{key}.npz', v21=v21, lys=lys, lxs=lxs, lab=lab)
            meta['tiles'].append(dict(key=key, object=obj, segment=seg, y=y, x=x, reg=d, sy=sy, sx=sx, r0=r0, c0=c0))
            log(f'E1 tile {key}: crop {v21.shape}, reg ({d["dy"]:+d}, {d["dx"]:+d}) ncc {d["ncc"]:.3f}')
    # E4: 113 keV crops
    for it in EV.items():
        if it['object'] != '113keV':
            continue
        v = EV.open_sv(it)
        valid = EV.valid_mask(v)
        ref = np.asarray(EV.map_on_canvas(it, v.shape[1:]))
        kind = 'w047' if 'w047' in it['segment'] else 'w053'
        for k, (y, x) in enumerate(EV.crops_113(it, valid, ref)):
            H_, W_ = valid.shape
            a0, b0 = max(0, y - T113_MARGIN), max(0, x - T113_MARGIN)
            a1, b1 = min(H_, y + TILE + T113_MARGIN), min(W_, x + TILE + T113_MARGIN)
            v21 = central21(v[:, a0:a1, b0:b1])
            sl = (slice(y - a0, y - a0 + min(TILE, H_ - y)), slice(x - b0, x - b0 + min(TILE, W_ - x)))
            np.savez_compressed(out / 't113' / f'{kind}_{k}.npz', v21=v21, sl=np.array([sl[0].start, sl[0].stop,
                                sl[1].start, sl[1].stop]), valid=valid[y:y + TILE, x:x + TILE],
                                ref=ref[y:y + TILE, x:x + TILE].astype(np.uint8))
            meta['t113'].append(dict(key=f'{kind}_{k}', kind=kind, segment=it['segment'], y=y, x=x))
            log(f'E4 crop {kind}_{k}: {v21.shape}')
    files = sorted(p for p in out.rglob('*') if p.is_file() and p.name not in ('manifest.json',))
    meta['files'] = {str(p.relative_to(out)).replace('\\', '/'): sha256(p) for p in files}
    write_json(out / 'manifest.json', meta)
    log(f"pack -> {out}: {len(meta['files'])} files")


def stage_verify(pack=DEFAULT_PACK):
    pack = Path(pack)
    m = read_json(pack / 'manifest.json')
    bad = [k for k, h in m['files'].items() if not (pack / k).exists() or sha256(pack / k) != h]
    if bad:
        raise SystemExit(f'pack {pack}: {len(bad)} files missing or changed, e.g. {bad[:3]}')
    log(f"pack {pack}: {len(m['files'])} files verified")
    return m


# ----------------------------------------------------------------------------------------------------- run
def card_uuid(name):
    """A card's uuid by its machine-file name (configs/machine.local.json wins over configs/machine.json: 'pro6000',
    'pro4000', ...), or None when the name is not a listed card (an index or a uuid is then used as given)."""
    for f in ('machine.local.json', 'machine.json'):
        p = ROOT / 'configs' / f
        if p.exists():
            for g in read_json(p).get('gpus', []):
                if g.get('name') == name:
                    return g.get('uuid')
            break
    return None


def set_gpu(gpu):
    """Pin the card BEFORE readerv2_annotate is imported (its import-time gpu_pin reads RV2A_GPU; an orchestrator
    job keeps the card it was given). gpu: 'cpu', a machine-file card name, a PCI-order index or a uuid."""
    os.environ['RV2A_GPU_FRACTION'] = '0'
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    if gpu == 'cpu':
        os.environ['RV2A_GPU'] = '-1'
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    elif not os.environ.get('ORCH_JOB_ID'):
        pin = card_uuid(str(gpu)) or str(gpu)
        os.environ['RV2A_GPU'] = pin
        os.environ['CUDA_VISIBLE_DEVICES'] = pin


def device_info(dev):
    import torch
    d = dict(host=platform.node(), machine=platform.machine(), python=platform.python_version(), torch=torch.__version__,
             cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version() if dev.type == 'cuda' else None, visible=os.environ.get('CUDA_VISIBLE_DEVICES'))
    if dev.type == 'cuda':
        d['gpu'] = torch.cuda.get_device_name(0)
        d['capability'] = '.'.join(map(str, torch.cuda.get_device_capability(0)))
    else:
        d['gpu'] = 'cpu'
    return d


def model_map(model, ct, dev):
    import readerv2_annotate as RA
    ct = np.asarray(ct)
    return RA.predict_blocked(model, ct, 0, ct.shape[1], 0, ct.shape[2], dev, False)


def members_of(ckpt):
    """The member checkpoints of a model spec: one path, or several joined by '+' (a map-level ensemble), each
    with an optional '*weight' (see weights_of)."""
    return [Path(x.partition('*')[0]) for x in str(ckpt).split('+') if x]


def weights_of(ckpt):
    """The members' weights (positive; 1 where a member names none), normalised to sum 1."""
    ws = []
    for x in str(ckpt).split('+'):
        if not x:
            continue
        wt = x.partition('*')[2]
        w = float(wt) if wt else 1.0
        if not w > 0:
            raise SystemExit(f'an ensemble weight must be positive, got {x!r}')
        ws.append(w)
    tot = sum(ws)
    return [w / tot for w in ws]


def ensemble_sha(paths, weights=None):
    """One member's sha256; an equal-weight ensemble's = the sha256 of the members' sha256s joined by '+'; a weighted
    one's joins 'sha*weight' (order-sensitive)."""
    shas = [sha256(q) for q in paths]
    if len(shas) == 1:
        return shas[0]
    import hashlib
    weights = weights or [1.0 / len(paths)] * len(paths)
    equal = all(abs(w - 1.0 / len(paths)) < 1e-9 for w in weights)
    key = '+'.join(shas) if equal else '+'.join(f'{s}*{w:.6f}' for s, w in zip(shas, weights))
    return hashlib.sha256(key.encode()).hexdigest()


def mean_maps(maps, weights=None):
    """The members' maps averaged with their weights (float32); one map comes back as it is."""
    if len(maps) == 1:
        return maps[0]
    weights = weights or [1.0 / len(maps)] * len(maps)
    out = np.zeros_like(maps[0], dtype=np.float32)
    for m, w in zip(maps, weights):
        out += np.asarray(m, dtype=np.float32) * np.float32(w)
    return out


def score_model(name, ckpt, pack, man, dev, parts, limit, maps_dir, patch=None):
    """All maps and scores of one checkpoint -- or of a '+'-joined ensemble, each member read with its own turn
    mask and their maps averaged; block histograms kept for the paired bootstraps."""
    import readerv2_annotate as RA
    paths, weights = members_of(ckpt), weights_of(ckpt)
    loaded = [RA.F.load_model(q, dev) for q in paths]
    models = [m for m, _, _ in loaded]
    import ink_context as IC
    for m in models:
        if patch is not None:
            m.ink_patch = IC.validate_patch(patch)
        m.eval()
    tm = [getattr(m, 'turn_mask', None) for m in models]
    res = dict(ckpt=str(ckpt), sha256=ensemble_sha(paths, weights), info=' + '.join(str(i) for _, _, i in loaded),
               turn_mask=tm[0] if len(tm) == 1 else tm, patches=[IC.geometry(m)[0] for m in models],
               inference_patch_override=patch,
               members=[dict(ckpt=str(q), sha256=sha256(q), weight=w) for q, w in zip(paths, weights)] if len(paths) > 1 else None)

    def model_map_e(ct):
        return mean_maps([model_map(m, ct, dev) for m in models], weights)
    blocks = {}
    t0 = time.time()
    if 'E2' in parts:
        acc = {}
        res['E2_regions'] = {}
        for k, w in enumerate(man['windows'][:limit] if limit else man['windows']):
            ct = np.load(pack / 'windows' / f"{w['id']}_ct.npy", mmap_mode='r')
            lab = np.load(pack / 'windows' / f"{w['id']}_lab.npy")
            labp = np.load(pack / 'windows' / f"{w['id']}_labp.npy")
            p = np.clip(model_map_e(ct), 0, 1)
            np.save(maps_dir / f"E2_{w['id']}.npy", np.round(p * 255).astype(np.uint8))
            for kind, L in (('ring', lab), ('painted', labp)):
                P_, N_ = hist_of(p, L)
                if kind == 'ring':
                    res['E2_regions'][w['id']] = region_metrics(P_, N_)
                a = acc.setdefault((w['scroll'], kind), [np.zeros(NBIN), np.zeros(NBIN)])
                a[0] += P_
                a[1] += N_
            blocks.setdefault(f"E2_{w['scroll']}", []).append(block_hists(p, lab))
        res['E2'] = {f'{s}_{kind}': dict(ap=float(ap_hist(*v)), auc=float(auc_hist(*v)), ink_px=int(v[0].sum()),
                                         bg_px=int(v[1].sum())) for (s, kind), v in acc.items()}
        log(f"{name} E2: " + ', '.join(f"{k} AP {v['ap']:.4f}" for k, v in sorted(res['E2'].items())))
    if 'E1' in parts:
        acc = {}
        regions = {}
        for t in (man['tiles'][:limit] if limit else man['tiles']):
            z = np.load(pack / 'tiles' / f"{t['key']}.npz")
            m = np.clip(model_map_e(z['v21']), 0, 1)
            p = bilinear_grid(m, z['lys'], z['lxs'])
            np.save(maps_dir / f"E1_{t['key']}.npy", np.round(p * 255).astype(np.uint8))
            P_, N_ = hist_of(p, z['lab'])
            rkey = f"{t['object']}/{t['segment']}"
            h = regions.setdefault(rkey, [np.zeros(NBIN), np.zeros(NBIN)])
            h[0] += P_
            h[1] += N_
            for key in (t['object'], 'pooled'):
                a = acc.setdefault(key, [np.zeros(NBIN), np.zeros(NBIN)])
                a[0] += P_
                a[1] += N_
            blocks.setdefault('E1', []).append(block_hists(p, z['lab']))
        res['E1'] = {k: dict(ap=float(ap_hist(*v)), auc=float(auc_hist(*v))) for k, v in acc.items()}
        res['E1_regions'] = {k: region_metrics(*v) for k, v in regions.items()}
        log(f"{name} E1: " + ', '.join(f"{k} AP {v['ap']:.4f} AUC {v['auc']:.4f}" for k, v in sorted(res['E1'].items())))
    if 'E1447' in parts:
        from inkcx_infer import open_layers, predict_canvas
        import tifffile
        res['E1447'] = {}
        if not man.get('pherc1447'):
            raise ValueError('E1447 requested but the evaluation pack has no PHerc1447 entries')
        for t in man['pherc1447']:
            vol = open_layers(pack / t['layers'])
            if t.get('input_order') == 'reverse_central21_before_mask':
                vol = np.ascontiguousarray(central21(vol)[::-1])
            elif t.get('input_order') not in (None, 'as_stored'):
                raise ValueError(f"Unknown PHerc1447 input order: {t['input_order']}")
            lab = np.load(pack / t['labels'])
            for reverse in (False, True):
                p = mean_maps([predict_canvas(m, vol, dev, windows='bq', reverse=reverse) for m in models], weights)
                key = t['id'] + ('_reverse' if reverse else '')
                tifffile.imwrite(maps_dir / f'E1447_{key}.tif', p.astype(np.float32), compression='zlib')
                res['E1447'][key] = region_metrics(*hist_of(p, lab))
                if not reverse:
                    blocks['E1447_'+t['id']] = [block_hists(p, lab)]
                log(f"{name} E1447 {key}: {res['E1447'][key]}")
    if 'E4' in parts:
        pos, neg, blank = [], [], []
        for c in man['t113']:
            z = np.load(pack / 't113' / f"{c['key']}.npz")
            a, b, cc, d = z['sl']
            p = np.clip(model_map_e(z['v21']), 0, 1)[a:b, cc:d]               # the crop's 2048^2 interior
            np.save(maps_dir / f"E4_{c['key']}.npy", np.round(p * 255).astype(np.uint8))
            valid, ref = z['valid'][:p.shape[0], :p.shape[1]], z['ref'][:p.shape[0], :p.shape[1]]
            if c['kind'] == 'w047':
                pos.append(p[valid & (ref >= 128)])
                neg.append(p[valid & (ref <= 40)])
            else:
                blank.append(p[valid])
        if pos and blank:
            P_ = np.concatenate(pos)
            N_ = np.concatenate(neg)
            hp, hn = (np.bincount(np.clip((v * NBIN).astype(np.int64), 0, NBIN - 1), minlength=NBIN).astype(np.float64)
                      for v in (P_, N_))
            res['E4'] = dict(auc78_w047=float(auc_hist(hp, hn)), blank_flag_w053=blank_flag(P_, np.concatenate(blank)))
            log(f"{name} E4: auc78_w047 {res['E4']['auc78_w047']:.4f} blank_flag_w053 {res['E4']['blank_flag_w053']:.4f}")
    res['seconds'] = round(time.time() - t0, 1)
    del models, loaded
    return res, {k: np.concatenate(v) for k, v in blocks.items()}


def bootstraps(blocks, res, ref):
    """({name: {part: paired bootstrap of name - ref}}, {name: verdicts}) for every scored model but ref; res = the
    run's per-model results (E4's blank flags)."""
    boot, verd = {}, {}
    for name in blocks:
        if name == ref:
            continue
        b = {}
        for key in sorted(set(blocks[ref]) & set(blocks[name])):
            b[key] = paired_bootstrap(blocks[ref][key], blocks[name][key])
        e4 = None
        if 'E4' in res.get(ref, {}) and 'E4' in res.get(name, {}):
            e4 = dict(ref=res[ref]['E4']['blank_flag_w053'], chal=res[name]['E4']['blank_flag_w053'])
        boot[name], verd[name] = b, verdicts(b, e4)
        log(f'{name} vs {ref}: ' + ', '.join(f"{k} dAP {v['ap']['d']:+.4f} [{v['ap']['ci'][0]:+.4f}, {v['ap']['ci'][1]:+.4f}]"
                                             for k, v in b.items()) + f" -> {verd[name]}")
    return boot, verd


def stage_run(pack, gpu, out, models, ref=None, parts=('E1', 'E2', 'E4'), limit=None, vs=()):
    set_gpu(gpu)
    import torch
    pack, out = Path(pack), Path(out)
    man = stage_verify(pack)
    dev = torch.device('cuda' if gpu != 'cpu' and torch.cuda.is_available() else 'cpu')
    if gpu != 'cpu' and dev.type != 'cuda':
        raise SystemExit(f'--gpu {gpu}: no CUDA device visible (CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES")}); '
                         'refusing to run on the CPU')
    run = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), device=device_info(dev), pack=str(pack),
               pack_manifest_sha=sha256(pack / 'manifest.json'), parts=list(parts), limit=limit, models={}, boot={},
               verdicts={})
    log(f"run on {run['device']['gpu']} ({run['device']['host']}), parts {parts}")
    blocks = {}
    for name, ckpt in models:
        maps_dir = out / 'maps' / name
        maps_dir.mkdir(parents=True, exist_ok=True)
        run['models'][name], blocks[name] = score_model(name, ckpt, pack, man, dev, parts, limit, maps_dir)
        write_json(out / 'run.json', run)
    if ref and ref in blocks:
        run['boot'], run['verdicts'] = bootstraps(blocks, run['models'], ref)
    for v_ in vs:                   # extra references (an A/B against a sweep's winner): bootstraps, no gate verdicts
        if v_ in blocks and v_ != ref:
            run.setdefault('boot_vs', {})[v_] = bootstraps(blocks, run['models'], v_)[0]
    write_json(out / 'run.json', run)
    log(f'run -> {out / "run.json"}')
    return run


def stage_compare(a, b, tol_px=2, tol_metric=0.002):
    """Cross-card agreement of two runs of the same checkpoints on the same pack: per map the max |dp| (grey levels)
    and the share of px within tol_px; per metric the |delta|. Passes when 99.9% of px are within tol_px in every map
    and every metric is within tol_metric (NOTES.md portability rule)."""
    A, B = read_json(Path(a) / 'run.json'), read_json(Path(b) / 'run.json')
    rep = dict(a=A['device'], b=B['device'], maps={}, metrics={}, missing_maps=[], ok=True)
    for name in sorted(set(A['models']) & set(B['models'])):
        left, right = (Path(root) / 'maps' / name for root in (a, b))
        keys_a = {p.name for p in left.glob('*.npy')}
        keys_b = {p.name for p in right.glob('*.npy')}
        rep['missing_maps'].extend(f'{name}/{key}' for key in sorted(keys_a ^ keys_b))
        if not keys_a or keys_a != keys_b:
            rep['ok'] = False
        for key in sorted(keys_a & keys_b):
            pa, pb = left / key, right / key
            x, y = np.load(pa).astype(np.int16), np.load(pb).astype(np.int16)
            d = np.abs(x - y)
            share = float((d <= tol_px).mean())
            rep['maps'][f'{name}/{pa.stem}'] = dict(max=int(d.max()), share_within=share)
            rep['ok'] &= share >= 0.999
        for part in ('E1', 'E2', 'E4'):
            ma, mb = A['models'][name].get(part, {}), B['models'][name].get(part, {})
            for k in sorted(set(ma) & set(mb)):
                va, vb = ma[k], mb[k]
                for m in (('ap', 'auc') if isinstance(va, dict) else (None,)):
                    xa = va[m] if m else va
                    xb = vb[m] if m else vb
                    if isinstance(xa, (int, float)) and isinstance(xb, (int, float)):
                        dd = abs(xa - xb)
                        rep['metrics'][f'{name}/{part}/{k}' + (f'/{m}' if m else '')] = dd
                        rep['ok'] &= dd <= tol_metric
    rep['ok'] = bool(rep['ok'] and rep['maps'] and rep['metrics'])
    worst = max(rep['metrics'].values()) if rep['metrics'] else 0.0
    log(f"compare {a} vs {b}: {len(rep['maps'])} maps, min share within {tol_px} = "
        f"{min((v['share_within'] for v in rep['maps'].values()), default=1):.5f}, worst metric |d| {worst:.4f} -> "
        f"{'PASS' if rep['ok'] else 'FAIL'}")
    return rep


# ------------------------------------------------------------------------------------------------ selftest
def selftest():
    sys.path.insert(0, str(ROOT / 'scripts'))
    import selftest_scratch as SS
    ok = 0
    # metrics: a perfect map scores AP 1 / AUC 1, a constant map AUC .5, AP = prevalence
    lab = np.full((64, 64), -1, np.int8)
    lab[:32] = 0
    lab[32:, :16] = 1
    perfect = (lab == 1).astype(np.float32)
    P_, N_ = hist_of(perfect, lab)
    assert abs(ap_hist(P_, N_) - 1) < 1e-9 and abs(auc_hist(P_, N_) - 1) < 1e-9
    P_, N_ = hist_of(np.full((64, 64), .4, np.float32), lab)
    assert abs(auc_hist(P_, N_) - .5) < 1e-9 and abs(ap_hist(P_, N_) - 512 / (512 + 2048)) < 1e-9
    ok += 1
    # bootstrap: identical maps -> d = 0 with a zero CI; a better map -> positive d
    rng = np.random.default_rng(1)
    lab2 = np.where(rng.random((1024, 1024)) < .1, 1, 0).astype(np.int8)
    noisy = np.clip(lab2 * .3 + rng.random((1024, 1024)) * .7, 0, 1)
    good = np.clip(lab2 * .6 + rng.random((1024, 1024)) * .4, 0, 1)
    A, B = block_hists(noisy, lab2), block_hists(good, lab2)
    same = paired_bootstrap(A, A, reps=200)
    assert same['ap']['d'] == 0 and same['ap']['ci'] == [0.0, 0.0]
    better = paired_bootstrap(A, B, reps=200)
    assert better['ap']['d'] > 0 and better['ap']['ci'][0] > 0, better
    ok += 1
    # bilinear grid = exact bilinear of a ramp (and cv2.remap within its 1/32 px fixed point, when present)
    ramp = np.add.outer(np.arange(50, dtype=np.float32) * 2, np.arange(60, dtype=np.float32))
    ys, xs = np.linspace(.3, 48.2, 37), np.linspace(.7, 57.9, 41)
    g = bilinear_grid(ramp, ys, xs)
    assert np.abs(g - np.add.outer(ys * 2, xs)).max() < 1e-4
    try:
        import cv2
        my, mx = np.meshgrid(ys.astype(np.float32), xs.astype(np.float32), indexing='ij')
        r = cv2.remap(ramp, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        assert np.abs(r - g).max() < 0.1
    except ImportError:
        pass
    ok += 1
    # central21, blank flag, verdicts
    assert central21(np.zeros((28, 2, 2)) + np.arange(28)[:, None, None])[0, 0, 0] == 4
    assert central21(np.zeros((21, 2, 2)) + np.arange(21)[:, None, None])[10, 0, 0] == 10
    assert abs(blank_flag(np.linspace(0, 1, 101), [0.1, 0.3, 0.9, 0.95]) - 0.75) < 1e-9
    good_b = dict(E1=dict(ap=dict(d=.05, ci=[.01, .09])), E2_PHerc0343=dict(ap=dict(d=-.005, ci=[-.02, .01])))
    assert verdicts(good_b, dict(ref=.3, chal=.2)) == dict(E1='PASS', E2='PASS', E4='PASS')
    bad_b = dict(E1=dict(ap=dict(d=.05, ci=[-.01, .09])), E2_PHerc0343=dict(ap=dict(d=-.02, ci=[-.04, .0])))
    assert verdicts(bad_b, dict(ref=.3, chal=.31)) == dict(E1='FAIL', E2='FAIL', E4='FAIL')
    assert verdicts({}, None) == dict(E1='n/a', E2='n/a', E4='n/a')
    # ensembles: '+'-joined specs split into members, the sha is a function of the members' shas (order-sensitive),
    # the maps are averaged
    with SS.scratch('inkcx_accept_ens') as de:
        (de / 'a.pth').write_bytes(b'aaa')
        (de / 'b.pth').write_bytes(b'bbb')
        spec = f'{de / "a.pth"}+{de / "b.pth"}'
        assert [q.name for q in members_of(spec)] == ['a.pth', 'b.pth'] and members_of(de / 'a.pth') == [de / 'a.pth']
        assert ensemble_sha([de / 'a.pth']) == sha256(de / 'a.pth')
        assert ensemble_sha([de / 'a.pth', de / 'b.pth']) != ensemble_sha([de / 'b.pth', de / 'a.pth'])
        assert len(ensemble_sha(members_of(spec))) == 64
        mm = mean_maps([np.full((2, 2), 0.2, np.float32), np.full((2, 2), 0.6, np.float32)])
        assert mm.dtype == np.float32 and abs(float(mm[0, 0]) - 0.4) < 1e-6 and mean_maps([mm]) is mm
        wspec = f'{de / "a.pth"}*1+{de / "b.pth"}*3'
        assert [q.name for q in members_of(wspec)] == ['a.pth', 'b.pth'] and [round(w, 6) for w in weights_of(wspec)] == [0.25, 0.75]
        assert weights_of(spec) == [0.5, 0.5] and weights_of(de / 'a.pth') == [1.0]
        assert ensemble_sha(members_of(wspec), weights_of(wspec)) != ensemble_sha(members_of(spec))
        assert ensemble_sha(members_of(spec), [0.5, 0.5]) == ensemble_sha(members_of(spec))
        wm = mean_maps([np.full((2, 2), 0.2, np.float32), np.full((2, 2), 0.6, np.float32)], [0.25, 0.75])
        assert abs(float(wm[0, 0]) - 0.5) < 1e-6
        try:
            weights_of(f'{de / "a.pth"}*0+{de / "b.pth"}')
            raise AssertionError('a zero weight was accepted')
        except SystemExit:
            pass
    # bootstraps against any scored model: the reference itself is left out, E4 only when both have it
    bl = dict(r=dict(E1=A), a=dict(E1=B), b=dict(E1=A))
    res = dict(r=dict(E4=dict(blank_flag_w053=.3)), a=dict(E4=dict(blank_flag_w053=.2)), b={})
    bo, ve = bootstraps(bl, res, 'r')
    assert set(bo) == {'a', 'b'} and bo['a']['E1']['ap']['d'] > 0 and bo['b']['E1']['ap']['d'] == 0
    assert ve['a']['E4'] == 'PASS' and ve['b']['E4'] == 'n/a'
    assert set(bootstraps(bl, res, 'a')[0]) == {'r', 'b'}
    ok += 1
    # manifest: verify passes on an intact pack and rejects a changed file; compare flags a map difference
    with SS.scratch('inkcx_accept') as d:
        (d / 'windows').mkdir()
        np.save(d / 'windows' / 'w_ct.npy', np.zeros((3, 4, 4), np.uint8))
        man = dict(windows=[], tiles=[], t113=[], files={'windows/w_ct.npy': sha256(d / 'windows' / 'w_ct.npy')})
        write_json(d / 'manifest.json', man)
        stage_verify(d)
        np.save(d / 'windows' / 'w_ct.npy', np.ones((3, 4, 4), np.uint8))
        try:
            stage_verify(d)
            raise AssertionError('a changed file passed verify')
        except SystemExit:
            pass
        for run, val in (('ra', 100), ('rb', 103)):
            (d / run / 'maps' / 'm').mkdir(parents=True)
            np.save(d / run / 'maps' / 'm' / 'E2_w.npy', np.full((10, 10), val, np.uint8))
            write_json(d / run / 'run.json', dict(device={}, models={'m': {'E2': {'x_ring': dict(ap=.5, auc=.8)}}}))
        rep = stage_compare(d / 'ra', d / 'rb')
        assert not rep['ok'] and rep['maps']['m/E2_w']['max'] == 3
        np.save(d / 'rb' / 'maps' / 'm' / 'E2_w.npy', np.full((10, 10), 101, np.uint8))
        assert stage_compare(d / 'ra', d / 'rb')['ok']
    ok += 1
    print(f'inkcx_accept selftest: {ok} groups passed')


def main():
    a = sys.argv[1:]
    cmd = a[0] if a else 'selftest'

    def opt(flag, default=None):
        return a[a.index(flag) + 1] if flag in a else default
    if cmd == 'pack':
        stage_pack(Path(opt('--out', str(ROOT / 'output/ink/eval_pack'))))
    elif cmd == 'verify':
        stage_verify(Path(opt('--pack', str(DEFAULT_PACK))))
    elif cmd == 'run':
        models = [tuple(x.split('=', 1)) for x in a[1:] if '=' in x and not x.startswith('--')]
        flags_with_values = {'--pack', '--gpu', '--out', '--ref', '--only', '--limit', '--vs'}
        models = [m for m in models if m[0] not in flags_with_values]
        if not models:
            models = [('main_p30m', str(ROOT / 'models/main_p30m/model.pth'))]
        stage_run(Path(opt('--pack', str(DEFAULT_PACK))), opt('--gpu', '0'), Path(opt('--out', 'output/ink/evaluation')), models, opt('--ref'),
                  tuple(opt('--only', 'E1,E2,E4').split(',')), int(opt('--limit')) if opt('--limit') else None,
                  tuple(x for x in opt('--vs', '').split(',') if x))
    elif cmd == 'compare':
        rep = stage_compare(a[1], a[2])
        write_json(Path(a[2]) / f'compare_vs_{Path(a[1]).name}.json', rep)
        if not rep['ok']:
            raise SystemExit(1)
    elif cmd == 'selftest':
        selftest()
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main()
