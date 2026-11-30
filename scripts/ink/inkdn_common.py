"""Shared helpers of the ink label denoiser lane (configs/ink/ink_denoise.json; plan 2026-10-01).

Paths, config, logging, GPU pinning (BEFORE torch or readerv2_annotate is imported), uint8 map IO, PNG previews
and run receipts. Analysis/ML side: Python (user 2026-09-29).
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/ink/ink_denoise.json'
sys.path.insert(0, str(ROOT / 'scripts'))
import toolchain_env as TE  # noqa: E402  -- this machine: the venv, *.local.json configs, tool names
PY = TE.venv_python()
sys.path.insert(0, str(ROOT / 'scripts/ink'))


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def read_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def _np_default(o):
    """json fallback for numpy scalars and arrays (np.bool_ from comparisons, np.float32 means, ...)."""
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f'Object of type {type(o).__name__} is not JSON serializable')


def write_json(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.part')
    tmp.write_text(json.dumps(obj, indent=1, default=_np_default), encoding='utf-8')
    tmp.replace(p)


def cfg():
    return read_json(CONFIG)


def rel(p):
    """A config path (absolute, or relative to the repo)."""
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def exp_dir(c=None):
    d = rel((c or cfg())['experiment'])
    d.mkdir(parents=True, exist_ok=True)
    return d


def sf21(c=None):
    return read_json(rel((c or cfg())['calibration']['sf21_config']))


def sheet_spec(name, c=None):
    """{layers, mask, geometry, segments} of a calibration window (paths resolved)."""
    s = sf21(c)['sheets'][name]
    return dict(layers=rel(s['layers']), mask=rel(s['mask']), geometry=rel(s['geometry']), segments=s['segments'])


def pin_gpu(c=None):
    """Pin this process to the config's card by UUID (PCI order) BEFORE torch initialises CUDA; readerv2_annotate
    honours RV2A_GPU over its own config's card. INKDN_GPU=<uuid> runs one extra worker on another card (e.g. a
    second maps worker; the unit locks share the work)."""
    g = (c or cfg()).get('gpu') or {}
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    uuid = os.environ.get('INKDN_GPU') or g.get('uuid')
    if uuid:
        os.environ['CUDA_VISIBLE_DEVICES'] = uuid
        os.environ['RV2A_GPU'] = uuid


def device(c=None):
    import torch
    if not torch.cuda.is_available():
        log('no CUDA device: CPU')
        return torch.device('cpu')
    frac = os.environ.get('INKDN_GPU_FRACTION') or ((c or cfg()).get('gpu') or {}).get('fraction')
    if frac:
        torch.cuda.set_per_process_memory_fraction(float(frac), 0)
    return torch.device('cuda')


def read_tif(p):
    import tifffile
    return tifffile.imread(str(p))


def write_u8(p, a):
    """uint8 raster, zlib, tiled when large; written to a .partial name first (never a half-written *.tif)."""
    import tifffile
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    a = np.ascontiguousarray(a, np.uint8)
    tmp = p.with_suffix('.partial')
    kw = dict(compression='zlib')
    if a.ndim == 2 and min(a.shape) >= 512:
        kw['tile'] = (512, 512)
    tifffile.imwrite(tmp, a, **kw)
    tmp.replace(p)
    return p


def prob_to_u8(p):
    return np.clip(np.rint(np.asarray(p, np.float32) * 255.0), 0, 255).astype(np.uint8)


def preview(p, a, max_w=4000, max_h=4000):
    """A viewable PNG of a 2-D array (uint8, or float in [0, 1]) box-downsampled to fit max_w x max_h."""
    from PIL import Image
    a = np.asarray(a)
    if a.dtype != np.uint8:
        a = prob_to_u8(np.nan_to_num(a.astype(np.float32)))
    f = max(1, int(np.ceil(a.shape[1] / max_w)), int(np.ceil(a.shape[0] / max_h)))
    if f > 1:
        h, w = a.shape[0] // f * f, a.shape[1] // f * f
        a = a[:h, :w].reshape(h // f, f, w // f, f).astype(np.float32).mean((1, 3)).astype(np.uint8)
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(str(p))
    return p


def sha256_file(p, limit=None):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        n = 0
        while True:
            b = f.read(1 << 22)
            if not b:
                break
            h.update(b)
            n += len(b)
            if limit and n >= limit:
                break
    return h.hexdigest()


def receipt(path, script, **kw):
    """run.json: the script and config hashes, the time and anything the stage reports."""
    rec = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
               script=str(Path(script).relative_to(ROOT)) if str(script).startswith(str(ROOT)) else str(script),
               script_sha256=sha256_file(script), config=str(CONFIG.relative_to(ROOT)),
               config_sha256=sha256_file(CONFIG), argv=sys.argv[1:], **kw)
    write_json(path, rec)
    return rec
