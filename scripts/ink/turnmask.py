"""Own-turn mask for ink readers: blank the NEXT TURN's material in a depth stack before the reader sees it.

Why (2026-10-12, D:/vesuvius/experiments/2026-10-12_pherc0211_turn_ghost_ink): on PHerc0211 the readers take texture
from the next inner turn's verso, which sits 5-10 vox inward of the surface and inside their 17-layer view. Swapping
those layers for the same layers 320 px away moves a quarter of the forward paint, and the reversed stack's lattice
follows them. A reader that only sees its own turn cannot paint another turn's texture.

The mask is per pixel, from the stack's own depth profile, so it needs no neighbouring mesh (the training corpus has
none) and runs identically in training and inference. Layer index k runs inward; kc is the surface layer.
  - smooth the profile over 3 layers; the CREST = the densest layer in [kc - 4, kc + 3] (the own sheet)
  - INWARD: the trough = the lowest layer in (crest, crest + 9]; when it lies >= MIN_GAP grey below the crest and the
    profile then RISES >= MIN_RISE above it within 8 layers, the next turn starts where it has climbed half way:
    every layer from (that layer - 1) inward is the other turn
  - OUTWARD, the same with the stricter MIN_GAP_OUT: the fibre-layer seam inside our own sheet is a shallow dip
    (measured on PHerc0211: seams ~33 grey deep, inter-turn gaps ~74), and our own verso must stay
  - the masked layers are filled with that pixel's trough level plus noise (NOISE grey): "the gap continues"
Only the central 21 layers (kc +- 10) enter the rule, the inference renders' depth, so training on the 28-layer
corpus and reading 21-layer renders decide alike.

    python/.venv/Scripts/python.exe -u scripts/ink/turnmask.py selftest
"""
from __future__ import annotations

import math
import re

import numpy as np

HALF = 10            # the rule sees kc - HALF .. kc + HALF
CREST_LO, CREST_HI = -4, 3
TROUGH_REACH = 9
RISE_REACH = 8
MIN_GAP = 25.0       # grey: crest - trough for an inner gap (calibrated on PHerc0211 cand5 + PHerc0139 w025)
MIN_GAP_OUT = 60.0   # deeper than a fibre seam (45 still cut our own verso on 15-21% of PHerc0211 px)
MIN_RISE = 25.0      # grey: the next turn's rise above the trough
MIN_RISE_FRAC = 0.5  # ... and back at least half way to our crest: papyrus, not a faint bump in the gap
KEEP_IN = 3          # never mask within KEEP_IN layers inward of the crest: our recto face and the near gap stay
OUT_TROUGH_MIN = 5   # the outer gap lies beyond our own verso half: search from crest - OUT_TROUGH_MIN outward
NOISE = 4.0
CAP_IN = 6           # MODE 'cap' (TM2): with no gap in reach, nothing beyond crest + CAP_IN is shown
SURF_IN = 0          # > 0: never mask a layer inward of the SURFACE closer than kc + SURF_IN (the profile rule's cut is
SURF_OUT = 0         # anchored to the crest, which sits up to 4 layers outward); SURF_OUT the same outward. 0 = off
SCAP_OUT = 0         # > 0 (2026-10-13, PHerc0211 cand5's interline gutters): every layer k <= kc - SCAP_OUT is the other
#                      turn's too, whatever the profile says -- a cap anchored to the SURFACE. The crest sits ~1 layer out
#                      (<= -2 on 44% of cand5's px) and the outward trough is searched 5..9 beyond it, so the crest-
#                      anchored rule left the outer turn's recto (6-10 layers out) in view; its text, out of step with
#                      ours, painted the gutters. 0 = off (every checkpoint before TM3RO)
CAP_OUT = 8          # MODE 'cap2' (TM3): the same outward -- nothing beyond crest - CAP_OUT (our verso face sits ~5-6 out).
#                      models/TM3 was trained with this default and its checkpoint does not list it: its reads take
#                      it from ERA_20261012 (check_declaration), never from here
MODES = ('rise', 'cap', 'cap2')
NOISE_KINDS = ('rng', 'hash')
# Every constant the rule reads. A checkpoint's declaration records all of them (declaration()), and a declared value
# wins over the module's: changing a default here never changes what an existing checkpoint reads.
DEFAULTS = dict(HALF=HALF, CREST_LO=CREST_LO, CREST_HI=CREST_HI, TROUGH_REACH=TROUGH_REACH, RISE_REACH=RISE_REACH,
                MIN_GAP=MIN_GAP, MIN_GAP_OUT=MIN_GAP_OUT, MIN_RISE=MIN_RISE, MIN_RISE_FRAC=MIN_RISE_FRAC,
                KEEP_IN=KEEP_IN, OUT_TROUGH_MIN=OUT_TROUGH_MIN, NOISE=NOISE, CAP_IN=CAP_IN, CAP_OUT=CAP_OUT,
                SURF_IN=SURF_IN, SURF_OUT=SURF_OUT, SCAP_OUT=SCAP_OUT, MODE='rise', NOISE_KIND='rng')
# The constants TM0-TM3 were trained with (2026-10-12). Their declarations list only some keys; check_declaration's
# shim fills the rest from THIS frozen literal, never from DEFAULTS (which may move).
ERA_20261012 = dict(HALF=10, CREST_LO=-4, CREST_HI=3, TROUGH_REACH=9, RISE_REACH=8, MIN_GAP=25.0, MIN_GAP_OUT=60.0,
                    MIN_RISE=25.0, MIN_RISE_FRAC=0.5, KEEP_IN=3, OUT_TROUGH_MIN=5, NOISE=4.0, CAP_IN=6, CAP_OUT=8,
                    SURF_IN=0, SURF_OUT=0, SCAP_OUT=0, MODE='rise', NOISE_KIND='rng')
# Constants added AFTER the v2 schema, with the value that reproduces the rule as it was before them: a v2 declaration
# written earlier lacks them and reads with these (check_declaration's added-key shim). Every constant added later goes
# here with its "off" value, or every older checkpoint stops loading (2026-10-13 00:52: TM3L / TM3R vs SURF_*).
ADDED_AFTER_V2 = dict(SURF_IN=0, SURF_OUT=0, SCAP_OUT=0)
MODULE = 'scripts/ink/turnmask.py'
SCHEMA = 'turn-mask-v2'
ORDER = ('mask the full depth-layer stack (surface = layer kc) before any z-window is cut; reverse after masking; a '
         'view that is already masked is never masked again')
HASH_SEED = 0x2F6B3C1D   # fixed for good: with NOISE_KIND 'hash' a fill value is a function of the voxel's position only


def _smooth3(P):
    out = P.copy()
    out[1:-1] = (P[:-2] + P[1:-1] + P[2:]) / 3.0
    return out


def resolve(params=None, base=None):
    """Every constant of the rule: base (DEFAULTS) updated by params. An unknown key raises: a typo must never read
    silently with the default."""
    p = dict(DEFAULTS if base is None else base)
    for k, v in (params or {}).items():
        if k not in DEFAULTS:
            raise ValueError(f'turn mask: unknown parameter {k!r}')
        p[k] = v
    if p['MODE'] not in MODES or p['NOISE_KIND'] not in NOISE_KINDS:
        raise ValueError(f"turn mask: MODE {p['MODE']!r} / NOISE_KIND {p['NOISE_KIND']!r}")
    return p


def declaration(params=None, kc=10, depth=21):
    """What a checkpoint trained on turn-masked stacks stores as payload['turn_mask']: every constant (resolved), the
    stack geometry and the order of operations. Readers take it through check_declaration."""
    return dict(schema=SCHEMA, module=MODULE, kc=int(kc), depth=int(depth), params=resolve(params), order=ORDER)


def check_declaration(decl):
    """A checkpoint's payload['turn_mask'] -> dict(kc, depth, params (complete), shim (the keys filled), schema), or
    None for an unmasked checkpoint. A v2 declaration must be complete. The TM3 shim: a declaration of the TM0-TM3 era
    (no schema; kc as text; only some keys) gets its missing keys from ERA_20261012, so TM3 reads exactly as trained
    whatever DEFAULTS become. Another module, an unknown key or schema, or an incomplete v2 declaration raises."""
    if not decl:
        return None
    if not isinstance(decl, dict) or decl.get('module', MODULE) != MODULE:      # no module named: this one (the era
        raise ValueError(f'turn mask declaration from another module: {str(decl)[:200]}')   # form, and test stubs)
    p = dict(decl.get('params') or {})
    unknown = sorted(set(p) - set(DEFAULTS))
    if unknown:
        raise ValueError(f'turn mask declaration has unknown parameters {unknown}')
    if decl.get('schema') == SCHEMA:
        missing = sorted(set(DEFAULTS) - set(p))
        late = [k for k in missing if k in ADDED_AFTER_V2]          # written before these constants existed
        if len(late) != len(missing):
            raise ValueError(f'turn mask declaration ({SCHEMA}) is missing {sorted(set(missing) - set(late))}')
        p.update({k: ADDED_AFTER_V2[k] for k in late})
        return dict(kc=int(decl['kc']), depth=int(decl.get('depth', 21)), params=resolve(p), shim=late, schema=SCHEMA)
    if decl.get('schema') is not None:
        raise ValueError(f"turn mask declaration: unknown schema {decl.get('schema')!r}")
    kc, depth = decl.get('kc', 10), int(decl.get('depth', 21))
    if isinstance(kc, str):                              # 'surface layer (10 of 21)'
        m = re.search(r'(\d+)\s+of\s+(\d+)', kc)
        if not m:
            raise ValueError(f'turn mask declaration: kc {kc!r}')
        kc, depth = int(m.group(1)), int(m.group(2))
    return dict(kc=int(kc), depth=depth, params=resolve(p, base=ERA_20261012),
                shim=sorted(set(ERA_20261012) - set(p)), schema='era-20261012')


def upgrade_declaration(decl):
    """The complete v2 declaration equivalent to decl (the shim applied), or None: what a fine-tune of a masked base
    saves, so every new checkpoint carries every constant."""
    chk = check_declaration(decl)
    return None if chk is None else declaration(chk['params'], chk['kc'], chk['depth'])


def _mul32(x, c):
    """(x * c) mod 2^32 for 0 <= x, c < 2^32 held in int64, without overflow (c in 16-bit halves)."""
    return (x * (c & 0xFFFF) + (((x * (c >> 16)) & 0xFFFF) << 16)) & 0xFFFFFFFF


def _mix32(x):
    """lowbias32 (C. Wellons): an integer hash, exact in numpy and torch int64 alike."""
    x = x & 0xFFFFFFFF
    x = x ^ (x >> 16)
    x = _mul32(x, 0x7FEB352D)
    x = x ^ (x >> 15)
    x = _mul32(x, 0x846CA68B)
    return x ^ (x >> 16)


def hash_normal(k, y, x, xp=np):
    """A standard normal per voxel from its absolute (layer, row, col) -- int64 arrays (numpy) or tensors (torch):
    two hashed uniforms -> Box-Muller. A voxel draws the same value whatever block or chunk reads it; numpy and torch
    agree to float rounding."""
    h1 = _mix32(_mix32(_mix32(y + HASH_SEED) + x) + k)
    h2 = _mix32(h1 ^ 0x68E31DA4)
    if xp is np:
        u1 = (h1.astype(np.float64) + 1.0) / 4294967296.0
        u2 = h2.astype(np.float64) / 4294967296.0
        return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * math.pi * u2)
    import torch
    u1 = (h1.to(torch.float64) + 1.0) / 4294967296.0
    u2 = h2.to(torch.float64) / 4294967296.0
    return torch.sqrt(-2.0 * torch.log(u1)) * torch.cos(2.0 * math.pi * u2)


def _pixel_yx(pix, shp, origin):
    """Absolute (row, col) of flat pixel indices of a block of spatial shape shp whose first pixel is origin."""
    if origin is None:
        raise ValueError("turn mask: NOISE_KIND 'hash' needs the block's origin (y0, x0)")
    y0, x0 = int(origin[0]), int(origin[1])
    if len(shp) >= 2:
        w = int(shp[-1])
        return y0 + pix // w, x0 + pix % w
    return y0 + pix * 0, x0 + pix


def turn_mask(stack, kc, rng=None, params=None, cut_in=None, cut_out=None, origin=None, diag=None):
    """stack (D, ...) uint8/float, layer k inward, kc = the surface layer. Returns (masked float32 stack, other (D, ...)
    bool = the layers judged another turn's). Pixels whose deepest layer is 0 (off the sheet) are left alone.
    params: any keys of DEFAULTS (resolve: a declared value wins; an unknown key raises).
    cut_in / cut_out (optional, the stack's spatial shape, offsets from kc, NaN = none): GEOMETRIC cuts from the
    neighbouring turns' meshes -- every layer at offset >= cut_in (inward) / <= cut_out (outward) is another turn's
    too, whatever the profile says (contact zones, where the CT shows no gap but SF's meshes separate the turns).
    origin (y0, x0): the block's absolute position; NOISE_KIND 'hash' draws each fill value from its voxel's position,
    so a map never depends on how it was blocked.
    diag (a dict, optional) receives the rule's per-pixel decisions (flat over the spatial shape) for audits
    (turnmask_audit.py): on, crest_off (crest - kc), and per side ('in', 'out') fired (the gap branch -- cap modes: a
    gap >= MIN_GAP in reach; 'rise': the full rise rule), depth (crest - trough, grey) and trough_off (trough - kc)."""
    p = resolve(params)
    a = np.asarray(stack, np.float32)
    D = a.shape[0]
    shp = a.shape[1:]
    A = a.reshape(D, -1)
    ci = None if cut_in is None else np.broadcast_to(np.asarray(cut_in, np.float32), shp).reshape(-1)
    co = None if cut_out is None else np.broadcast_to(np.asarray(cut_out, np.float32), shp).reshape(-1)
    A_in = A                                              # what the CT rule may look at
    if ci is not None or co is not None:
        # beyond a geometric cut the layers are another turn's BY DEFINITION: the CT rule must not see them either,
        # or a change there moves its crest / trough / fill and leaks back in. Replicate the last kept layer.
        A_in = A.copy()
        kk = (np.arange(D) - kc)[:, None]
        cols = np.arange(A.shape[1])
        if ci is not None:
            g = np.isfinite(ci)
            first = np.where(g, np.ceil(np.where(g, ci, 99)), 99).astype(np.int64)        # first cut offset
            last_kept = np.clip(kc + first - 1, 0, D - 1)
            A_in = np.where(g[None] & (kk >= first[None]), A_in[last_kept, cols][None], A_in)
        if co is not None:
            g = np.isfinite(co)
            lastc = np.where(g, np.floor(np.where(g, co, -99)), -99).astype(np.int64)     # last cut offset
            first_kept = np.clip(kc + lastc + 1, 0, D - 1)
            A_in = np.where(g[None] & (kk <= lastc[None]), A_in[first_kept, cols][None], A_in)
    lo, hi = max(0, kc - int(p['HALF'])), min(D, kc + int(p['HALF']) + 1)
    P = _smooth3(A_in[lo:hi])
    n = P.shape[0]
    c = kc - lo                                            # the surface in the rule's frame
    k = np.arange(n)[:, None]
    big = np.float32(1e9)
    on = A_in.min(0) > 0
    cl, ch = max(0, c + int(p['CREST_LO'])), min(n - 1, c + int(p['CREST_HI']))
    crest = cl + np.argmax(P[cl:ch + 1], 0)
    idx = np.arange(P.shape[1])
    cv = P[crest, idx]
    other = np.zeros((n, P.shape[1]), bool)
    fill = np.zeros((n, P.shape[1]), np.float32)
    reach, rise_reach, keep_in = int(p['TROUGH_REACH']), int(p['RISE_REACH']), int(p['KEEP_IN'])
    if diag is not None:
        diag.update(on=on, crest_off=crest + lo - kc, mode=p['MODE'])
    for side, gap_min in ((1, p['MIN_GAP']), (-1, p['MIN_GAP_OUT'])):
        if side == 1:
            win = (k > crest) & (k <= crest + reach)
        else:
            win = (k <= crest - int(p['OUT_TROUGH_MIN'])) & (k >= crest - reach)
        t = np.argmin(np.where(win, P, big), 0)
        tv = P[t, idx]
        depth = cv - tv
        if side == 1:
            after = (k > t) & (k <= t + rise_reach)
        else:
            after = (k < t) & (k >= t - rise_reach)
        rise = np.max(np.where(after, P, -big), 0) - tv
        ok = on & win.any(0) & (depth >= gap_min) & (rise >= p['MIN_RISE']) & (rise >= p['MIN_RISE_FRAC'] * depth)
        half = tv + 0.5 * np.maximum(rise, 0)
        reached = after & (P >= half[None])
        if diag is not None:
            capped = (side == 1 and p['MODE'] in ('cap', 'cap2')) or (side == -1 and p['MODE'] == 'cap2')
            fired = on & win.any(0) & (depth >= (p['MIN_GAP'] if capped else gap_min)) if capped else ok
            diag[('in' if side == 1 else 'out')] = dict(fired=fired, depth=np.where(win.any(0), depth, np.nan),
                                                         trough_off=t + lo - kc)
        if side == 1 and p['MODE'] in ('cap', 'cap2'):
            # TM2: nothing beyond our recto's gap is ever shown. A gap (>= MIN_GAP): cut after its deepest layer,
            # rise or no rise; no gap in reach (contact, or the gap beyond the view): cut at crest + CAP_IN
            gap = on & win.any(0) & (depth >= gap_min)
            start = np.where(gap, np.maximum(t + 1, crest + keep_in + 1), crest + int(p['CAP_IN']))
            if p['SURF_IN'] > 0:
                start = np.maximum(start, c + int(p['SURF_IN']))
            m = on[None] & (k >= start[None])
        elif side == -1 and p['MODE'] == 'cap2':
            # TM3: the same outward. The search starts beyond our verso half (crest - OUT_TROUGH_MIN), so the fibre
            # seam inside our own sheet cannot trigger it; a gap (>= MIN_GAP): cut beyond its deepest layer; none in
            # reach: cut at crest - CAP_OUT
            gap = on & win.any(0) & (depth >= p['MIN_GAP'])
            last = np.where(gap, t - 1, crest - int(p['CAP_OUT']))
            if p['SURF_OUT'] > 0:
                last = np.minimum(last, c - int(p['SURF_OUT']))
            m = on[None] & (k <= last[None])
        elif side == 1:
            first = np.where(reached.any(0), np.argmax(reached, 0), n)          # first layer at half the rise
            start = np.maximum(first - 1, crest + keep_in + 1)
            if p['SURF_IN'] > 0:
                start = np.maximum(start, c + int(p['SURF_IN']))
            m = ok[None] & (k >= start[None]) & (k > t[None])
        else:
            last = np.where(reached.any(0), n - 1 - np.argmax(reached[::-1], 0), -1)
            start = last + 1
            if p['SURF_OUT'] > 0:
                start = np.minimum(start, c - int(p['SURF_OUT']))
            m = ok[None] & (k <= start[None]) & (k < t[None])
        if side == -1 and p['SCAP_OUT'] > 0:                   # the surface-anchored outward cap (SCAP_OUT)
            m = m | (on[None] & (k <= c - int(p['SCAP_OUT'])))
        geo = ci if side == 1 else co
        if geo is not None:                                    # the meshes' cut, wherever the profile abstained
            krel = (k + lo - kc).astype(np.float32)
            g = np.isfinite(geo)
            if side == 1:
                m = m | (on & g)[None] & (krel >= np.ceil(np.where(g, geo, 99))[None])
            else:
                m = m | (on & g)[None] & (krel <= np.floor(np.where(g, geo, -99))[None])
        other |= m
        fill = np.where(m, tv[None], fill)
    # A zero anywhere in a profile disables the intensity rule. Geometry still
    # owns its excluded samples: returning A here leaked foreign ink through
    # such profiles (including real, valid PHerc0358 pixels with zero-valued CT).
    # Replication also preserves all-zero background without inventing noise.
    out = A_in.copy()
    sub = out[lo:hi]
    if other.any():
        if p['NOISE_KIND'] == 'hash':
            kk_, pix = np.nonzero(other)                       # C order, as sub[other] assigns
            yy, xx = _pixel_yx(pix, shp, origin)
            noise = (hash_normal(kk_ + lo, yy, xx) * p['NOISE']).astype(np.float32)
        else:
            noise = (rng or np.random.default_rng(0)).normal(0, p['NOISE'], size=int(other.sum())).astype(np.float32)
        sub[other] = np.clip(fill[other] + noise, 1, 255)            # >= 1: 0 means "off the sheet" downstream
    out[lo:hi] = sub
    full = np.zeros((D, A.shape[1]), bool)
    full[lo:hi] = other
    if ci is not None:
        full |= np.isfinite(ci)[None] & ((np.arange(D) - kc)[:, None] >= ci[None])
    if co is not None:
        full |= np.isfinite(co)[None] & ((np.arange(D) - kc)[:, None] <= co[None])
    return out.reshape(a.shape), full.reshape((D,) + shp)


def turn_mask_torch(stack, kc, params=None, cut_in=None, cut_out=None, generator=None, origin=None):
    """turn_mask on a torch tensor (any device): the same rule, step for step (argmax / argmin take the first index on
    ties in both), so a whole-scroll read masks on the GPU beside the reader instead of in single-thread numpy.
    stack (D, ...) tensor; cut_in / cut_out tensors of the spatial shape (NaN = none); origin as in turn_mask.
    Returns (masked float32, other)."""
    import torch
    p = resolve(params)
    a = stack.float()
    dev = a.device
    D = a.shape[0]
    shp = a.shape[1:]
    A = a.reshape(D, -1)
    N = A.shape[1]
    ci = None if cut_in is None else torch.as_tensor(cut_in, dtype=torch.float32, device=dev).expand(shp).reshape(-1)
    co = None if cut_out is None else torch.as_tensor(cut_out, dtype=torch.float32, device=dev).expand(shp).reshape(-1)
    cols = torch.arange(N, device=dev)
    A_in = A
    if ci is not None or co is not None:
        A_in = A.clone()
        kk = (torch.arange(D, device=dev) - kc)[:, None]
        if ci is not None:
            g = torch.isfinite(ci)
            first = torch.where(g, torch.ceil(torch.where(g, ci, torch.full_like(ci, 99.0))), torch.full_like(ci, 99.0)).long()
            last_kept = (kc + first - 1).clamp(0, D - 1)
            A_in = torch.where(g[None] & (kk >= first[None]), A_in[last_kept, cols][None], A_in)
        if co is not None:
            g = torch.isfinite(co)
            lastc = torch.where(g, torch.floor(torch.where(g, co, torch.full_like(co, -99.0))), torch.full_like(co, -99.0)).long()
            first_kept = (kc + lastc + 1).clamp(0, D - 1)
            A_in = torch.where(g[None] & (kk <= lastc[None]), A_in[first_kept, cols][None], A_in)
    lo, hi = max(0, kc - int(p['HALF'])), min(D, kc + int(p['HALF']) + 1)
    P0 = A_in[lo:hi]
    P = P0.clone()
    # torch's float32 division uses a rounded reciprocal. On integer CT that
    # can turn a constant plateau (e.g. 149,149,149) into 149.000015 while
    # leaving its unsmoothed endpoint at 149. It changes the first-minimum
    # trough and even a 25-grey gap decision. Round the division once, as NumPy
    # does; retain the original float32 addition order.
    P[1:-1] = ((P0[:-2] + P0[1:-1] + P0[2:]).double() / 3.0).float()
    n = P.shape[0]
    c = kc - lo
    k = torch.arange(n, device=dev)[:, None]
    big = torch.tensor(1e9, dtype=torch.float32, device=dev)
    on = A_in.min(0).values > 0
    cl, ch = max(0, c + int(p['CREST_LO'])), min(n - 1, c + int(p['CREST_HI']))
    crest = cl + torch.argmax(P[cl:ch + 1], 0)
    cv = P[crest, cols]
    other = torch.zeros((n, N), dtype=torch.bool, device=dev)
    fill = torch.zeros((n, N), dtype=torch.float32, device=dev)
    reach, rise_reach, keep_in = int(p['TROUGH_REACH']), int(p['RISE_REACH']), int(p['KEEP_IN'])
    for side, gap_min in ((1, p['MIN_GAP']), (-1, p['MIN_GAP_OUT'])):
        if side == 1:
            win = (k > crest[None]) & (k <= crest[None] + reach)
        else:
            win = (k <= crest[None] - int(p['OUT_TROUGH_MIN'])) & (k >= crest[None] - reach)
        t = torch.argmin(torch.where(win, P, big), 0)
        tv = P[t, cols]
        depth = cv - tv
        if side == 1:
            after = (k > t[None]) & (k <= t[None] + rise_reach)
        else:
            after = (k < t[None]) & (k >= t[None] - rise_reach)
        rise = torch.where(after, P, -big).max(0).values - tv
        winany = win.any(0)
        ok = on & winany & (depth >= gap_min) & (rise >= p['MIN_RISE']) & (rise >= p['MIN_RISE_FRAC'] * depth)
        half = tv + 0.5 * rise.clamp(min=0)
        reached = after & (P >= half[None])
        if side == 1 and p['MODE'] in ('cap', 'cap2'):
            gap = on & winany & (depth >= gap_min)
            start = torch.where(gap, torch.maximum(t + 1, crest + keep_in + 1), crest + int(p['CAP_IN']))
            if p['SURF_IN'] > 0:
                start = start.clamp(min=c + int(p['SURF_IN']))
            m = on[None] & (k >= start[None])
        elif side == -1 and p['MODE'] == 'cap2':
            gap = on & winany & (depth >= p['MIN_GAP'])
            last = torch.where(gap, t - 1, crest - int(p['CAP_OUT']))
            if p['SURF_OUT'] > 0:
                last = last.clamp(max=c - int(p['SURF_OUT']))
            m = on[None] & (k <= last[None])
        elif side == 1:
            ra = reached.any(0)
            first = torch.where(ra, torch.argmax(reached.to(torch.uint8), 0), torch.full_like(t, n))
            start = torch.maximum(first - 1, crest + keep_in + 1)
            if p['SURF_IN'] > 0:
                start = start.clamp(min=c + int(p['SURF_IN']))
            m = ok[None] & (k >= start[None]) & (k > t[None])
        else:
            ra = reached.any(0)
            last = torch.where(ra, n - 1 - torch.argmax(torch.flip(reached, [0]).to(torch.uint8), 0), torch.full_like(t, -1))
            last1 = last + 1
            if p['SURF_OUT'] > 0:
                last1 = last1.clamp(max=c - int(p['SURF_OUT']))
            m = ok[None] & (k <= last1[None]) & (k < t[None])
        if side == -1 and p['SCAP_OUT'] > 0:                   # the surface-anchored outward cap (SCAP_OUT)
            m = m | (on[None] & (k <= c - int(p['SCAP_OUT'])))
        geo = ci if side == 1 else co
        if geo is not None:
            krel = (k + lo - kc).float()
            g = torch.isfinite(geo)
            if side == 1:
                m = m | ((on & g)[None] & (krel >= torch.ceil(torch.where(g, geo, torch.full_like(geo, 99.0)))[None]))
            else:
                m = m | ((on & g)[None] & (krel <= torch.floor(torch.where(g, geo, torch.full_like(geo, -99.0)))[None]))
        other |= m
        fill = torch.where(m, tv[None].expand(n, N), fill)
    out = A_in.clone()                 # geometric exclusion also applies when zeros disable the CT rule
    sub = out[lo:hi]
    if bool(other.any()):
        cnt = int(other.sum())
        if p['NOISE_KIND'] == 'hash':
            kk_, pix = torch.nonzero(other, as_tuple=True)    # row-major, as sub[other] assigns
            yy, xx = _pixel_yx(pix, shp, origin)
            noise = (hash_normal(kk_ + lo, yy, xx, torch) * p['NOISE']).float()
        elif p['NOISE']:
            noise = torch.randn(cnt, generator=generator, device=dev) * p['NOISE']
        else:
            noise = torch.zeros(cnt, device=dev)
        sub[other] = (fill[other] + noise).clamp(1, 255)
    out[lo:hi] = sub
    full = torch.zeros((D, N), dtype=torch.bool, device=dev)
    full[lo:hi] = other
    if ci is not None:
        full |= torch.isfinite(ci)[None] & ((torch.arange(D, device=dev) - kc)[:, None] >= ci[None])
    if co is not None:
        full |= torch.isfinite(co)[None] & ((torch.arange(D, device=dev) - kc)[:, None] <= co[None])
    return out.reshape(a.shape), full.reshape((D,) + tuple(shp))


CHUNK_PX = 1 << 20      # pixels per masking chunk: ~10 float tensors of 21 x 1 M on the card, whatever the block width


def chunk_rows(rows, w):
    """Rows per chunk: at most `rows`, and at most CHUNK_PX pixels (2026-10-12: PHerc0211 line11 is one 38,500 px
    wide fragment; 512 full-width rows asked the card for 1.7 GB per tensor)."""
    return max(1, min(rows, CHUNK_PX // max(1, w)))


def _shift(origin, r):
    return None if origin is None else (int(origin[0]) + r, int(origin[1]))


def turn_mask_block(a, kc, params=None, cut_in=None, cut_out=None, device=None, rows=512, seed=0, origin=None):
    """A (D, h, w) numpy block masked on `device` (a CUDA device: the GPU path; None / CPU: numpy turn_mask_rows),
    in row chunks of at most CHUNK_PX pixels; returns float32 numpy. origin (y0, x0) = the block's absolute position
    (NOISE_KIND 'hash'). With rng noise the fill differs between the two paths (seeded separately); the masks are
    identical (selftest); with hash noise the fill agrees too, to float rounding."""
    if device is None or getattr(device, 'type', str(device)) == 'cpu':
        return turn_mask_rows(a, kc, np.random.default_rng(seed), params, cut_in, cut_out, rows, origin)
    import torch
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    out = np.empty(a.shape, np.float32)
    rows = chunk_rows(rows, a.shape[2])
    for r in range(0, a.shape[1], rows):
        sl = slice(r, min(a.shape[1], r + rows))
        x = torch.from_numpy(np.ascontiguousarray(a[:, sl])).to(device)
        ci = None if cut_in is None else torch.from_numpy(np.ascontiguousarray(cut_in[sl], np.float32)).to(device)
        co = None if cut_out is None else torch.from_numpy(np.ascontiguousarray(cut_out[sl], np.float32)).to(device)
        m, _ = turn_mask_torch(x, kc, params, ci, co, gen, origin=_shift(origin, r))
        out[:, sl] = m.cpu().numpy()
    return out


def turn_mask_rows(a, kc, rng=None, params=None, cut_in=None, cut_out=None, rows=512, origin=None):
    """turn_mask on a (D, h, w) block in row chunks of at most CHUNK_PX pixels (the rule is per pixel: identical
    result, bounded memory)."""
    out = np.empty(a.shape, np.float32)
    rows = chunk_rows(rows, a.shape[2])
    for r in range(0, a.shape[1], rows):
        sl = slice(r, min(a.shape[1], r + rows))
        out[:, sl], _ = turn_mask(a[:, sl], kc, rng, params,
                                  None if cut_in is None else cut_in[sl], None if cut_out is None else cut_out[sl],
                                  origin=_shift(origin, r))
    return out


def origin_of(key):
    """(y0, x0) of a (D, rows, cols) slice key, or None."""
    if isinstance(key, tuple) and len(key) == 3 and all(isinstance(q, slice) for q in key[1:]):
        return (key[1].start or 0, key[2].start or 0)
    return None


class TurnMasked:
    """A (21, H, W) layer volume read through turn_mask (kc = 10): what a turn-masked reader sees at inference."""
    turn_masked = True                   # readerv2_annotate.turn_conditioned leaves an already masked view alone

    def __init__(self, vol, kc=10, seed=0, params=None, device=None):
        self.vol, self.kc, self.seed, self.params, self.device = vol, kc, seed, params, device
        self.shape = vol.shape

    def __getitem__(self, key):
        a = np.asarray(self.vol[key])
        if a.ndim != 3 or a.shape[0] != self.shape[0]:
            raise ValueError(f'TurnMasked reads (D, h, w) blocks only, got {a.shape}')
        return turn_mask_block(a, self.kc, self.params, device=self.device, seed=self.seed, origin=origin_of(key))


def selftest():
    # a synthetic column: our sheet (crest at kc - 1), a 3-vox gap, the next turn from kc + 6 inward
    D, kc = 21, 10
    prof = np.full(D, 120.0)
    prof[kc + 2:kc + 5] = 60.0            # inner gap
    prof[kc + 5:] = 125.0                 # next inner turn
    prof[:kc - 6] = 110.0                 # our verso half (no outer gap in view)
    prof[kc - 1] = 140.0
    st = np.repeat(prof[:, None], 4, 1)
    out, other = turn_mask(st, kc, np.random.default_rng(1))
    ks = np.nonzero(other[:, 0])[0]
    assert len(ks) and ks.min() >= kc + 4 and ks.max() == D - 1, ks
    assert not other[:kc + 2, 0].any(), 'our own sheet and its recto must stay'
    assert np.all(np.abs(out[other] - 60.0) < 25), 'filled with the gap level'
    # no next turn (open gap): nothing masked
    p2 = prof.copy()
    p2[kc + 5:] = 60.0
    _, o2 = turn_mask(np.repeat(p2[:, None], 2, 1), kc)
    assert not o2.any()
    # a shallow seam outward (30 grey) must not be cut; a deep outer gap with a turn beyond must be
    p3 = prof.copy()
    p3[kc - 5] = 110.0 - 30.0
    _, o3 = turn_mask(np.repeat(p3[:, None], 2, 1), kc)
    assert not o3[:kc, 0].any()
    p4 = prof.copy()                      # our verso half to kc - 6, the outer gap kc - 8 .. kc - 6, the outer turn beyond
    p4[kc - 8:kc - 5] = 50.0
    p4[:kc - 8] = 130.0
    _, o4 = turn_mask(np.repeat(p4[:, None], 2, 1), kc)
    assert o4[:kc - 8, 0].all() and not o4[kc - 5:kc + 2, 0].any(), np.nonzero(o4[:, 0])
    # MODE 'cap' (TM2): cut after the gap's deepest layer whether or not a next turn rises; no gap -> crest + CAP_IN
    cap = dict(MODE='cap')
    _, c1 = turn_mask(np.repeat(prof[:, None], 2, 1), kc, params=cap)       # gap kc+2..kc+4, next turn from kc+5
    ks = np.nonzero(c1[:, 0])[0]
    assert ks.min() in (kc + 4, kc + 5) and ks.max() == D - 1 and not c1[:kc + 2, 0].any(), ks
    _, c2 = turn_mask(np.repeat(p2[:, None], 2, 1), kc, params=cap)         # open gap, nothing beyond: still cut
    assert c2[kc + 5:, 0].all() and not c2[:kc + 2, 0].any(), np.nonzero(c2[:, 0])
    p6 = prof.copy()
    p6[kc + 2:] = 118.0                                                     # contact: no gap at all
    _, c3 = turn_mask(np.repeat(p6[:, None], 2, 1), kc, params=cap)
    ks3 = np.nonzero(c3[:, 0])[0]
    assert len(ks3) and ks3.min() >= kc + 4 and ks3.max() == D - 1, ks3
    # geometric cuts: contact (no CT gap) but a mesh says the next turn starts at +3 -> cut there; NaN = no cut
    gi = np.array([3.0, np.nan], np.float32)
    _, g1 = turn_mask(np.repeat(p6[:, None], 2, 1), kc, cut_in=gi)
    assert g1[kc + 3:, 0].all() and not g1[:kc + 3, 0].any() and not g1[:, 1].any(), np.nonzero(g1)
    go = np.array([-7.0, np.nan], np.float32)
    _, g2 = turn_mask(np.repeat(prof[:, None], 2, 1), kc, cut_out=go)
    assert g2[:kc - 6, 0].all() and not g2[kc - 6:kc + 4, 0].any() and not g2[:kc, 1].any(), np.nonzero(g2[:, 0])
    # EXACT invariance: with geometric cuts, whatever lies beyond them cannot change the output
    rngx = np.random.default_rng(7)
    base = np.repeat(prof[:, None], 64, 1) + rngx.normal(0, 3, (D, 64))
    alt = base.copy()
    gc_in = np.full(64, 4.0, np.float32)
    gc_out = np.full(64, -7.0, np.float32)
    alt[kc + 4:] = rngx.uniform(30, 200, alt[kc + 4:].shape)          # the other turns' material replaced
    alt[:kc - 6] = rngx.uniform(30, 200, alt[:kc - 6].shape)
    for prm in (None, dict(MODE='cap')):
        o_a, m_a = turn_mask(base, kc, np.random.default_rng(3), prm, gc_in, gc_out)
        o_b, m_b = turn_mask(alt, kc, np.random.default_rng(3), prm, gc_in, gc_out)
        assert np.array_equal(m_a, m_b) and np.allclose(o_a, o_b), (prm, np.abs(o_a - o_b).max())
    # MODE 'cap2' (TM3): the outer side capped too -- an outer gap beyond our verso half -> cut beyond it; none -> crest - 8
    c2 = dict(MODE='cap2')
    p7 = prof.copy()                                      # crest kc - 1; our verso half to kc - 6; outer gap kc - 9..kc - 7
    p7[kc - 9:kc - 6] = 55.0
    p7[:kc - 9] = 128.0
    _, o7 = turn_mask(np.repeat(p7[:, None], 2, 1), kc, params=c2)
    assert o7[:kc - 9, 0].all() and not o7[kc - 6:kc + 3, 0].any(), np.nonzero(o7[:, 0])
    _, o8 = turn_mask(np.repeat(prof[:, None], 2, 1), kc, params=c2)     # no outer gap in reach: crest - 8 and beyond
    ks8 = np.nonzero(o8[:kc, 0])[0]
    assert len(ks8) and ks8.max() <= kc - 8, ks8
    # the torch port = the numpy rule, mask for mask and value for value (noise off), every mode, with cuts
    import torch
    rs = np.random.default_rng(11)
    st9 = np.clip(np.repeat(prof[:, None], 300, 1) + rs.normal(0, 25, (D, 300)), 0, 255).astype(np.uint8)
    st9[:, :7] = 0
    gin9 = np.where(rs.random(300) < 0.5, rs.uniform(2, 8, 300), np.nan).astype(np.float32)
    gout9 = np.where(rs.random(300) < 0.5, rs.uniform(-9, -4, 300), np.nan).astype(np.float32)
    for prm in (dict(NOISE=0.0), dict(MODE='cap', NOISE=0.0), dict(MODE='cap2', NOISE=0.0)):
        for cu in ((None, None), (gin9, gout9)):
            o_n, m_n = turn_mask(st9, kc, None, prm, *cu)
            o_t, m_t = turn_mask_torch(torch.from_numpy(st9), kc, prm,
                                       *(None if c_ is None else torch.from_numpy(c_) for c_ in cu))
            assert np.array_equal(m_n, m_t.numpy()) and np.allclose(o_n, o_t.numpy()), (prm, cu[0] is not None)
    assert np.allclose(turn_mask_block(st9[:, None], kc, dict(NOISE=0.0), device=torch.device('cpu'))[:, 0],
                       turn_mask(st9, kc, None, dict(NOISE=0.0))[0])
    # off-sheet pixels untouched; 2-D (D, H, W) shape kept
    st5 = np.repeat(np.repeat(prof[:, None, None], 3, 1), 3, 2)
    st5[:, 0, 0] = 0
    out5, o5 = turn_mask(st5, kc)
    assert out5.shape == st5.shape and not o5[:, 0, 0].any() and np.all(out5[:, 0, 0] == 0)
    # declarations (2026-10-12 plan item 0.3): every constant recorded; a declared value wins; the TM3-era shim
    assert set(DEFAULTS) == set(ERA_20261012), 'the era copy must list every constant'
    d = declaration(dict(MODE='cap2'))
    assert set(d['params']) == set(DEFAULTS) and d['params']['CAP_OUT'] == CAP_OUT and d['schema'] == SCHEMA
    chk = check_declaration(d)
    assert chk['params'] == d['params'] and chk['kc'] == 10 and chk['depth'] == 21 and chk['shim'] == []
    legacy = dict(module=MODULE, kc='surface layer (10 of 21)',
                  params=dict(HALF=10, MIN_GAP=25.0, MIN_GAP_OUT=60.0, MIN_RISE=25.0, MIN_RISE_FRAC=0.5, KEEP_IN=3,
                              OUT_TROUGH_MIN=5, NOISE=4.0, CAP_IN=6, MODE='cap2'))       # TM3's own declaration
    lc = check_declaration(legacy)
    assert lc['shim'] == ['CAP_OUT', 'CREST_HI', 'CREST_LO', 'NOISE_KIND', 'RISE_REACH', 'SCAP_OUT', 'SURF_IN',
                          'SURF_OUT', 'TROUGH_REACH'], lc['shim']
    assert lc['params'] == dict(ERA_20261012, **legacy['params']) and (lc['kc'], lc['depth']) == (10, 21)
    up = upgrade_declaration(legacy)
    assert up['schema'] == SCHEMA and check_declaration(up)['params'] == lc['params'] and upgrade_declaration(None) is None
    for bad in (dict(legacy, module='scripts/ink/other.py'), dict(legacy, params=dict(legacy['params'], CAPOUT=8)),
                dict(d, params={k_: v for k_, v in d['params'].items() if k_ != 'CAP_OUT'}), dict(d, schema='v9')):
        try:
            check_declaration(bad)
            raise AssertionError(f'accepted {bad}')
        except ValueError:
            pass
    assert check_declaration(None) is None
    assert check_declaration(dict(params=None))['params'] == ERA_20261012          # a bare stub: the era defaults
    try:
        resolve(dict(MDOE='cap2'))
        raise AssertionError('a typo was read with the default')
    except ValueError:
        pass
    # the shim reads exactly as the module did when TM3 trained (today's defaults = the era's)
    _, m_era = turn_mask(st9, kc, None, dict(lc['params'], NOISE=0.0))
    _, m_now = turn_mask(st9, kc, None, dict(MODE='cap2', NOISE=0.0))
    assert np.array_equal(m_era, m_now)
    # a declared value wins over the module's: CAP_OUT 5 moves the outer fallback cut 3 layers in
    _, o5d = turn_mask(np.repeat(prof[:, None], 2, 1), kc, params=dict(MODE='cap2', CAP_OUT=5))
    assert np.nonzero(o5d[:kc, 0])[0].max() == np.nonzero(o8[:kc, 0])[0].max() + 3
    # SURF_IN (2026-10-12 23:45): a crest at kc - 4 and a dip at the recto face fire the gap rule at the surface; the
    # anchor keeps kc .. kc + SURF_IN - 1 shown, off (0) is the legacy rule, and numpy == torch
    ps = np.full(D, 120.0)
    ps[kc - 4] = 170.0                                   # the densest layer 4 layers outward of the surface
    ps[kc - 1:kc + 2] = 70.0                             # a deep dip right at the recto face
    ps[kc + 2:] = 125.0
    sst = np.repeat(ps[:, None], 3, 1)
    _, s0 = turn_mask(sst, kc, None, dict(MODE='cap2', NOISE=0.0))
    _, s4 = turn_mask(sst, kc, None, dict(MODE='cap2', NOISE=0.0, SURF_IN=4))
    f0, f4 = np.nonzero(s0[kc:, 0])[0], np.nonzero(s4[kc:, 0])[0]
    assert len(f0) and f0.min() <= 1 and len(f4) and f4.min() == 4, (f0[:3], f4[:3])
    for prm in (dict(MODE='cap2', NOISE=0.0, SURF_IN=4, SURF_OUT=6), dict(MODE='rise', NOISE=0.0, SURF_IN=4, SURF_OUT=6)):
        o_n, m_n = turn_mask(st9, kc, None, prm, gin9, gout9)
        o_t, m_t = turn_mask_torch(torch.from_numpy(st9), kc, prm, torch.from_numpy(gin9), torch.from_numpy(gout9))
        assert np.array_equal(m_n, m_t.numpy()) and np.allclose(o_n, o_t.numpy()), prm
    assert check_declaration(legacy)['params']['SURF_IN'] == 0, 'TM3 reads without the anchor, as trained'
    # a v2 declaration written before SURF_* existed (TM3L / TM3R) reads with them off; a missing original key raises
    old_v2 = dict(d, params={k_: v for k_, v in d['params'].items() if k_ not in ('SURF_IN', 'SURF_OUT')})
    ov = check_declaration(old_v2)
    assert ov['shim'] == ['SURF_IN', 'SURF_OUT'] and ov['params']['SURF_IN'] == 0 and ov['params'] == d['params']
    assert set(ADDED_AFTER_V2) <= set(DEFAULTS) and all(ADDED_AFTER_V2[k] == ERA_20261012[k] for k in ADDED_AFTER_V2)
    # SCAP_OUT (2026-10-13, cand5's gutters): a cap anchored to the SURFACE, on top of the rule. No outer gap in reach
    # (prof): the crest rule cuts only beyond crest - 8; SCAP_OUT 6 cuts every layer k <= kc - 6 and nothing nearer
    _, q0 = turn_mask(np.repeat(prof[:, None], 2, 1), kc, None, dict(MODE='cap2', NOISE=0.0))
    oq, q6 = turn_mask(np.repeat(prof[:, None], 2, 1), kc, None, dict(MODE='cap2', NOISE=0.0, SCAP_OUT=6))
    assert q6[:kc - 5, 0].all() and not q6[kc - 5:kc + 2, 0].any() and (q6 >= q0).all(), np.nonzero(q6[:, 0])
    # an outer gap (p7: kc - 9 .. kc - 7, the outer turn beyond): the rule cut beyond the trough; the cap adds kc - 8 ..
    # kc - 6 -- the gap's own layers -- filled with the gap level; our sheet (kc - 5 ..) stays
    o7s, m7s = turn_mask(np.repeat(p7[:, None], 2, 1), kc, None, dict(MODE='cap2', NOISE=0.0, SCAP_OUT=6))
    assert m7s[:kc - 5, 0].all() and not m7s[kc - 5:kc + 3, 0].any(), np.nonzero(m7s[:, 0])
    assert np.all(np.abs(o7s[kc - 8:kc - 5, 0] - 55.0) < 10), o7s[kc - 9:kc - 4, 0]
    # off-sheet pixels stay untouched; numpy == torch with the cap, both modes, with geometric cuts
    st_off = np.repeat(prof[:, None], 2, 1)
    st_off[:, 1] = 0
    _, moff = turn_mask(st_off, kc, None, dict(MODE='cap2', SCAP_OUT=6))
    assert not moff[:, 1].any()
    for prm in (dict(MODE='cap2', NOISE=0.0, SCAP_OUT=6), dict(MODE='rise', NOISE=0.0, SCAP_OUT=5)):
        for cu in ((None, None), (gin9, gout9)):
            o_n, m_n = turn_mask(st9, kc, None, prm, *cu)
            o_t, m_t = turn_mask_torch(torch.from_numpy(st9), kc, prm,
                                       *(None if c_ is None else torch.from_numpy(c_) for c_ in cu))
            assert np.array_equal(m_n, m_t.numpy()) and np.allclose(o_n, o_t.numpy()), (prm, cu[0] is not None)
    # declarations written before SCAP_OUT (TM3R: v2 with SURF_*; TM3L-era v2 without SURF_*) read with the cap off
    tm3r_like = dict(d, params={k_: v for k_, v in d['params'].items() if k_ != 'SCAP_OUT'})
    tr = check_declaration(tm3r_like)
    assert tr['shim'] == ['SCAP_OUT'] and tr['params']['SCAP_OUT'] == 0 and tr['params'] == d['params']
    older = dict(d, params={k_: v for k_, v in d['params'].items() if k_ not in ('SURF_IN', 'SURF_OUT', 'SCAP_OUT')})
    assert check_declaration(older)['shim'] == ['SCAP_OUT', 'SURF_IN', 'SURF_OUT']
    assert check_declaration(legacy)['params']['SCAP_OUT'] == 0 and DEFAULTS['SCAP_OUT'] == 0
    dq = declaration(dict(MODE='cap2', SCAP_OUT=6))
    assert check_declaration(dq)['params']['SCAP_OUT'] == 6 and check_declaration(dq)['shim'] == []
    # position-hashed noise: the same masks as rng noise; a value depends only on its voxel's position (a block read
    # whole == read in two parts, chunked or not), on both paths; numpy and torch agree; the fill noise is N(0, NOISE)
    b3 = st9.reshape(D, 10, 30)
    hp = dict(MODE='cap2', NOISE_KIND='hash')
    o_w, m_w = turn_mask(b3, kc, None, hp, origin=(100, 200))
    _, m_r = turn_mask(b3, kc, np.random.default_rng(0), dict(MODE='cap2'))
    assert np.array_equal(m_w, m_r) and m_w.any()
    top, _ = turn_mask(b3[:, :4], kc, None, hp, origin=(100, 200))
    bot, _ = turn_mask(b3[:, 4:], kc, None, hp, origin=(104, 200))
    assert np.array_equal(o_w, np.concatenate([top, bot], 1))
    left, _ = turn_mask(b3[:, :, :13], kc, None, hp, origin=(100, 200))
    assert np.array_equal(o_w[:, :, :13], left)
    assert np.array_equal(turn_mask_rows(b3, kc, None, hp, rows=3, origin=(100, 200)), o_w)
    o_t, m_t = turn_mask_torch(torch.from_numpy(b3), kc, hp, origin=(100, 200))
    assert np.array_equal(m_t.numpy(), m_w) and np.allclose(o_t.numpy(), o_w, atol=1e-3)
    o_t3, _ = turn_mask_torch(torch.from_numpy(b3[:, 4:]), kc, hp, origin=(104, 200))
    assert np.allclose(o_t3.numpy(), o_w[:, 4:], atol=1e-3)
    zz = hash_normal(np.arange(200000) % 21, np.arange(200000) // 21, np.arange(200000) % 997)
    assert abs(zz.mean()) < 0.02 and abs(zz.std() - 1) < 0.02, (zz.mean(), zz.std())
    try:
        turn_mask(b3, kc, None, hp)
        raise AssertionError('hash noise without an origin')
    except ValueError:
        pass
    # diagnostics: the gap branch fired -> the cut sits at the trough; the fallback -> at the crest +- CAP
    dg = {}
    _, m_d = turn_mask(b3, kc, None, dict(MODE='cap2', NOISE=0.0), diag=dg)
    md = m_d.reshape(D, -1)
    on_d, crest_d = dg['on'], dg['crest_off'] + kc
    for j in np.nonzero(on_d)[0][:200]:
        inner = np.nonzero(md[kc:, j])[0]
        first_in = kc + inner.min() if len(inner) else None
        want_in = (max(dg['in']['trough_off'][j] + kc + 1, crest_d[j] + KEEP_IN + 1) if dg['in']['fired'][j]
                   else crest_d[j] + CAP_IN)
        assert first_in == (want_in if want_in <= D - 1 else None), (j, first_in, want_in)   # beyond the stack: none
        outer = np.nonzero(md[:kc, j])[0]
        last_out = outer.max() if len(outer) else -1
        want = dg['out']['trough_off'][j] + kc - 1 if dg['out']['fired'][j] else crest_d[j] - CAP_OUT
        assert last_out == max(int(want), -1), (j, last_out, want)
    assert 0 < dg['in']['fired'][on_d].mean() <= 1 and np.isfinite(dg['in']['depth'][on_d]).all()
    tvh = TurnMasked(b3, params=hp)
    assert np.array_equal(tvh[:, 4:10, 0:30], turn_mask(b3[:, 4:], kc, None, hp, origin=(4, 0))[0])
    print('[orch] turnmask selftest PASS', flush=True)


if __name__ == '__main__':
    selftest()
