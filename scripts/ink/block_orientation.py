"""Display orientation from block tifxyz ledgers, without changing stored pixels.

Sequential reads (2026-10-21, the user: "optimize intake, prep and ink steps for sequential disk reads on mechanical
hard drives"): a piece's evidence used to be sampled straight out of its block's memory-mapped z.tif / mask.tif,
64 x 64 strided samples a piece -- about a million random 4 KB page faults for a 21^3 sheet's 2,524 pieces, which held
a line build (and a whole workspace rebuild) on D: for tens of minutes with the machine idle. Now each block's grids are
read once, front to back, every piece of the block is measured with the same sampling, and the result is kept beside
the block's ledger (<ledger>.turns.json, keyed by the ledger's and grids' stamps), so later views read a small file.
The prep writes it right after each block's export, while the grids are still in the file cache.
"""
from pathlib import Path
import json
import os
import sys
import threading

import numpy as np
import tifffile

# toolchain_env lives in scripts/. A prep runs region_ink_all.py as a script, with only scripts/ink on the path, and
# every block's sidecar failed to import it (2026-10-22, found by e4: "orientation sidecar not written").
_SCRIPTS = str(Path(__file__).resolve().parents[1])
if _SCRIPTS not in sys.path:
    sys.path.append(_SCRIPTS)
import toolchain_env as TE  # noqa: E402

SIDECAR_SCHEMA = 'block-piece-orientation-v1'
_LOCKS, _LOCKS_GUARD = {}, threading.Lock()


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _stamp(path):
    st=Path(path).stat()
    return str(path),st.st_size,st.st_mtime_ns


def sidecar_path(ledger_path):
    return Path(str(ledger_path)+'.turns.json')


def _piece_evidence(z, mask, q):
    """(median dz per row, samples) of one ledger piece, or (None, 0): the 64 x 64 strided sample of its rows."""
    r0=max(0,int(q['row0'])-1);r1=min(z.shape[0]-1,int(q['row1']))
    x0=max(0,int(q['col0'])-1);x1=min(z.shape[1],int(q['col1']))
    ry=max(1,(r1-r0+63)//64);rx=max(1,(x1-x0+63)//64)
    before=z[r0:r1:ry,x0:x1:rx]
    after=z[r0+1:r1+1:ry,x0:x1:rx]
    valid=np.isfinite(before)&np.isfinite(after)&(before>=0)&(after>=0)
    if mask is not None:
        valid&=(mask[r0:r1:ry,x0:x1:rx]>0)&(mask[r0+1:r1+1:ry,x0:x1:rx]>0)
    dz=(after.astype(np.float64)-before)[valid]
    return (float(np.median(dz)),int(dz.size)) if dz.size else (None,0)


def block_evidence(ledger_path, ledger=None, write=True):
    """{tuple(piece values): (median dz per row, samples)} for every piece of one block: from its sidecar when the
    ledger and grids are unchanged, else from one sequential read of z.tif and mask.tif (then the sidecar is written
    atomically). One thread per block at a time; another thread waits and reads the result."""
    ledger_path=Path(ledger_path)
    ledger=ledger if ledger is not None else _read(ledger_path)
    segment=TE.local_path(ledger['segment'])
    zp,mp=segment/'z.tif',segment/'mask.tif'
    side=sidecar_path(ledger_path)

    def identity():
        return [list(_stamp(ledger_path)),list(_stamp(zp)),list(_stamp(mp)) if mp.exists() else None]

    def cached(ident):
        try:
            s=_read(side)
        except (OSError,ValueError):
            return None
        if s.get('schema')!=SIDECAR_SCHEMA or s.get('identity')!=ident:
            return None
        return {tuple(v):(m,n) for v,m,n in s['pieces']}

    got=cached(identity())
    if got is not None:
        return got
    with _LOCKS_GUARD:
        lock=_LOCKS.setdefault(str(side),threading.Lock())
    with lock:
        ident=identity()
        got=cached(ident)
        if got is not None:
            return got
        z=tifffile.imread(zp)                           # front to back: one sequential read
        mask=tifffile.imread(mp) if mp.exists() else None
        window=ledger.get('window',{})
        c0,c1=window.get('col0'),window.get('col1')
        if z.ndim!=2 or (c0 is not None and c1 is not None and z.shape[1]<c1-c0+1) or (mask is not None and mask.shape!=z.shape):
            raise ValueError(f'{segment}: invalid block node grid')
        got={}
        for values in ledger['pieces']:
            got[tuple(values)]=_piece_evidence(z,mask,dict(zip(ledger['piece_fields'],values)))
        del z,mask
        if write:
            tmp=side.with_name(side.name+f'.{os.getpid()}.{threading.get_ident()}.tmp')
            try:
                tmp.write_text(json.dumps(dict(schema=SIDECAR_SCHEMA,identity=ident,
                                               pieces=[[list(v),m,n] for v,(m,n) in got.items()])),encoding='utf-8')
                tmp.replace(side)
            except OSError:                             # a read-only or full disk only costs the cache
                tmp.unlink(missing_ok=True)
        return got


def _intersects(rect, windows):
    return windows is None or any(rect[0]<w[2] and w[0]<rect[2] and rect[1]<w[3] and w[1]<rect[3]
                                  for w in windows)


def piece_turns(report_path, z_top_to_bottom, cache=None, fragments=None):
    """The existing upright-page rule, applied to each block's local grid.

    Only blocks/pieces used by these fragments are measured. At most 64 rows
    and 64 columns per piece are sampled; differences still use adjacent rows.
    The evidence comes from block_evidence (one sequential read per block, kept
    beside its ledger). A cache entry includes the actual ledger/grid stamps, so
    appending or replacing a block cannot reuse another generation's
    orientation.
    """
    report_path=Path(report_path)
    if not report_path.exists():
        return None
    report=_read(report_path)
    if not report.get('blocks'):
        return None
    windows=None if fragments is None else [f['source'] for f in fragments]
    out=[]
    for block in report['blocks']:
        c0,c1=int(block['col0']),int(block['col1'])
        if windows is not None and not any(c0<w[2] and w[0]<c1 for w in windows):
            continue
        ledger_path=TE.local_path(block['ledger'])
        if not ledger_path.exists():
            # 2026-10-24: 56 of the PHerc1203 c21 box's block ledgers were gone (a cleanup) and every workspace rewrite
            # died on the first of them, so a retired sheet stayed listed. A block without its render ledger supplies
            # no orientation evidence (its pieces show unturned), exactly as missing geometry does below.
            print(f'[block orientation] {report_path.name}: block {block.get("k")} has no ledger at {ledger_path}; '
                  f'its pieces get no turn', file=sys.stderr, flush=True)
            continue
        ledger=_read(ledger_path)
        window=ledger.get('window',{})
        if (window.get('col0'),window.get('col1'))!=(c0,c1):
            if str(block.get('k','')).startswith('cu:'):
                continue  # Historical pre-versioned append entry, as in label_port.Sheet.
            raise ValueError(f'{ledger_path}: block window disagrees with its layer report')
        segment=TE.local_path(ledger['segment'])
        zp,mp=segment/'z.tif',segment/'mask.tif'
        if not zp.exists():
            # 2026-11-14: the PHerc0483A 21^3 sheet came back for re-annotation with its block ledgers but not their
            # tifxyz segments (a cleanup), and its line build died on the first z.tif. As a missing ledger above: a
            # block without its geometry supplies no orientation evidence (its pieces show unturned).
            print(f'[block orientation] {report_path.name}: block {block.get("k")} has no tifxyz at {segment}; '
                  f'its pieces get no turn', file=sys.stderr, flush=True)
            continue
        identity=(_stamp(ledger_path),_stamp(zp),_stamp(mp) if mp.exists() else None,bool(z_top_to_bottom))
        evidence=None
        for values in ledger['pieces']:
            q=dict(zip(ledger['piece_fields'],values))
            global_rect=[c0+q['col0']-1,q['row0']-1,c0+q['col1'],q['row1']]
            if not _intersects(global_rect,windows):
                continue
            key=('block-piece-orientation-64',identity,tuple(values))
            if cache is not None and key in cache:
                turn=cache[key]
            else:
                if evidence is None:
                    evidence=block_evidence(ledger_path,ledger)
                median,samples=evidence.get(tuple(values),(None,0))
                if median is None:
                    turn=None  # Missing geometry supplies no orientation evidence.
                else:
                    up_is_bottom=(median>0)!=bool(z_top_to_bottom)
                    reflected=int(q['reflected'])
                    name=('flip_ud' if up_is_bottom else 'flip_lr') if reflected else ('rot180' if up_is_bottom else 'none')
                    turn=dict(col0=c0+q['col0'],col1=c0+q['col1'],row0=q['row0'],row1=q['row1'],
                              reflected=reflected,dz_drow=round(median,4),t=name,samples=int(samples))
                if cache is not None:
                    cache[key]=turn
            if turn is not None:
                out.append(turn)
    return out


def selftest():
    """A report whose blocks have no ledger, or a ledger whose tifxyz is gone, gives no turns and raises nothing;
    scratch under <repo>/selftest/block_orientation, removed after a pass."""
    import selftest_scratch as SS
    fails = []
    with SS.scratch('block_orientation') as d:
        led = d / 'b01_ledger.json'
        led.write_text(json.dumps(dict(window=dict(col0=100, col1=200), segment=str(d / 'gone_tifxyz'),
                                       piece_fields=['col0', 'col1', 'row0', 'row1', 'reflected'],
                                       pieces=[[1, 50, 1, 40, 0]])), encoding='utf-8')
        rep = d / 'report.json'
        rep.write_text(json.dumps(dict(blocks=[dict(k=0, col0=0, col1=100, ledger=str(d / 'missing_ledger.json')),
                                               dict(k=1, col0=100, col1=200, ledger=str(led))])), encoding='utf-8')
        try:
            got = piece_turns(rep, True)
            if got != []:
                fails.append(f'turns from blocks without geometry: {got}')
        except Exception as e:                         # noqa: BLE001
            fails.append(f'raised {type(e).__name__}: {e}')
        if fails:
            raise AssertionError(fails)
    return fails


if __name__ == '__main__':
    if sys.argv[1:] == ['selftest']:
        try:
            f = selftest()
        except AssertionError as e:
            f = e.args[0]
        print('block_orientation selftest:', 'PASS' if not f else f'FAIL {f}')
        sys.exit(1 if f else 0)
