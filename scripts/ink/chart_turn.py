"""chart_turn.py -- turn a chart (a strip piece) of a sheet on its page and re-flow the sheet (2026-10-24, the user:
"specify that a given chart in a sheet is the wrong orientation and must be rotated 90 degrees (and then all charts in
the sheet should shuffle to make room for it ... store things per chart and do the assembly of lines/sheets in the
annotator separately so that we can just do things like this without stomping on other people's bitmap images").

    python scripts/ink/chart_turn.py turn --sheet <prefix | sheet> --piece <N> --rot <90|180|270> [--flip] [--dry-run]
    python scripts/ink/chart_turn.py status --sheet <prefix | sheet>

The turn is relative to what the annotator shows now (it composes with the piece's recorded turn). Under the
workspace's exclusive writer gate:
  1. the sheet's turn record (<strip ledger stem>.turns.json: every piece's turn, cumulative, with history) takes it;
  2. sheet_strip --repack (the engine of record) re-plans the page from the sheet's own block masks with every turned
     piece laid turned (a 90-degree piece is its height wide); the current strip ledger is kept as <stem>.v<N>.json and
     the new plan becomes the ledger, its "repack" member saying from what, with which turns, when;
  3. the sheet's accepted close-up patches are re-anchored to their pieces' new places on the page (a patch whose
     pieces no longer sit together is DETACHED: its pieces show again as the strip has them, the patch keeps its data
     and waits for a new close-up; reported);
  4. the sheet's line packs are rebuilt from the new plan (readerv2_annotate.build_region: windows into the sheet
     volume, no copies, no inference); the old packs MOVE to region_history/<key>/turn_<run>/ (reopenable; nothing is
     overwritten in place);
  5. the base maps are PROJECTED from the old packs through the source frame (a chart's map does not depend on where
     the chart lies on the page: no re-inference), and so are the labels: every labelled pixel lands on the same
     papyrus, as exact-run strokes in a fresh log; the old logs and masks go to labels/turned/<run>/before/;
  6. workspace.json is rewritten for the sheet's lines; the annotator reloads them.
A chart's data never changes here: only where it lies and which way it faces.
"""
import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'scripts' / 'ink'), str(ROOT / 'scripts' / 'first_letters')]
import engine_audit  # noqa: E402
import fragment_turn as FT  # noqa: E402
import label_port as LP  # noqa: E402
import line_stack as LS  # noqa: E402
import readerv2_annotate as A  # noqa: E402
import fl10_ink_hunt as H  # noqa: E402
from workspace_lock import global_writer_gate, locked, write_json_atomic  # noqa: E402

SCHEMA = 'chart-turn-v1'
LABEL_FILES = re.compile(r'^(edits|undone|annotator_undo|ink|notink|unsure|bad)(\.|_)')   # <name>_<this>


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


# ------------------------------------------------------------------------------------------------------ the sheet
def sheet_spec(cfg, key):
    """The config's sheet entry named by its prefix or its sheet id."""
    for s in cfg.get('sheets', []):
        if key in (s.get('prefix'), s.get('sheet')):
            return s
    raise SystemExit(f'no sheet {key!r} in the config (prefixes: {[s.get("prefix") for s in cfg.get("sheets", [])]})')


def ledger_path(cfg, spec):
    cs = A.sheet_cfg(cfg, spec)
    return A.sheet_input(cs, spec, 'strip_ledger')


def turns_path(ledger):
    return ledger.with_name(ledger.stem + '.turns.json')


def read_turns(ledger):
    p = turns_path(ledger)
    return H.read(p) if p.exists() else dict(schema=SCHEMA, turns={}, history=[])


def piece_turn(rec, piece):
    t = rec['turns'].get(str(piece))
    return FT.normalize(t['rot'], t['flip']) if t else FT.IDENTITY


def sheet_blocks(cfg, spec):
    """(col0, sheet mask path) of the sheet's original blocks, in column order: sheet_strip --plan's inputs."""
    cs = A.sheet_cfg(cfg, spec)
    box = spec['box']
    rep = H.read(A.sheet_input(cs, spec, 'report'))
    out = []
    for b in rep.get('blocks', []):
        if str(b.get('k', '')).startswith('cu:') or b.get('closeup') or not b.get('ledger'):
            continue
        led = H.read(ROOT / b['ledger'])
        out.append((int(b['col0']), str(led['sheet_mask'])))
    if not out:
        raise SystemExit(f"{box}: its layers report names no original blocks (no sheet masks to re-plan from)")
    return sorted(out)


def repack(ledger, plan, blocks, turns_rec, out_stem, log=log):
    """sheet_strip --repack on the sheet's blocks with the record's turns -> the new plan (dict)."""
    tool = engine_audit.resolve('sheet_strip')
    exe = ROOT / tool['path']
    tj = Path(str(out_stem) + '.turns_input.json')
    tj.parent.mkdir(parents=True, exist_ok=True)
    H.write(tj, dict(turns=[[int(p), t['rot'], 1 if t['flip'] else 0] for p, t in sorted(turns_rec['turns'].items(), key=lambda kv: int(kv[0]))]))
    # the blocks in a file (2026-10-25: a 569-block sheet's list is past Windows' 32 k command-line limit)
    bl = Path(str(out_stem) + '.blocks_input.txt')
    bl.write_text(''.join(f'{col0} {mask}\n' for col0, mask in blocks), encoding='utf-8')
    argv = [str(exe), '--repack', str(plan['layout']), str(out_stem), str(plan['source_h']), str(plan['source_w']), str(tj),
            f'@{bl}']
    t0 = time.time()
    env = dict(os.environ)
    if plan.get('max_line_pixels'):
        env['VESUVIUS_STRIP_LINE_PIXELS'] = str(plan['max_line_pixels'])
    r = subprocess.run(argv, capture_output=True, text=True, env=env)
    tail = '\n'.join((r.stderr or '').strip().splitlines()[-3:])
    if r.returncode != 0 or not Path(str(out_stem) + '.json').exists():
        raise SystemExit(f'sheet_strip --repack failed (exit {r.returncode}): {tail}')
    log(f'sheet_strip --repack: {len(blocks)} blocks, {time.time() - t0:.0f}s; {tail.splitlines()[-1] if tail else ""}')
    new = H.read(Path(str(out_stem) + '.json'))
    if len(new['piece_list']) != len(plan['piece_list']) or \
            [p[:4] for p in new['piece_list']] != [p[:4] for p in plan['piece_list']]:
        raise SystemExit('the re-plan segmented the sheet into other pieces than the current ledger: the blocks '
                         'are not the ones the ledger was planned from; nothing changed')
    return new


# --------------------------------------------------------------------------------------------------- patches
def piece_rects(plan, piece):
    """{line: union page rect} of a piece's fragments in a plan, with the fragment's turn."""
    out = {}
    turns = plan.get('fragment_turns') or [None] * len(plan['fragment_list'])
    lines = [dict(zip(plan['line_fields'], v)) for v in plan['line_list']]
    for fr, tn in zip(plan['fragment_list'], turns):
        f = dict(zip(plan['fragment_fields'], fr))
        if f['piece'] != piece:
            continue
        turn = FT.normalize(*tn) if tn else FT.IDENTITY
        fh, fw = FT.turned_shape(f['sy1'] - f['sy0'], f['sx1'] - f['sx0'], turn)
        x0, y0 = plan['margin'] + f['dx'], lines[f['line']]['dy']
        r = out.setdefault(f['line'], dict(rect=[x0, y0, x0 + fw, y0 + fh], turn=turn, n=0))
        r['rect'] = [min(r['rect'][0], x0), min(r['rect'][1], y0), max(r['rect'][2], x0 + fw), max(r['rect'][3], y0 + fh)]
        r['n'] += 1
    return out


def rect_through(rect, block, rel):
    """A page rect inside a piece's page block (both [x0, y0, x1, y1]) -> where it lies once the block is turned by
    rel (its pixels keep their place on the papyrus)."""
    bh, bw = block[3] - block[1], block[2] - block[0]
    xs, ys = FT.source_to_crop_local(np.array([rect[0], rect[2] - 1, rect[0], rect[2] - 1]) - block[0],
                                     np.array([rect[1], rect[1], rect[3] - 1, rect[3] - 1]) - block[1], bh, bw, rel)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def reanchor_patches(spec, old_plan, new_plan, prefix, log=log):
    """The sheet's accepted close-up patches moved with their pieces: {id: note}. A patch keeps its offset from its
    first drop piece's page block (turned with it when the piece turned); every other drop piece must keep the same
    shift and turn, and the pieces must stay on one line, else the patch is detached (its pieces show again)."""
    notes = {}
    for p in spec.get('patches', []):
        pid = p['id']
        if p.get('detached'):
            notes[pid] = 'already detached'
            continue
        pieces = [int(q) for q in p.get('drop_pieces', [])]
        if p.get('whole_region') or not pieces:
            p['detached'] = 'a whole-line close-up cannot follow a re-packed line' if p.get('whole_region') else 'no pieces to follow'
            notes[pid] = 'DETACHED: ' + p['detached']
            continue
        line = p.get('line_index')
        shifts = []
        for q in pieces:
            o, n = piece_rects(old_plan, q), piece_rects(new_plan, q)
            if line not in o or len(n) != 1 or o[line]['n'] != list(n.values())[0]['n']:
                shifts = None
                break
            nl, nr = next(iter(n.items()))
            rel = FT.compose(FT.inverse(o[line]['turn']), nr['turn'])
            shifts.append((nl, o[line]['rect'], nr['rect'], rel))
        if not shifts or len({(s[0], s[3]) for s in shifts}) != 1 or \
                len({(s[2][0] - s[1][0], s[2][1] - s[1][1]) for s in shifts if FT.is_identity(s[3])} | {None}) > 2:
            p['detached'] = 'its pieces no longer sit together on one line with one turn'
            notes[pid] = 'DETACHED: ' + p['detached']
            continue
        nl, orect, nrect, rel = shifts[0]
        moved = {}
        for key in ('page_rect', 'replace_page_rect'):
            if not p.get(key):
                continue
            r = p[key]
            if FT.is_identity(rel):
                moved[key] = [r[0] - orect[0] + nrect[0], r[1] - orect[1] + nrect[1], r[2] - orect[0] + nrect[0], r[3] - orect[1] + nrect[1]]
            else:
                # the patch lies inside the piece's old block (grown to hold it); turned with the block it keeps its
                # papyrus; the new block is the old one turned, placed at nrect
                block = [min(orect[0], r[0]), min(orect[1], r[1]), max(orect[2], r[2]), max(orect[3], r[3])]
                tb = rect_through(block, block, rel)              # the turned block's own extent (origin 0, 0 + size)
                q = rect_through(r, block, rel)
                new_block_origin = [nrect[0] - rect_through(orect, block, rel)[0] + tb[0], nrect[1] - rect_through(orect, block, rel)[1] + tb[1]]
                moved[key] = [q[0] + new_block_origin[0], q[1] + new_block_origin[1], q[2] + new_block_origin[0], q[3] + new_block_origin[1]]
        p.update(moved)
        if not FT.is_identity(rel):
            p['turn'] = FT.turn_json(FT.compose(FT.turn_of(p) if p.get('turn') else FT.IDENTITY, rel))
        p['line_index'] = nl
        p['line'] = f'{prefix}_line{nl + 1:02d}'
        notes[pid] = f"moved to line {nl + 1} at {p['page_rect']}" + ('' if FT.is_identity(rel) else f', turned {rel}')
    for pid, n in notes.items():
        log(f'patch {pid}: {n}')
    return notes


# -------------------------------------------------------------------------------------------------- projection
def project_raster(new_frs, w, h, olds, fill=0, dtype=np.float32):
    """A crop-frame raster of a new line from the old lines' rasters through the source frame: olds =
    [(fragments, array)] (crop frames); for every new fragment, the old fragments covering its source rect (a later
    one over an earlier, as the stack is built) supply the pixels, each block turned back to the source and forward
    with the new fragment's turn. fill where no old fragment has the pixel."""
    out = np.full((h, w), fill, dtype)
    for of_list, _ in olds:
        for of in of_list:
            FT.check_fragment(of)
    for nf in new_frs:
        FT.check_fragment(nf)
        s0, t0, s1, t1 = (int(v) for v in nf['source'])
        blk = np.full((t1 - t0, s1 - s0), fill, dtype)
        hit = False
        for of_list, arr in olds:
            for of in of_list:
                os0, ot0, os1, ot1 = (int(v) for v in of['source'])
                u0, v0, u1, v1 = max(s0, os0), max(t0, ot0), min(s1, os1), min(t1, ot1)
                if u0 >= u1 or v0 >= v1:
                    continue
                xs, ys = FT.source_to_crop(of, [u0, u1 - 1, u0, u1 - 1], [v0, v0, v1 - 1, v1 - 1])
                sub = np.asarray(arr)[int(ys.min()):int(ys.max()) + 1, int(xs.min()):int(xs.max()) + 1]
                blk[v0 - t0:v1 - t0, u0 - s0:u1 - s0] = FT.unapply(sub, FT.turn_of(of))
                hit = True
        if hit:
            c0, r0, c1, r1 = (int(v) for v in nf['crop'])
            out[r0:r1, c0:c1] = FT.apply(blk, FT.turn_of(nf))
    return out


def project_base_maps(ws, new_infos, old_infos, run, log=log):
    """Each new line's base map (base_prob.npy + the explorer's ft_maps base tif) and layer-reversed control from the
    old packs; checks carried (base_sha256 when every old pack's base is the same checkpoint)."""
    olds, old_rev, shas = [], [], set()
    for o in old_infos:
        d = o['_history'] / 'region'
        if (d / 'base_prob.npy').exists():
            olds.append((o['fragments'], np.load(d / 'base_prob.npy', mmap_mode='r')))
            if o.get('checks', {}).get('base_sha256'):
                shas.add(o['checks']['base_sha256'])
            cat = H.read(d / 'maps' / 'catalog.json') if (d / 'maps' / 'catalog.json').exists() else []
            for c in cat:
                if c.get('id', '').startswith(('base_reverse_', 'rv2_reverse')) and (d / 'maps' / c['file']).exists():
                    import tifffile
                    old_rev.append((o['fragments'], tifffile.imread(d / 'maps' / c['file']), c))
    if not olds:
        log('no base maps in the old packs: the new lines take theirs from `readerv2_annotate.py basemaps`')
        return {}
    sha = next(iter(shas)) if len(shas) == 1 else None
    out = {}
    for info in new_infos:
        name = info['name']
        d = ws / 'regions' / name
        from PIL import Image
        valid = np.asarray(Image.open(d / 'valid.png')) > 0
        prob = project_raster(info['fragments'], info['width'], info['height'], olds, 0.0, np.float32)
        prob[~valid] = 0
        A.save_npy(d / 'base_prob.part.npy', prob.astype(np.float16))
        (d / 'base_prob.part.npy').replace(d / 'base_prob.npy')
        A.write_map(d / 'ft_maps' / f"{name}_k+00_base_{A.MAP_TAG}.tif", prob, valid)
        info.setdefault('checks', {})
        info['checks']['base_source'] = f'projected from the previous packs through the source frame (chart_turn {run}; no re-inference)'
        if sha:
            info['checks']['base_sha256'] = sha
        info['checks']['forward_share_ge_05'] = float((prob[valid] >= 0.5).mean()) if valid.any() else 0.0
        if old_rev:
            rev = project_raster(info['fragments'], info['width'], info['height'], [(f, a) for f, a, _ in old_rev], 0, np.uint8)
            rev[~valid] = 0
            c = old_rev[0][2]
            cat_p = d / 'maps' / 'catalog.json'
            cat = [e for e in (H.read(cat_p) if cat_p.exists() else []) if e.get('id') != c['id']]
            fn = f"{name}_{c['id']}.tif"
            import tifffile
            tifffile.imwrite(d / 'maps' / fn, rev, compression='zlib')
            cat.append(dict(c, file=fn, source=f"{c.get('source', '')} (projected: chart_turn {run})"))
            H.write(cat_p, cat)
            info['checks']['reverse_share_ge_05'] = float((rev[valid] >= 128).mean()) if valid.any() else 0.0
        H.write(d / 'region.json', info)
        out[name] = dict(base_px=int((prob > 0).sum()), reverse=bool(old_rev))
        log(f"{name}: base map projected ({out[name]['base_px']:,} px" + (', reverse control too)' if old_rev else ')'))
    return out


def project_labels(ws, new_infos, old_infos, run, log=log):
    """Every old line's labels (its log replayed: class and painted depth per pixel) and bad pixels onto the new
    lines, as exact-run strokes in fresh logs; the new lines' previous label files (the old lines' own, by name) go to
    labels/turned/<run>/before/ first."""
    lab = ws / 'labels'
    before = lab / 'turned' / run / 'before'
    olds_c, olds_d, olds_b = [], [], []
    for o in old_infos:
        shape = (o['height'], o['width'])
        src = o['_history'] / 'labels'
        if not any(src.glob(f"{o['name']}_edits.jsonl")) and not any(src.glob(f"{o['name']}_bad_edits.jsonl")):
            continue
        cls, dep, _ = LP.replay(src, o['name'], shape)
        bad = A.replay_bad(src, o['name'], shape)
        olds_c.append((o['fragments'], cls))
        olds_d.append((o['fragments'], dep))
        olds_b.append((o['fragments'], bad.astype(np.uint8)))
    moved = []
    for info in new_infos:
        for p in label_files(ws, info['name']):
            before.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), str(before / p.name))
            moved.append(p.name)
    if not olds_c:
        log('no labels on the old packs')
        return dict(moved=moved, lines={})
    t_base = datetime.datetime.now(datetime.timezone.utc)
    prov = dict(tool='scripts/ink/chart_turn.py v1', run=run, note='the same papyrus pixels after the sheet was re-packed')
    done = {}
    for info in new_infos:
        name, shape = info['name'], (info['height'], info['width'])
        cls = project_raster(info['fragments'], info['width'], info['height'], olds_c, 0, np.uint8)
        dep = project_raster(info['fragments'], info['width'], info['height'], olds_d, 0, np.int16)
        bad = project_raster(info['fragments'], info['width'], info['height'], olds_b, 0, np.uint8) > 0
        if not cls.any() and not bad.any():
            continue
        recs = LP.records(cls, dep, name, prov, t_base) if cls.any() else []
        if recs:
            with open(lab / f'{name}_edits.jsonl', 'w', encoding='utf-8') as fh:
                for e in recs:
                    fh.write(json.dumps(e) + '\n')
            got, _, _ = LP.replay(lab, name, shape)
            if not np.array_equal(got, cls):
                raise RuntimeError(f'{name}: the written strokes do not replay to the projected labels')
            LP.masks_png(lab, name, cls)
        if bad.any():
            from PIL import Image
            rec = dict(t=t_base.isoformat(), cls='bad', erase=False, radius=0, pts=LP.runs_of(bad), view={}, port=prov)
            (lab / f'{name}_bad_edits.jsonl').write_text(json.dumps(rec) + '\n', encoding='utf-8')
            Image.fromarray(np.where(bad, 255, 0).astype(np.uint8)).save(lab / f'{name}_bad.png')
        done[name] = dict(strokes=len(recs), ink=int((cls == 1).sum()), notink=int((cls == 2).sum()), unsure=int((cls == 3).sum()),
                          bad=int(bad.sum()))
        log(f"{name}: labels projected: {done[name]}")
    return dict(moved=moved, lines=done)


def label_files(ws, name):
    out = []
    for p in sorted((ws / 'labels').glob(name + '_*')):
        if LABEL_FILES.match(p.name[len(name) + 1:]):
            out.append(p)
    return out


# ------------------------------------------------------------------------------------------------------ the turn
def history_key(name):
    import hashlib
    return hashlib.sha256(name.encode()).hexdigest()[:20]


def retire_packs(ws, names, run, reason):
    """The lines' current packs moved (not copied) to region_history/<key>/turn_<run>/region, their label files
    copied beside; returns the old region infos (with '_history' = the history folder)."""
    olds = []
    for name in names:
        src = ws / 'regions' / name
        if not (src / 'region.json').exists():
            continue
        info = H.read(src / 'region.json')
        home = ws / 'region_history' / history_key(name) / f'turn_{run}'
        home.mkdir(parents=True, exist_ok=False)
        shutil.move(str(src), str(home / 'region'))
        (home / 'labels').mkdir()
        for p in label_files(ws, name):
            shutil.copy2(p, home / 'labels' / p.name)
        H.write(home / 'snapshot.json', dict(schema='chart-turn-retired-pack-v1', region=name, run=run, reason=reason,
                                             retired_utc=now(), region_json=info, labels=[p.name for p in (home / 'labels').iterdir()]))
        info['_history'] = home
        olds.append(info)
    return olds


def turn(key, piece, rot, flip=False, dry_run=False, run=None, log=log):
    cfg = A.config()
    spec = sheet_spec(cfg, key)
    prefix = spec['prefix']
    ws = A.ws_dir()
    ledger = ledger_path(cfg, spec)
    if not ledger.exists():
        raise SystemExit(f'{ledger}: no strip ledger for {prefix}')
    plan = H.read(ledger)
    for k in ('layout', 'source_h', 'source_w', 'piece_list'):
        if k not in plan:
            raise SystemExit(f'{ledger}: not a sheet_strip plan ledger (no {k}): this sheet cannot be re-packed')
    n_pieces = len(plan['piece_list'])
    if not 0 <= int(piece) < n_pieces:
        raise SystemExit(f'piece {piece} is not one of the sheet\'s {n_pieces} pieces')
    rec = read_turns(ledger)
    was = piece_turn(rec, piece)
    new = FT.compose(was, FT.normalize(rot, flip))
    run = run or time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
    log(f'{prefix}: piece {piece} turn {was} -> {new} (requested rot {rot}{", flip" if flip else ""}); run {run}')
    rec['turns'][str(piece)] = dict(rot=new[0], flip=new[1])
    rec['history'].append(dict(run=run, piece=int(piece), requested=dict(rot=int(rot) % 360, flip=bool(flip)),
                               before=dict(rot=was[0], flip=was[1]), after=dict(rot=new[0], flip=new[1]), utc=now(),
                               dry_run=bool(dry_run)))
    blocks = sheet_blocks(cfg, spec)
    out_dir = ledger.parent / 'repacks' / prefix
    out_dir.mkdir(parents=True, exist_ok=True)
    new_plan = repack(ledger, plan, blocks, rec, out_dir / f'{ledger.stem}.repack_{run}', log)
    turned = sum(1 for t in (new_plan.get('piece_turns') or []) if t[0] or t[1])
    log(f'new plan: {len(new_plan["line_list"])} lines, {len(new_plan["fragment_list"])} fragments, {turned} turned piece(s); '
        f'page {new_plan["page_w"]} x {new_plan["page_h"]} (was {plan["page_w"]} x {plan["page_h"]})')
    report = dict(schema=SCHEMA, run=run, sheet=spec['sheet'], prefix=prefix, piece=int(piece), turn=dict(rot=new[0], flip=new[1]),
                  ledger=str(ledger), plan_new=str(out_dir / f'{ledger.stem}.repack_{run}.json'), dry_run=bool(dry_run),
                  lines_before=len(plan['line_list']), lines_after=len(new_plan['line_list']), started_utc=now())
    if dry_run:
        log('dry run: the plan is written beside the ledger; nothing else changed')
        H.write(out_dir / f'report_{run}.json', report)
        return report
    with global_writer_gate(ws / 'closeups' / 'workspace.lock', timeout=None,
                            on_wait=lambda s: log(f'waiting for the workspace writer gate ({s:.0f}s)')):
        # the config: the sheet's patches re-anchored, the turn noted
        with locked(ws / 'closeups' / 'config.lock', timeout=600):
            cfg = A.config()
            spec = sheet_spec(cfg, key)
            (out_dir / 'config_backups').mkdir(exist_ok=True)
            shutil.copy2(A.CONFIG, out_dir / 'config_backups' / f'readerv2_annotate_{run}.json')
            report['patches'] = reanchor_patches(spec, plan, new_plan, prefix, log)
            spec.setdefault('chart_turns', []).append(rec['history'][-1])
            write_json_atomic(A.CONFIG, cfg)
        # the ledger: history kept, the new plan current
        n = len([p for p in ledger.parent.glob(f'{ledger.stem}.v*.json')]) + 1
        shutil.copy2(ledger, ledger.with_name(f'{ledger.stem}.v{n}.json'))
        new_plan['repack'] = dict(schema=SCHEMA, run=run, from_version=f'{ledger.stem}.v{n}.json',
                                  turns=rec['turns'], history=rec['history'], utc=now())
        H.write(ledger, new_plan)
        H.write(turns_path(ledger), rec)
        # the lines
        specs = A.line_regions(spec, cfg, ledger=new_plan)
        names = [s['name'] for s in specs]
        old_names = sorted({r['name'] for r in A.ws_regions(ws) if r.get('sheet') == spec['sheet'] and r.get('line') is not None
                            and not r['name'].startswith('cu')} | set(names))
        olds = retire_packs(ws, old_names, run, f'chart_turn: piece {piece} turned {new}')
        log(f'{len(olds)} old pack(s) retired to region_history (moved, not copied); building {len(names)} line(s)')
        todo = [(A.build_region, s) for s in specs]
        built = []
        for part in A.stack_batches(todo, cfg):
            stacks = A.one_pass_stacks(part, cfg)
            for fn, s in part:
                built.append(fn(s, cfg, ws, stacks.pop(s['name'], None)))
        infos = [i for i, _, _ in built]
        report['base_maps'] = project_base_maps(ws, infos, olds, run, log)
        report['labels'] = project_labels(ws, infos, olds, run, log)
        for info in infos:                               # region.json as projected (base maps wrote theirs)
            d = ws / 'regions' / info['name']
            cur = H.read(d / 'region.json')
            cur['turned'] = dict(run=run, piece=int(piece), turn=dict(rot=new[0], flip=new[1]))
            H.write(d / 'region.json', cur)
            info.update(cur)
        A.write_workspace(ws, cfg, specs, infos, updated_names=names)
        A._RASTERS.clear()
        report.update(lines=names, retired=[str(o['_history']) for o in olds], finished_utc=now())
        H.write(out_dir / f'report_{run}.json', report)
    log(f"done: {len(names)} line(s) rebuilt; report {out_dir / f'report_{run}.json'}")
    return report


def status(key):
    cfg = A.config()
    spec = sheet_spec(cfg, key)
    ledger = ledger_path(cfg, spec)
    plan = H.read(ledger) if ledger.exists() else {}
    rec = read_turns(ledger)
    print(json.dumps(dict(sheet=spec['sheet'], ledger=str(ledger), pieces=len(plan.get('piece_list', [])), lines=len(plan.get('line_list', [])),
                          turned=rec['turns'], history=rec['history'], repack=plan.get('repack'),
                          patches=[dict(id=p['id'], line=p.get('line_index'), detached=p.get('detached')) for p in spec.get('patches', [])]),
                     indent=1))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('turn')
    t.add_argument('--sheet', required=True)
    t.add_argument('--piece', type=int, required=True)
    t.add_argument('--rot', type=int, default=90)
    t.add_argument('--flip', action='store_true')
    t.add_argument('--dry-run', action='store_true')
    t.add_argument('--run', default=None)
    s = sub.add_parser('status')
    s.add_argument('--sheet', required=True)
    a = ap.parse_args(argv)
    if a.cmd == 'turn':
        turn(a.sheet, a.piece, a.rot, a.flip, a.dry_run, a.run)
        return 0
    return status(a.sheet)


if __name__ == '__main__':
    sys.exit(main())
