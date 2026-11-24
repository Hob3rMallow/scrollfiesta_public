"""Space-filling exemplar squares around First Letters submission areas (2026-10-09, user: "figure out how to
meaningfully and usefully extend the five submission areas in pherc0211. We need them as exemplar sheets/candidates,
and they need to be proper, space-filling squares").

One area = one close-up (the frozen ink_closeup, C): the area's columns of the assembled sheet, widened about the
user's box, all rows, become ONE fused surface (robust local quadrics, holes and segmentation gaps filled with
provenance kept) in an isometric frame, and pool charts of the WHOLE bottom-up run -- the small pieces the minimum
piece left out of the sheet included -- are adopted by 3-D contact; then completion passes (surface_source = the
previous pass) adopt more until a pass adds < min_gain of the surface.  Surface only: the render, the ink and the
claim square come from fl_submission.py (villa vc_render_tifxyz, G12k).  This script only writes configs and runs
the C tool.

    python/.venv/Scripts/python.exe -u scripts/first_letters/fl_squares.py <squares config.json> <area id>
"""
import json
from itertools import count
import math
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from pipeline_progress import Progress, report, run_logged


def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def surface_size(d, stem):
    r = json.loads((d / f'{stem}_surface_report.json').read_text())
    return int(r['surface']['verts']), r


def run_closeup(exe, cfg_path, logp):
    return run_logged([exe, cfg_path, '--stop-after', 'surface'], logp, check=False)


def main(cfg_file, area_id):
    C = json.loads(Path(cfg_file).read_text(encoding='utf-8'))
    minimum = float(C.get('min_gain', 0.01))
    if not math.isfinite(minimum) or minimum <= 0:
        raise ValueError('Completion min_gain must be finite and positive.')
    A = next(a for a in C['areas'] if a['id'] == area_id)
    exe = ROOT / C['ink_closeup']
    base = ROOT / C['out'] / area_id
    stem0 = f"{C['name']}_{area_id}_closeup"
    d0 = base / 'closeup'
    d0.mkdir(parents=True, exist_ok=True)
    cfg0 = dict(_doc=f"{C['name']} {area_id}: {A['why']}", id=stem0, out_dir=str(d0), layout=C['layout'], pool=C['pool'],
                raw=C['raw'], axis=C['axis'], voxel_um=C['voxel_um'], seed_box=A['seed_box'], grow_px=C['grow_px'],
                complete_gaps=bool(C.get('complete_gaps', True)), title=f"{C['title']} {area_id}",
                seed_all_pieces=bool(C.get('seed_all_pieces',False)),
                z_top_to_bottom=bool(C.get('z_top_to_bottom', True)))
    if C.get('seed_surface'):
        import closeup_seed
        with Progress(base / 'progress.json').stage('seed_input', 'Loading the selected rendered papyrus'):
            cfg0['layout'] = str(closeup_seed.prepare(C['seed_surface'], A['seed_box'], C['grow_px'], base/'seed_layout'))
    (d0 / f'{stem0}.json').write_text(json.dumps(cfg0, indent=1))
    t0 = time.time()
    if not (d0 / f'{stem0}_surface_report.json').exists() or not (d0 / f'{stem0}_surface.vmesh').is_file():
        with Progress(base / 'progress.json').stage('seed', 'Fitting the selected papyrus'):
            rc = run_closeup(exe, d0 / f'{stem0}.json', d0 / 'ink_closeup.log')
            if rc != 0:
                raise SystemExit(f'{area_id}: close-up exit {rc} (see {d0}/ink_closeup.log)')
    prev, rep = surface_size(d0, stem0)
    if prev <= 0:
        raise ValueError('Close-up seed produced no surface.')
    log(f'{area_id}: close-up {prev:,} verts ({time.time() - t0:.0f}s); adopt {rep.get("adopt")}')
    passes, src_dir, src_stem = [], d0, stem0
    for k in count(1):
        report(stage=f'completion {k}', text=f'Connecting nearby papyrus, pass {k}')
        stem = f'{stem0}_grow{k}'
        d = base / f'grow{k}'
        d.mkdir(parents=True, exist_ok=True)
        cfg = dict(cfg0, id=stem, out_dir=str(d), surface_source=str(src_dir / src_stem),
                   _doc=f'completion pass {k} of {stem0}: frame = {src_stem}, pool = the whole bottom-up run')
        (d / f'{stem}.json').write_text(json.dumps(cfg, indent=1))
        t = time.time()
        if not (d / f'{stem}_surface_report.json').exists() or not (d / f'{stem}_surface.vmesh').is_file():
            rc = run_closeup(exe, d / f'{stem}.json', d / 'ink_closeup.log')
            if rc != 0:
                raise SystemExit(f'{area_id}: completion pass {k} exit {rc}; unfinished, retry required')
        n, rep = surface_size(d, stem)
        if n <= 0 or not (d / f'{stem}_surface.vmesh').is_file():
            raise ValueError(f'Completion pass {k} produced no surface.')
        gain = n / max(prev, 1) - 1.0
        passes.append(dict(k=k, verts=n, gain=round(gain, 4), adopted=(rep.get('adopt') or {}).get('charts'),
                           seconds=round(time.time() - t, 1)))
        report(text=f'Pass {k} complete: {n:,} surface vertices, {gain:+.1%} change')
        log(f'{area_id}: pass {k}: {n:,} verts ({100 * gain:+.1f}%), {passes[-1]["adopted"]} charts adopted')
        src_dir, src_stem = d, stem
        if gain < minimum:
            break
        prev = n
    out = dict(area=area_id, final_dir=str(src_dir), final_stem=src_stem, passes=passes, seed_box=A['seed_box'],
               seconds=round(time.time() - t0, 1), stop_reason='min_gain')
    (base / f'{area_id}_closeup_summary.json').write_text(json.dumps(out, indent=1))
    log(f'{area_id}: DONE -> {src_dir / src_stem} ({out["seconds"]:.0f}s)')
    return 0


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:]))
