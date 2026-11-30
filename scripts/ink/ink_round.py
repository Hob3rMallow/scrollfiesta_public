"""The annotator's retrain button: one fine-tuning round on everything (vesuvius-c-4e, the user 2026-10-16).

The user: "I want a button that I can click to do what I normally do by telling you to do it. it should do the gmm and
it should run on everything, generating a new fine tuned model. (no leave one outs, yes OOF, yes gmm/dividemix)". Asked
which strokes, the user chose every stroke on every strip of the scroll on screen.

    python/.venv/Scripts/python.exe scripts/ink/ink_round.py round --workspace WS --scroll SCROLL [--sheet PREFIX]
    python/.venv/Scripts/python.exe scripts/ink/ink_round.py submit --workspace WS --scroll SCROLL [--sheet PREFIX] [--machine NAME]
    python/.venv/Scripts/python.exe scripts/ink/ink_round.py use-button [--workspace WS]
    python/.venv/Scripts/python.exe scripts/ink/ink_round.py --selftest

`submit` is the button's lightweight command. It is set in workspace.json as finetune {script: scripts/ink/ink_round.py,
args: ["submit"]}, and the annotator appends --workspace and --scroll. It submits `round` with offload enabled: local
or remote CUDA training, followed by parallel maps on configured GPUs.
`--machine NAME` selects a configured SSH worker for training or an existing run’s maps.
`use-button` points a workspace there. Each round makes
one new run rNN in WS/finetune:

  1. snapshot  a stable copy of the stroke logs of the scroll's served strips (ink_refresh.copy_labels), saved to
               rNN/labels_snapshot
  2. labels    readerv2_annotate.build_labels for the scroll, on every served strip. Previews, drafts and retired
               lines are left out, and a no-train area still never trains.
  3. OOF       label_contradictions' out-of-fold filter. This is the ink-refresh lane's protocol without its outer
               candidate hold-out:
               - six site-grouped folds;
               - one plain anchored model per fold, trained from the base;
               - an out-of-fold probability for every labelled pixel;
               - ink labels with p_oof < 0.5 are removed, and every not-ink label is kept (rNN/oof).
               With fewer labelled sites than folds there is one fold per site. With a single site there are no
               out-of-fold scores, and the round says so.
  4. model     the base (main_p30m, the user's standing rule) tuned on the filtered labels with the workspace's
               GMM/DivideMix recipe (finetune.robust, the ink-only GMM). Saved as rNN/<scroll>/fold_all/model.pth.
  5. maps      that model over EVERY served strip of the scroll, whole strips, with the same inference as the base
               maps (predict_crop). Saved as <strip>/ft_maps/<strip>_k+00_ftall-rNN_readerv2bq.tif, the annotator's
               "@ft: newest fine-tune" overlay (the highest rNN wins).

--sheet PREFIX (2026-10-30, the user: "fine-tune on those annotations and get that back in the annotator please (on pe18
only)") limits the round to the served strips whose names start with PREFIX (one sheet's lines, e.g.
PHerc0306Bc32bk2pe18_z07808_): only their strokes are snapshotted, so only they train, and only they get the new maps.
The model is still the scroll's (per-scroll rule); other sheets of the scroll keep the maps they have.

There are no leave-one-out models, no per-site evaluation folds, no candidate hold-outs and no figures.
rNN/round.json is the record: the sites, the folds, the ink removed, the model's receipt, the strips mapped and the
timings. rNN/status.json holds the stage the run is in.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import gc
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'scripts' / 'ink'), str(ROOT / 'scripts' / 'first_letters')]

BASE_REQUIRED = 'main_p30m'      # the user, 2026-10-16: the ink base is always main_p30m
MIN_OOF_SITES = 2                # with fewer labelled sites there are no out-of-fold scores, so no filter
SCRIPT = 'scripts/ink/ink_round.py'
ARGS = ['submit']
BUDGET_SECONDS = 300
ROUND = ('annotator retrain button (user 2026-10-16): OOF filter (site-grouped folds, ink p_oof < 0.5 removed, '
         'not-ink kept), then the GMM/DivideMix tune on every stroke of the scroll from the base; maps on every '
         'served strip; no leave-one-out')


def say(kind, text):
    print(f'[orch] {kind} {text}', flush=True)


def round_elapsed(attempts, finished_utc):
    """Wall time since the first attempt, including interrupted attempts and waits."""
    def epoch(value):
        return datetime.fromisoformat(value.replace('Z', '+00:00')).timestamp()
    return round(epoch(finished_utc) - min(epoch(a['started_utc']) for a in attempts), 3)


def free_gpu():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def served_regions(ws, scroll, A, sheet=None):
    """The scroll's served strips: readerv2_annotate.ws_regions leaves out previews, pipeline previews and drafts.
    With `sheet`, only the strips of that sheet (sheet_strips)."""
    return sheet_strips([r for r in A.ws_regions(ws) if A.scroll_of(r) == scroll], sheet)


def sheet_strips(regs, sheet):
    """The strips whose names start with the sheet prefix (all of them without one)."""
    return [r for r in regs if not sheet or r['name'].startswith(sheet)]


def map_name(region, run, tag):
    """The fine map's file name. The annotator's "@ft" overlay takes the highest run after 'ftall-r' at a depth tag."""
    return f'{region}_k+00_ftall-{run}_{tag}.tif'


def check_base(spec):
    label = str(spec.get('label', ''))
    if BASE_REQUIRED not in label:
        raise SystemExit(f'the ink base is always {BASE_REQUIRED} (the user, 2026-10-16); this scroll reads '
                         f'{label or spec.get("checkpoint")!r}')
    return spec


def check_robust(robust):
    if not (robust or {}).get('gmm'):
        raise SystemExit('the round tunes with the GMM/DivideMix recipe: workspace.json finetune.robust needs '
                         '"gmm": true')
    return dict(robust)


def site_count(labels):
    import numpy as np
    sites = set()
    for lab in labels.values():
        sites.update(int(s) for s in np.unique(lab['site'][lab['pos'] | lab['neg']]).tolist())
    return len(sites)


def resumable_run(ws, job, scroll):
    """The unfinished round this orchestrator job already started. When the job is requeued (a pre-emption or a
    reboot), it resumes that run, keeping its snapshot, folds, scores and finished strips. A new click is a new job,
    so it makes a new run from the strokes as they are then. A round that failed is not resumed."""
    if not job:
        return None
    for p in sorted((ws / 'finetune').glob('r[0-9]*'), key=lambda q: q.name, reverse=True):
        st = p / 'status.json'
        if not p.is_dir() or not st.exists():
            continue
        try:
            s = json.loads(st.read_text(encoding='utf-8-sig'))
        except ValueError:
            continue
        if (str(s.get('job')) == str(job) and s.get('round') == ROUND and s.get('only_scroll') == scroll
                and not s.get('done')):
            return p
    return None


class Scorer:
    """The base and the fold models on the GPU, set up like the historical OOF scorer (exploration_fast inference).
    score() follows scripts/ink/submission_loo_filter.py score_line: each site's labelled pixels get the base's
    probability and that of the fold model that held the site out."""

    def __init__(self, A, C, paths):
        self.A, self.C = A, C
        self.dev = A.gpu()
        self.models = []
        for p in paths:
            m = A.F.load_model(p, self.dev)[0]
            m.eval()
            m.exploration_fast = True
            self.models.append(m)

    def score(self, reg, lab, fold):
        import numpy as np
        import torch
        import ink_label_data as LD
        A, C = self.A, self.C
        idx = LD.indices(lab)
        p = np.full(len(idx), np.nan, np.float32)
        base = p.copy()
        vol = A.open_volume(reg)
        by, bx = LD.bad_pixels(lab)
        if len(by):
            bf, bsx, bsy = A.pixel_sources(reg['fragments'], by, bx)
            vol = A.BadZeroed(vol, bsy[bf >= 0], bsx[bf >= 0])
        site_ids = LD.values(lab, 'site', idx)
        sites = np.unique(site_ids).tolist()
        for site, (y0, y1, x0, x1) in C.boxes(lab, sites).items():
            where = np.flatnonzero(site_ids == site)
            yy, xx = np.divmod(idx[where], LD.shape(lab)[1])
            yy, xx = yy-y0, xx-x0
            for model, dest in [(self.models[0], base), (self.models[fold[site] + 1], p)]:
                with torch.no_grad():
                    prob = A.predict_crop(model, vol, reg['fragments'], [x0, y0, x1, y1], self.dev)
                dest[where] = prob[yy, xx]
        C.validate_scores(lab, idx, p)
        C.validate_scores(lab, idx, base)
        return idx, p, base

    def close(self):
        self.models = []


def oof_filter(ws, run, labels, scroll, A, C, train=None, scorer=None):
    """Step 3. Returns (the labels the final model trains on, the record). The fold models train from the base
    without GMM, as in the historical scorer (label_contradictions / submission_loo_filter: scorer_robust {})."""
    out = run / 'oof'
    out.mkdir(parents=True, exist_ok=True)
    n = site_count(labels)
    k = min(C.K, n)
    if k < MIN_OOF_SITES:
        say('status', f'{scroll}: {n} labelled site(s), too few for out-of-fold scores: no OOF filter this round')
        return labels, dict(skipped=f'{n} labelled site(s): too few for out-of-fold scores', sites=n)
    fold, size, load = C.site_folds(labels, k)
    A.H.write(out / 'folds.json', dict(k=k, fold={str(s): f for s, f in fold.items()},
                                       size={str(s): v for s, v in size.items()}, load=load))
    train = train or A.train
    paths = []
    pinned = A.H.read(run / 'recipe.json') if (run / 'recipe.json').exists() else {}
    mask_options = {key: pinned[key] for key in ('training_turn_mask_noise',) if key in pinned}
    for f in range(k):
        held = {s for s, g in fold.items() if g == f}
        frun = out / f'fold{f}'
        frun.mkdir(exist_ok=True)
        A.H.write(frun / 'recipe.json', dict(recipe='anchored', anchor_weight=1.0, robust={}, only_scroll=scroll,
                                             held_out_sites=sorted(held),
                                             **mask_options,
                                             protocol='site-grouped OOF scorer, plain anchored (label_contradictions)'))
        A.set_status(run, f'{scroll}: OOF fold {f + 1} of {k}')
        say('stage', f'{scroll}: OOF fold {f + 1}/{k}, {len(held)} site(s) held out')
        if not (frun / scroll / 'fold_all' / 'receipt.json').exists():
            lab_k = {name: C.held_out(lab, held, A.BUFFER_PX) for name, lab in labels.items()}
            ok = train(ws, frun, lab_k, 'all', scroll)
            del lab_k
            free_gpu()
            if not ok:
                say('status', f'{scroll}: OOF fold {f + 1} has no trainable ink/not-ink pair: no OOF filter this round')
                return labels, dict(skipped=f'OOF fold {f} has no trainable ink/not-ink pair', sites=n, k=k)
        paths.append(frun / scroll / 'fold_all' / 'model.pth')
    import numpy as np
    regs = {r['name']: r for r in A.ws_regions(ws)}
    filtered, per, scores = {}, {}, {}
    total = dict(ink_before=0, ink_after=0, ink_removed=0, notink=0)
    try:
        for name, lab in labels.items():
            A.set_status(run, f'{scroll}: OOF scores {name}')
            path = out / f'oof_{name}.npz'
            if path.exists():                                # a resumed round keeps the scores it made
                with np.load(path) as z:
                    idx, p, base = z['idx'], z['p_oof'], z['p_base']
                say('stage', f'{scroll}: out-of-fold scores, {name} (kept from this round)')
            else:
                say('stage', f'{scroll}: out-of-fold scores, {name}')
                if scorer is None:                           # the seven models load only when a strip needs scores
                    scorer = Scorer(A, C, [A.base_checkpoint(scroll)] + paths)
                idx, p, base = scorer.score(regs[name], lab, fold)
                A.save_npz(path, idx=idx, p_oof=p, p_base=base)
            changed, removed = C.filtered_labels(lab, idx, p)
            A.save_npz(out / f'removed_{name}.npz', idx=removed)
            scores[name] = C.score_summary(lab, idx, p, base)
            filtered[name] = changed
            row = dict(ink_before=int(lab['pos'].sum()), ink_after=int(changed['pos'].sum()),
                       ink_removed=int(len(removed)), notink=int(lab['neg'].sum()))
            per[name] = row
            for key in total:
                total[key] += row[key]
    finally:
        if scorer is not None:
            scorer.close()
        free_gpu()
    A.H.write(out / 'scores.json', dict(regions=scores, total=total))
    say('status', f'{scroll}: OOF filter removed {total["ink_removed"]:,} of {total["ink_before"]:,} ink px; '
                  f'{total["notink"]:,} not-ink px kept')
    return filtered, dict(sites=n, k=k, regions=per, total=total,
                          rule='remove ink-labelled pixels with p_oof < 0.5; keep every not-ink label')


def final_model(ws, run, labels, scroll, A):
    """Step 4: the base tuned on every (filtered) label of the scroll, with the run's pinned GMM recipe."""
    ink = sum(int(lab['pos'].sum()) for lab in labels.values())
    notink = sum(int(lab['neg'].sum()) for lab in labels.values())
    A.set_status(run, f'{scroll}: model on every label (GMM/DivideMix)')
    say('stage', f'{scroll}: GMM/DivideMix tune from the base on {ink:,} ink + {notink:,} not-ink px')
    if not A.train(ws, run, labels, 'all', scroll):
        raise SystemExit(f'{scroll}: no trainable ink and not-ink labels after the OOF filter')
    free_gpu()
    return A.H.read(run / scroll / 'fold_all' / 'receipt.json')


def round_maps(ws, run, scroll, A, sheet=None, *, model_path=None, map_root=None):
    """Step 5: the new model over every served strip of the scroll (smallest first: viewable sooner). The bad pixels
    are zeroed in the input and 0 on the map, as in readerv2_annotate.run_maps."""
    import numpy as np
    import ink_evidence as E
    import ink_mask_view as MV
    import ink_sparse_replay as SR
    import ink_stream_map as SM
    import toolchain_env as TE
    import sheet_colour_mask as SCM
    mp = Path(model_path) if model_path else run / scroll / 'fold_all' / 'model.pth'
    dev = A.gpu()
    model = A.F.load_model(mp, dev)[0]
    model.eval()
    sha = E.sha256(mp)
    regs = sorted(served_regions(ws, scroll, A, sheet), key=lambda r: r['width'] * r['height'])
    record = run / 'round_maps.json'                         # the strips this round has finished, for a resume
    rows = A.H.read(record) if record.exists() else []
    stamps = {}
    for i, reg in enumerate(regs, 1):
        done = next((q for q in rows if q['region'] == reg['name']), None)
        ownership=SCM.inference_identity(reg)
        if done and Path(done['map']).exists() and done.get('sheet_colour_mask')==ownership:
            say('stage', f'{scroll}: fine map {i}/{len(regs)}: {reg["name"]} (kept from this round)')
            say('progress', f'{i}/{len(regs)}')
            continue
        t0 = time.time()
        A.set_status(run, f'{scroll}: maps {i} of {len(regs)}')
        say('stage', f'{scroll}: fine map {i}/{len(regs)}: {reg["name"]} ({reg["width"]:,} x {reg["height"]:,} px)')
        vol = A.open_volume(reg)
        shape = (reg['height'], reg['width'])
        bad_tiles = SR.replay_bad(A, ws / 'labels', reg['name'], shape)
        bad = SM.SparseBadMask(shape, bad_tiles.indices([1]))
        del bad_tiles
        src = str(TE.local_path(reg['zarr']))
        if src not in stamps:
            stamps[src] = E.volume_stamp(src)
        if len(bad.indices):
            yy, xx = np.divmod(bad.indices, shape[1])
            fid, sx, sy = A.pixel_sources(reg['fragments'], yy, xx)
            vol = A.BadZeroed(vol, sy[fid >= 0], sx[fid >= 0])
        rect = [0, 0, reg['width'], reg['height']]
        folder = Path(map_root)/reg['name'] if map_root else reg['path']/'ft_maps'
        path = folder / map_name(reg['name'], run.name, A.MAP_TAG)
        path.parent.mkdir(parents=True, exist_ok=True)
        predictor = SM.CropPredictor(A, model, vol, reg['fragments'], rect, dev)
        last_status = [0.0]
        def progress(done, total):
            now = time.monotonic()
            if done == total or now-last_status[0] >= 10:
                say('status', f'{scroll}: map {i}/{len(regs)}: {done}/{total} tiles')
                last_status[0] = now
        with MV.open_validity(reg) as valid:
            stats = SM.write_map(path, predictor, valid, bad, progress=progress)
            E.write_map_evidence_stream(path, reg, [rect], valid, bad, mp, sha, stamps[src])
        rows = [q for q in rows if q['region'] != reg['name']]
        rows.append(dict(region=reg['name'], map=str(path), seconds=round(time.time() - t0, 1),
                         bad_px=len(bad.indices), sheet_colour_mask=ownership, **stats))
        A.H.write(record, rows)
        say('progress', f'{i}/{len(regs)}')
        del predictor, vol, bad
    del model
    free_gpu()
    return rows


def round_(ws, scroll, sheet=None, *, run_dir=None, train_only=False):
    import readerv2_annotate as A
    import label_contradictions as C
    import ink_refresh as I
    cfg = A.config()
    spec = check_base(A.base_spec(scroll, cfg))
    robust = check_robust(A.workspace_robust(ws) or cfg.get('finetune_robust'))
    regs = served_regions(ws, scroll, A, sheet)
    if not regs:
        raise SystemExit(f'no served strip of {scroll}' + (f' named {sheet}*' if sheet else '') + f' in {ws}')
    if A.gpu().type != 'cuda':
        raise SystemExit('the round trains and maps on a GPU: run it as the orchestrator job the button submits')
    job = os.environ.get('ORCH_JOB_ID')
    run = Path(run_dir) if run_dir is not None else resumable_run(ws, job, scroll)
    resumed = run is not None and (run / 'round_snapshot.json').exists() and (run / 'recipe.json').exists()
    if run is None:
        run = I.allocate_run(ws)
    else:
        run.mkdir(parents=True, exist_ok=True)
    timings = {}
    attempts_path = run / 'round_attempts.json'                 # every attempt's stage timings (a resume adds one)
    prior = A.H.read(attempts_path) if resumed and attempts_path.exists() else []
    current = dict(job=job, started_utc=A.H.now(), resumed=resumed, timings=timings)

    def timed(key, t0):
        timings[key] = round(time.time() - t0, 1)
        A.H.write(attempts_path, prior + [current])

    try:
        if resumed:
            say('stage', f'{scroll}: {run.name}: resuming this job\'s round (its snapshot, folds and strips are kept)')
            snapshot = A.H.read(run / 'round_snapshot.json')
        else:
            A.set_status(run, 'round: snapshot', only_scroll=scroll, scrolls=[scroll], done=False, round=ROUND,
                         job=job)
            say('stage', f'{scroll}: {run.name}: snapshot of the strokes on {len(regs)} served strips')
            snapshot = I.copy_labels(ws, run / 'labels_snapshot', [r['name'] for r in regs])
            import ink_evidence as E
            A.H.write(run / 'round_geometry.json', {r['name']:E.sha256(r['path']/'region.json') for r in regs})
            rname = A.recipe(ws)
            A.H.write(run / 'recipe.json', dict(recipe=rname, anchor_weight=A.RECIPES[rname], pinned_utc=A.H.now(),
                                                **A.workspace_mask_options(ws),
                                                robust=robust, only_scroll=scroll, only_sheet=sheet, round=ROUND))
            A.H.write(run / 'round_snapshot.json', snapshot)
        t = time.time()
        if resumed and (run / 'labels.json').exists():       # build_labels writes labels.json after every npz
            summary = A.H.read(run / 'labels.json')
        else:
            A.set_status(run, 'round: labels')
            say('stage', f'{scroll}: replaying the strokes')
            summary = A.build_labels(ws, run, scroll, compact=True)
        labels = A.load_labels(ws, run)
        timed('labels_s', t)
        t = time.time()
        labels, oof = oof_filter(ws, run, labels, scroll, A, C)
        timed('oof_s', t)
        t = time.time()
        receipt = final_model(ws, run, labels, scroll, A)
        del labels
        free_gpu()
        timed('model_s', t)
        current['model_ready_utc'] = A.H.now()
        A.H.write(attempts_path, prior + [current])
        A.H.write(run / 'trained_round.json', dict(
            schema='ink-round-trained-v1', run=run.name, scroll=scroll, sheet=sheet, round=ROUND,
            base=dict(label=spec.get('label'), sha256=spec.get('sha256'), checkpoint=str(spec.get('checkpoint'))),
            recipe=A.H.read(run / 'recipe.json'), strips=[r['name'] for r in regs], labels_snapshot=snapshot,
            strokes=summary.get('strokes'), ink_px=summary.get('ink_px'), background_px=summary.get('background_px'),
            oof=oof, receipt=receipt, attempts=prior + [current]))
        A.set_status(run, 'trained; awaiting annotator maps', done=False)
        if not train_only:
            queue_maps(ws,run,scroll,sheet)
        return run
    except BaseException as e:
        A.set_status(run, 'failed', done=True, error=f'{type(e).__name__}: {e}', finished_utc=A.H.now())
        raise


def maps_(ws, run):
    """Finish a trained round on the local or remote GPU admitted by the orchestrator."""
    import readerv2_annotate as A
    import ink_round_maps_worker as M
    from workspace_lock import locked
    run = Path(run)
    trained = A.H.read(run / 'trained_round.json')
    if trained.get('run') != run.name:
        raise ValueError('The returned model belongs to another round')
    start = time.time()
    try:
        with locked(run/'map_worker.lock', timeout=0):
            A.set_status(run, 'generating annotator maps', done=False, error=None, maps_job=os.environ.get('ORCH_JOB_ID'))
            machine = M.D.offload().placed()
            maps = (M.run_maps(ws,run,trained['scroll'],trained.get('sheet'),machine) if machine
                    else round_maps(ws, run, trained['scroll'], A, trained.get('sheet')))
    except BaseException as exc:
        A.set_status(run, 'maps interrupted', done=False, error=f'{type(exc).__name__}: {exc}')
        raise
    return finish_maps(run,trained,maps,start)


def finish_maps(run, trained, maps, started):
    """Commit completion only after every strip of the trained import has a published map."""
    import readerv2_annotate as A
    if (len(maps) != len(trained['strips']) or {r['region'] for r in maps} != set(trained['strips'])
            or not all(Path(r['map']).is_file() for r in maps)):
        raise ValueError('Cannot finish a round with missing or duplicate strip maps')
    attempts = trained['attempts']
    finished = A.H.now()
    timings = {k: round(sum(a.get('timings', {}).get(k, 0) for a in attempts), 1)
               for k in ('labels_s', 'oof_s', 'model_s')}
    timings.update(maps_s=round(time.time()-started, 1), total_s=round_elapsed(attempts, finished))
    doc = dict(trained, schema='ink-round-v1', created_utc=finished, maps=maps, timings=timings)
    ready=[a['model_ready_utc'] for a in attempts if a.get('model_ready_utc')]
    doc['budget']=dict(seconds=BUDGET_SECONDS,elapsed_seconds=timings['total_s'],
                       model_ready_seconds=round_elapsed(attempts,min(ready)) if ready else None,
                       target_met=timings['total_s']<BUDGET_SECONDS,
                       scope='first round attempt through every served strip map; includes interruptions and waits')
    A.H.write(run / 'round.json', doc)
    A.set_status(run, 'done', done=True, finished_utc=finished, scrolls=[trained['scroll']], round=ROUND)
    say('status', f'{run.name}: {len(maps)} strips re-inked ("@ft: newest fine-tune")')
    return run


def job_spec(ws, scroll, sheet=None, *, machine=None, run=None):
    """The button's lightweight submit command admits compute separately, locally or on a configured SSH worker."""
    if run:
        import ink_round_parallel as P
        return P.coordinator_spec(ws,Path(run),machine=machine)
    import toolchain_env as TE
    if machine and (machine not in TE.remote_machines() or not TE.remote_machines()[machine].get('gpus')):
        raise ValueError(f'No configured GPU worker named {machine!r}')
    argv = [str(TE.venv_python()), '-u', str(ROOT / SCRIPT), 'round',
            '--workspace', str(ws), '--scroll', scroll]
    if sheet:
        argv += ['--sheet', sheet]
    resources = dict(mem_gb=32, threads=8, gpu='any')
    if machine:
        resources = dict(mem_gb=2, threads=8, gpu='none', machine=machine)
    else:
        resources['offload'] = True
    return dict(name=f'annotator: {scroll} fine-tune'
                     + (f' ({sheet})' if sheet else ''), owner='annotator', argv=argv, cwd=str(ROOT),
                env=dict(PYTHONUNBUFFERED='1', PYTHONPATH=str(ROOT/'python/src'), RV2A_GPU_FRACTION='0',
                         RV2A_CONFIG=str(TE.config_file('configs/ink/readerv2_annotate.json', 'RV2A_CONFIG'))),
                resources=resources, mem_cap=bool(machine), priority=10, tags=['annotator','retrain',scroll])


def queue_maps(ws,run,scroll,sheet=None):
    """Release the training GPU before admitting independently scheduled map workers."""
    import readerv2_annotate as A
    import ink_refresh as I
    import ink_round_parallel as P
    parent=os.environ.get('ORCH_JOB_ID')
    if not parent:
        raise RuntimeError('Submit training through the orchestrator before queuing maps')
    spec=job_spec(ws,scroll,sheet,run=run)
    spec.update(after=[int(parent)],submit_key=f'ink-round-maps:{run}:{parent}')
    result=P.api('jobs',spec)
    A.H.write(Path(run)/'offload/maps_job.json',result)
    if os.environ.get('RV2A_NOTIFY_COMPLETION')=='1':
        P.queue_notification(Path(run),result['id'])
    A.set_status(run,'trained; parallel annotator maps queued',done=False,maps_job=result['id'])
    say('status',f'{scroll} {Path(run).name}: parallel map coordinator {result["id"]} queued')
    return result


def submit(ws, scroll, sheet=None, machine=None, run=None):
    import ink_refresh as I
    import uuid
    if run:
        trained = I.read(Path(run)/'trained_round.json')
        if trained['scroll'] != scroll or (sheet and trained.get('sheet') != sheet):
            raise ValueError('Map submission must match the trained round scope')
        sheet = trained.get('sheet')
    spec = job_spec(ws, scroll, sheet, machine=machine, run=run)
    spec['submit_key'] = 'ink-round:' + uuid.uuid4().hex
    result = I.api('jobs', spec)
    placement = f' on {machine}' if machine else ' on the configured GPUs'
    say('status', f'{scroll}: {"map" if run else "fine-tune"} job {result["id"]} queued' + placement)
    return result


def use_button(ws):
    """Point the workspace's retrain button (workspace.json finetune) at the round, under the workspace lock shared
    with closeup_splice and lead_intake. The recipe and robust settings are kept."""
    import ink_refresh as I
    from workspace_lock import write_json_atomic
    with I.workspace_transaction(ws / 'closeups' / 'workspace.lock'):
        w = json.loads((ws / 'workspace.json').read_text(encoding='utf-8-sig'))
        ft = dict(w.get('finetune') or {})
        before = dict(ft)
        ft.update(script=SCRIPT, args=list(ARGS))
        if ft == before:
            print(f'{ws}: the retrain button already runs the round', flush=True)
            return 0
        w['finetune'] = ft
        write_json_atomic(ws / 'workspace.json', w)
    print(f'{ws}: the retrain button now runs {SCRIPT} {" ".join(ARGS)} (it was {before.get("script")} '
          f'{" ".join(before.get("args") or [])}); recipe {ft.get("recipe")!r}, robust {ft.get("robust")}', flush=True)
    return 0


# ------------------------------------------------------------------------------------------------------ selftest
def selftest():
    """GPU-free: the naming and guards, the OOF filter's wiring (stubbed training and scoring; the real
    label_contradictions), and the button switch on a scratch workspace."""
    import numpy as np
    import label_contradictions as C
    import selftest_scratch as S
    fails = []

    def check(ok, what):
        if not ok:
            fails.append(what)

    attempts = [dict(started_utc='2026-10-27T12:00:00Z', timings={'model_s': 20}),
                dict(started_utc='2026-10-27T12:10:00+00:00', timings={'total_s': 30})]
    check(round_elapsed(attempts, '2026-10-27T12:10:30Z') == 630,
          'round timing includes a killed attempt and its requeue wait')
    check(round_elapsed(attempts[:1], '2026-10-27T12:00:20.500Z') == 20.5, 'single-attempt wall timing')
    strips = [dict(name='PHerc0306Bc32bk2pe18_z07808_line01'), dict(name='PHerc0306Bc32bk2mf_z07808_line01'),
              dict(name='PHerc0306Bc32bk2pe18_z07808_line02')]
    check([r['name'][-6:] for r in sheet_strips(strips, 'PHerc0306Bc32bk2pe18_z07808_')] == ['line01', 'line02']
          and len(sheet_strips(strips, None)) == 3 and not sheet_strips(strips, 'PHerc0358'),
          '--sheet keeps only that sheet\'s strips (all without it)')

    name = map_name('PHerc0306Bc21_z08448_line01', 'r81', 'readerv2bq')
    r = name.find('ftall-r')
    check(r >= 0 and int(name[r + 7:].split('_')[0]) == 81 and '_k+00_' in name, 'map name vs the annotator @ft rule')
    for bad_label in ('TM3R (G12k continued)', ''):
        try:
            check_base(dict(label=bad_label, checkpoint='x.pth'))
            check(False, f'base guard accepted {bad_label!r}')
        except SystemExit:
            pass
    check(check_base(dict(label='main_p30m (SGD, 30 M samples)'))['label'].startswith('main_p30m'), 'base guard')
    for bad_robust in (None, {}, {'gmm': False}):
        try:
            check_robust(bad_robust)
            check(False, f'GMM guard accepted {bad_robust!r}')
        except SystemExit:
            pass
    check(check_robust({'gmm': True, 'trim_class': 'ink'}) == {'gmm': True, 'trim_class': 'ink'}, 'GMM guard')

    class H:
        @staticmethod
        def write(p, obj):
            Path(p).write_text(json.dumps(obj), encoding='utf-8')

        @staticmethod
        def read(p):
            return json.loads(Path(p).read_text(encoding='utf-8'))

        @staticmethod
        def now():
            return '2026-10-16T00:00:00Z'

    def synthetic(sites, h=24, w=60):
        """One strip: sites 1..n as column bands, ink on the top rows and not-ink on the bottom rows of each band."""
        pos, neg = np.zeros((h, w), bool), np.zeros((h, w), bool)
        site = np.zeros((h, w), np.int16)
        stroke = np.full((h, w), -1, np.int32)
        band = w // len(sites)
        for j, s in enumerate(sites):
            c0, c1 = j * band + 2, (j + 1) * band - 2
            pos[2:8, c0:c1] = True
            neg[14:20, c0:c1] = True
            site[2:8, c0:c1] = s
            site[14:20, c0:c1] = s
            stroke[2:8, c0:c1] = 10 * s
            stroke[14:20, c0:c1] = 10 * s + 1
        return dict(pos=pos, neg=neg, site=site, stroke=stroke, depth=np.zeros((h, w), np.int16),
                    aoi=np.ones((h, w), bool))

    with S.scratch('ink_round') as d:
        labels = dict(lineA=synthetic([1, 2]), lineB=synthetic([3, 4, 5]))
        seen = dict(trained=[], status=[])

        class StubA:
            BUFFER_PX = 2

        StubA.H = H
        StubA.set_status = staticmethod(lambda run, stage, **kw: seen['status'].append(stage))
        StubA.save_npz = staticmethod(lambda path, **arrays: np.savez(path, **arrays))
        StubA.ws_regions = staticmethod(lambda ws: [dict(name='lineA'), dict(name='lineB')])
        StubA.base_checkpoint = staticmethod(lambda scroll: 'base.pth')

        def stub_train(ws, frun, lab_k, fold, scroll):
            recipe = H.read(frun / 'recipe.json')
            parent = frun.parent.parent/'recipe.json'
            pinned = H.read(parent) if parent.exists() else {}
            check(recipe.get('training_turn_mask_noise') == pinned.get('training_turn_mask_noise'),
                  'OOF mask policy differs from the pinned parent recipe')
            held = set(recipe['held_out_sites'])
            for lab in lab_k.values():          # an inner fold never trains on its held-out sites
                check(not np.isin(lab['site'][lab['pos'] | lab['neg']], list(held)).any(), 'held-out site trained')
            out = frun / scroll / 'fold_all'
            out.mkdir(parents=True)
            (out / 'model.pth').write_bytes(b'm')
            H.write(out / 'receipt.json', dict(steps=1))
            seen['trained'].append((frun.name, recipe['robust'], sorted(held)))
            return True

        class StubScorer:
            closed = False

            def score(self, reg, lab, fold):
                import ink_label_data as LD
                idx = LD.indices(lab)
                site = LD.values(lab,'site',idx)
                p = np.where(site == 2, .2, .9).astype(np.float32)      # site 2's ink is contradicted out of fold
                return idx, p, np.full(len(idx), .5, np.float32)

            def close(self):
                StubScorer.closed = True

        run = d / 'r01'
        run.mkdir()
        H.write(run / 'recipe.json', dict(training_turn_mask_noise='hash'))
        filtered, rec = oof_filter(d, run, labels, 'PHercTEST', StubA, C, train=stub_train, scorer=StubScorer())
        check(rec.get('k') == 5 and rec.get('sites') == 5, f'fold count {rec.get("k")} (five sites -> five folds)')
        check(len(seen['trained']) == 5 and all(rb == {} for _, rb, _ in seen['trained']), 'OOF scorers: plain recipe')
        check(sorted(s for _, _, held in seen['trained'] for s in held) == [1, 2, 3, 4, 5], 'every site held out once')
        a, fa = labels['lineA'], filtered['lineA']
        check(not (fa['pos'] & (a['site'] == 2)).any(), 'site 2 ink not removed')
        check(np.array_equal(fa['pos'] & (a['site'] != 2), a['pos'] & (a['site'] != 2)), 'other ink changed')
        check(all(np.array_equal(filtered[n]['neg'], labels[n]['neg']) for n in labels), 'not-ink changed')
        check(rec['total']['ink_removed'] == int((a['pos'] & (a['site'] == 2)).sum()), 'removed count')
        check(StubScorer.closed and (run / 'oof' / 'folds.json').exists() and (run / 'oof' / 'scores.json').exists(),
              'scorer closed, folds and scores written')
        one, rec1 = oof_filter(d, d / 'r02', dict(lineA=synthetic([7])), 'PHercTEST', StubA, C, train=stub_train,
                               scorer=StubScorer())
        check('skipped' in rec1 and np.array_equal(one['lineA']['pos'], synthetic([7])['pos']), 'one site: no filter')
        # a resumed round keeps its scores: no scorer is built when every strip's oof_<strip>.npz is there
        again, rec2 = oof_filter(d, run, labels, 'PHercTEST', StubA, C, train=stub_train, scorer=None)
        check(rec2['total'] == rec['total'] and all(np.array_equal(again[n]['pos'], filtered[n]['pos']) for n in labels),
              'resumed OOF scores')

        import ink_label_data as LD
        sparse = {name:LD.compact(lab) for name,lab in labels.items()}
        sf,sr = oof_filter(d,d/'r03',sparse,'PHercTEST',StubA,C,train=stub_train,scorer=StubScorer())
        check(sr['total']==rec['total'] and sr['regions']==rec['regions'], 'compact OOF receipt')
        for name in labels:
            check(np.array_equal(LD.indices(sf[name]),LD.indices(filtered[name])), 'compact OOF retained pixels')

        # resume: the same job's unfinished round only (not another job's, not a finished or a failed one)
        wsr = d / 'wsr'
        for rn, st in (('r10', dict(job='77', round=ROUND, only_scroll='PHercTEST', done=False)),
                       ('r11', dict(job='78', round=ROUND, only_scroll='PHercTEST', done=False)),
                       ('r12', dict(job='77', round=ROUND, only_scroll='PHercTEST', done=True)),
                       ('r09', dict(job='77', round=ROUND, only_scroll='PHercOTHER', done=False))):
            (wsr / 'finetune' / rn).mkdir(parents=True)
            H.write(wsr / 'finetune' / rn / 'status.json', st)
        got = resumable_run(wsr, '77', 'PHercTEST')
        check(got is not None and got.name == 'r10', f'resume picked {got}')
        check(resumable_run(wsr, '79', 'PHercTEST') is None and resumable_run(wsr, None, 'PHercTEST') is None,
              'resume of another job')

        ws = d / 'ws'
        (ws / 'closeups').mkdir(parents=True)
        ft0 = dict(script='scripts/ink/readerv2_annotate.py', args=['run'], recipe='anchored',
                   robust=dict(gmm=True, trim_class='ink'))
        (ws / 'workspace.json').write_text(json.dumps(dict(schema='ink-explorer-workspace-v1', finetune=ft0,
                                                           regions=[])), encoding='utf-8')
        use_button(ws)
        ft = json.loads((ws / 'workspace.json').read_text(encoding='utf-8'))['finetune']
        check(ft['script'] == SCRIPT and ft['args'] == ARGS and ft['recipe'] == 'anchored' and ft['robust']['gmm'],
              'use-button switch')
        check(use_button(ws) == 0, 'use-button twice')
        if fails:
            raise AssertionError('; '.join(fails))
    print('ink_round selftest: PASS', flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', nargs='?', choices=['round', 'submit', 'train', 'maps', 'use-button'])
    ap.add_argument('--workspace', default=None, help="the workspace folder (default: the config's)")
    ap.add_argument('--scroll', default=None, help='round: the scroll on screen (the annotator passes it)')
    ap.add_argument('--sheet', default=None, help="round: only the served strips whose names start with this (one sheet's lines)")
    ap.add_argument('--machine', help='submit: require this configured SSH GPU worker')
    ap.add_argument('--run', type=Path, help='train/maps: round directory; submit: generate maps for this trained round')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    import readerv2_annotate as A
    ws = A.ws_dir(a.workspace)
    if a.cmd == 'use-button':
        return use_button(ws)
    if a.cmd in ('round', 'submit', 'train', 'maps'):
        if not a.scroll:
            raise SystemExit('round needs --scroll (the annotator passes the scroll on screen)')
        if a.cmd == 'submit':
            submit(ws, a.scroll, a.sheet, a.machine, a.run)
        elif a.cmd == 'maps':
            if not a.run:
                ap.error('maps needs --run')
            maps_(ws, a.run)
        elif a.cmd == 'train':
            if not a.run:
                ap.error('train needs --run')
            round_(ws, a.scroll, a.sheet, run_dir=a.run, train_only=True)
        else:
            import ink_round_worker as D
            machine = D.offload().placed()
            if machine:
                D.run(ws, a.scroll, a.sheet, machine, run_dir=a.run)
            else:
                previous = a.run or resumable_run(ws, os.environ.get('ORCH_JOB_ID'), a.scroll)
                if previous is not None and (previous/'offload/bundle.json').exists():
                    D.resume_local(ws, previous)
                else:
                    round_(ws, a.scroll, a.sheet)
        return 0
    ap.error('a command (round | use-button) or --selftest')


if __name__ == '__main__':
    import orch_failfast                                  # an uncaught error ends the job at once (user 2026-10-13)
    orch_failfast.install()
    sys.exit(main() or 0)
