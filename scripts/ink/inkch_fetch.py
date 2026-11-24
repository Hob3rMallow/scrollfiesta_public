"""Ink challenger (2026-10-02; goal: an ink detector better than the state of the art, loosely following Giorgio's
program): data from the public bucket for the reader-v2 evaluation suite (github.com/DomRusso2/reader-v2,
results/*.json) rebuilt on the team's PUBLISHED native renders, and the training renders of reader-v2's dense
native labels (huggingface.co/datasets/domenicor046/reader-v2-labels, manifest.csv).

  plan            -> <exp>/data/plan.json: every item {kind eval|train, test, object, segment, sv key, map key, human
                     prefix}; eval segments = reader-v2's held-out lists (results/soup30-40.json) + PHerc0139 w047/w053
  fetch eval      native surface volume (level 0, every stored chunk, completeness-gated), team map, human labels
  fetch train [N] the training renders (N per object first; resumable, run again for the rest)
  fetch train --segments-from <run.json>
                  only the segments a model's run.json names, in its order (TM3R's 20, ~15 GB:
                  configs/ink/tm3r_reference/run.json; 2026-10-13, the toolchain port)
  labels          download + extract the reader-v2 dense label tar and its manifest.csv, at the dataset commit G12k
                  and TM3R were trained on (LABELS_REVISION), the tar checked against its SHA-256

    python/.venv/Scripts/python.exe scripts/ink/inkch_fetch.py plan|fetch eval|fetch train [N]|labels
    A new machine, for TM3R's corpus: labels, then plan, then
    fetch train --segments-from configs/ink/tm3r_reference/run.json; `selftest` checks the selection offline

Analysis/ML data only (user 2026-09-29: Python for the ML side).
"""
from __future__ import annotations

import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inkdn_common as C  # noqa: E402
from team_ink_inventory import download, ls  # noqa: E402

EXP = C.ROOT / 'output/ink_challenger_20261002'
DATA = EXP / 'data'
LABELS = DATA / 'reader_v2_labels'
# the label dataset as SPICYBOY fetched it on 2026-10-02 (its .cache/huggingface/download/*.metadata): the commit, and
# the tar's SHA-256 (= its LFS etag); a later commit of the dataset would train another model
LABELS_REPO = 'domenicor046/reader-v2-labels'
LABELS_REVISION = '112fe71eb71bcd382a793f61bb53ab4b18313b47'
LABELS_TAR = 'reader-v2-dense-native-labels.tar'
LABELS_TAR_SHA256 = 'fb9140a37d2ceb5fb184894e33a4d9e0657f52ce47927fc6d76e89ddfc11b2a5'
THREADS = 32
S3 = 'https://vesuvius-challenge-open-data.s3.amazonaws.com/'
_TLS = __import__('threading').local()


def chunk_download(key, path, size=None):
    """One object over a thread-local keep-alive session (urllib opened a TLS connection per 459 KB chunk:
    0.3 vs 6.4 MB/s measured 2026-10-02); resumable (an existing file of the right size is kept), atomic."""
    import urllib.parse
    import requests
    from requests.adapters import HTTPAdapter
    path = Path(path)
    if path.exists() and (size is None or path.stat().st_size == size):
        return path
    if not hasattr(_TLS, 's'):
        s = requests.Session()
        s.mount('https://', HTTPAdapter(pool_connections=2, pool_maxsize=2))
        _TLS.s = s
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.part')
    for att in range(6):
        try:
            r = _TLS.s.get(S3 + urllib.parse.quote(key), timeout=120)
            if r.status_code in (403, 404):
                raise FileNotFoundError(key)
            r.raise_for_status()
            tmp.write_bytes(r.content)
            if size is None or tmp.stat().st_size == size:
                tmp.replace(path)
                return path
        except FileNotFoundError:
            raise
        except Exception:
            time.sleep(3 * (att + 1))
    raise RuntimeError(f'download failed: {key}')
# reader-v2's held-out evaluation lists (its results/soup30-40.json; ids truncated to 40 chars there)
EVAL = {
    '0841': ('PHerc0841', '9.366um', '2.403um', ['20260220213127-w00', '20260220214732-auto_grown_20260220144552',
                                                 '20260221022814-auto_grown_20260220174252'], True),
    '0500P2': ('PHerc0500P2', '9.362um', '2.215um', ['20250716055229-z_dbg_gen_00371_inp_hr',
                                                     '20250716055230-z_dbg_gen_00377_inp_hr'], False),
    '0343P': ('PHerc0343P', '8.64um', '2.215um', ['20250904233748-0_b2', '20250905172054-1_b2'], False),
    '0172': ('PHerc0172', '7.91um', '7.91um', ['20250926122938-w082', '20250926132117-w083'], False),
    '0009B': ('PHerc0009B', '8.64um', '2.401um', ['20250919125754', '20250510172639', '20250919133208',
                                                  '20250919140325'], True),
    '113keV': ('PHerc0139', '9.362um', '2.399um', ['20260206000001-w047', '20260220000000-w053'], False),
}


# Blind human-label checks (pre-registered 2026-10-02 06:36): human-labelled segments in no training set, no test and
# no decision so far; native 9.362 um renders, labels drawn on a finer scan of the same segment
BLIND = {
    '0500P2h': ('PHerc0500P2', '9.362um', '2.215um', ['20250825181859'], True),
    '0814h': ('PHerc0814', '9.362um', '2.399um', ['20260226000000-46527'], True),
}


def find_segment(scroll, prefix):
    segs, _ = ls(f'{scroll}/segments/')
    hits = [s for s in segs if s.rstrip('/').split('/')[-1].startswith(prefix)]
    return hits[0] if hits else None


def eval_item(test, scroll, svk, mapk, prefix, human):
    seg = find_segment(scroll, prefix)
    if seg is None:
        return dict(kind='eval', test=test, segment=prefix, error='segment not found')
    name = seg.rstrip('/').split('/')[-1]
    svs = [x for x in ls(seg + 'surface-volumes/')[0] if svk in x and x.rstrip('/').endswith('.zarr')]
    maps = sorted([k for k, s in ls(seg + 'ink-detection/')[1] if k.endswith('.tif') and mapk in k],
                  key=lambda k: ('new_canon' not in k, k))
    it = dict(kind='eval', test=test, object=test, scroll=scroll, segment=name,
              sv=svs[0].rstrip('/') if svs else None, map=maps[0] if maps else None,
              human=(seg + 'ink-labels/') if human else None)
    if not svs or not maps:
        it['error'] = f'sv {len(svs)} maps {len(maps)}'
    return it


def stage_plan():
    items = []
    with ThreadPoolExecutor(8) as ex:
        futs = [ex.submit(eval_item, t, sc, svk, mk, p, hum) for t, (sc, svk, mk, ps, hum) in EVAL.items() for p in ps]
        items += [f.result() for f in futs]
    with open(LABELS / 'manifest.csv', newline='') as fh:
        for r in csv.DictReader(fh):
            items.append(dict(kind='train', object=r['object'], segment=r['segment'], sv=r['surface_volume_s3'],
                              map=r['teacher_map_s3'], canvas_zyx=r['canvas_zyx'], label_z=int(r['label_z'])))
    C.write_json(DATA / 'plan.json', items)
    for it in items:
        if it['kind'] == 'eval':
            C.log(f"eval {it['test']:7s} {it['segment'][:60]:60s} {('ERROR ' + it['error']) if 'error' in it else 'ok'}")
    C.log(f"plan: {sum(i['kind'] == 'eval' for i in items)} eval, {sum(i['kind'] == 'train' for i in items)} train")


def item_dir(it):
    return DATA / it['object'] / it['segment'][:60]


def fetch_sv(key, dest):
    """Every stored level-0 chunk of a public surface-volume zarr (chunk keys kept as stored)."""
    d0 = dest / '0'
    d0.mkdir(parents=True, exist_ok=True)
    for name in ('.zgroup', '.zattrs'):
        try:
            download(key + '/' + name, dest / name)
        except FileNotFoundError:
            pass
    download(key + '/0/.zarray', d0 / '.zarray')
    _, files = ls(key + '/0/', delimiter=False)
    jobs = [(k, d0 / k[len(key) + 3:], s) for k, s in files if not k.endswith('.zarray')]
    with ThreadPoolExecutor(THREADS) as ex:
        list(ex.map(lambda j: chunk_download(*j), jobs))
    missing = [p for _, p, s in jobs if not (p.exists() and p.stat().st_size == s)]
    return len(jobs), sum(s for _, _, s in jobs), len(missing)


def fetch_item(it):
    d = item_dir(it)
    done = d / 'fetched.json'
    if done.exists():
        return C.read_json(done)
    t = time.time()
    n, b, miss = fetch_sv(it['sv'], d / 'sv.zarr')
    download(it['map'], d / 'map.tif')
    hn = 0
    if it.get('human'):
        _, files = ls(it['human'], delimiter=False)
        for k, s in files:
            download(k, d / 'human' / k[len(it['human']):], s)
            hn += 1
    rec = dict(segment=it['segment'], chunks=n, bytes=b, missing=miss, human_files=hn, seconds=round(time.time() - t, 1))
    if miss == 0:
        C.write_json(done, rec)
    C.log(f"{it['object']}/{it['segment'][:50]}: {n} chunks {b / 1e9:.2f} GB, missing {miss}, human {hn}, "
          f"{rec['seconds']} s ({b / 1e6 / max(rec['seconds'], 1):.1f} MB/s)")
    return rec


def segments_from(run_json):
    """The segment names a model's run.json lists (turnmask_train / inkch_train write them), in its order."""
    names = json.loads(Path(run_json).read_text(encoding='utf-8')).get('segments') or []
    if not names:
        raise SystemExit(f'{run_json}: no "segments" list')
    return names


def stage_fetch(kind, n_per_object=None, only=None):
    items = [i for i in C.read_json(DATA / 'plan.json') if i['kind'] == kind and 'error' not in i]
    if only is not None:                                  # --segments-from: exactly these, in the run's order
        by = {i['segment']: i for i in items}
        missing = [n for n in only if n not in by]
        if missing:
            raise SystemExit(f'not in plan.json as {kind} items: {missing}')
        for it in [by[n] for n in only]:
            fetch_item(it)
        return
    if kind == 'eval':                                    # primary tests first; PHerc0172 (big 7.91 um renders) last
        order = ['0841', '0009B', '113keV', '0500P2', '0343P', '0172']
        items.sort(key=lambda i: order.index(i['object']) if i['object'] in order else len(order))
    if kind == 'train':                                   # First Letters protocols first; PHerc0172 (53 keV) last
        order = ['0139', '0009B', '0814', '0500P2', '0343P', '0172']
        items.sort(key=lambda i: order.index(i['object']) if i['object'] in order else len(order))
    if kind == 'train' and n_per_object:
        seen, sel = {}, []
        for i in items:
            if seen.get(i['object'], 0) < n_per_object:
                sel.append(i)
                seen[i['object']] = seen.get(i['object'], 0) + 1
        items = sel
    for it in items:                                      # one segment at a time, chunks in parallel
        fetch_item(it)


def selftest():
    """--segments-from offline: the run's order, nothing else fetched, a name missing from the plan refused."""
    global DATA, fetch_item
    sys.path.insert(0, str(C.ROOT / 'scripts'))
    import selftest_scratch as S
    d = S.make('inkch_fetch')
    fails = []
    real_data, real_fetch = DATA, fetch_item
    got = []
    try:
        DATA = d
        fetch_item = lambda it: got.append(it['segment'])  # noqa: E731
        plan = [dict(kind='train', object=o, segment=s) for o, s in (('A', 's1'), ('A', 's2'), ('B', 's3'), ('B', 's4'))]
        plan.append(dict(kind='eval', object='E', segment='s5'))
        C.write_json(d / 'plan.json', plan)
        (d / 'run.json').write_text(json.dumps(dict(segments=['s3', 's1'])), encoding='utf-8')
        stage_fetch('train', only=segments_from(d / 'run.json'))
        if got != ['s3', 's1']:
            fails.append(f'fetched {got}, want [s3, s1]')
        try:
            stage_fetch('train', only=['s5'])
            fails.append('an eval item fetched as train')
        except SystemExit:
            pass
        (d / 'empty.json').write_text('{}', encoding='utf-8')
        try:
            segments_from(d / 'empty.json')
            fails.append('a run.json without segments accepted')
        except SystemExit:
            pass
    finally:
        DATA, fetch_item = real_data, real_fetch
    for f in fails:
        print('FAIL', f)
    print(f'inkch_fetch selftest: {len(fails)} failure(s)')
    if not fails:
        S.remove(d)
    return 1 if fails else 0


def stage_labels():
    from huggingface_hub import hf_hub_download
    import hashlib
    import tarfile
    for name in ('manifest.csv', 'README.md'):            # plan reads manifest.csv: the training items
        hf_hub_download(LABELS_REPO, name, repo_type='dataset', revision=LABELS_REVISION, local_dir=str(LABELS))
    p = hf_hub_download(LABELS_REPO, LABELS_TAR, repo_type='dataset', revision=LABELS_REVISION, local_dir=str(LABELS))
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    if h.hexdigest() != LABELS_TAR_SHA256:
        raise SystemExit(f'{p}: SHA-256 {h.hexdigest()}, want {LABELS_TAR_SHA256} (revision {LABELS_REVISION})')
    if not (LABELS / 'reader-v2-labels').exists():
        with tarfile.open(p) as tf:
            tf.extractall(LABELS, filter='data')          # members stay inside LABELS (no links out, no absolute paths)
    C.log(f'labels: {p} (revision {LABELS_REVISION[:12]}, sha256 ok)')


HUMAN0139 = ['20260317000000-w035', '20260302000000-w039', '20250831000000-w040', '20260108000000-w041',
             '20260115000000-w044']        # human-labelled PHerc0139 segments outside reader-v2's dense label set


def stage_human0139():
    """Native renders + team map + human labels of the human-labelled PHerc0139 segments (iteration 2: human labels
    as the 'best 2-D labels'); appended to plan.json as kind 'human'."""
    plan = C.read_json(DATA / 'plan.json')
    have = {i['segment'] for i in plan if i['kind'] == 'human'}
    for p in HUMAN0139:
        it = eval_item('human', 'PHerc0139', '9.362um', '2.399um', p, True)
        it.update(kind='human', object='0139h')
        if it['segment'] not in have and 'error' not in it:
            plan.append(it)
    C.write_json(DATA / 'plan.json', plan)
    for it in [i for i in plan if i['kind'] == 'human']:
        fetch_item(it)


def stage_blind():
    """Append the BLIND human-label segments to plan.json as eval items (object = the BLIND key) and fetch them."""
    plan = C.read_json(DATA / 'plan.json')
    have = {i['segment'] for i in plan}
    for t, (sc, svk, mk, ps, hum) in BLIND.items():
        for p in ps:
            it = eval_item(t, sc, svk, mk, p, hum)
            C.log(f"blind {t}: {it['segment'][:60]} {('ERROR ' + it['error']) if 'error' in it else 'ok'}")
            if it['segment'] not in have and 'error' not in it:
                plan.append(it)
    C.write_json(DATA / 'plan.json', plan)
    for it in [i for i in plan if i['kind'] == 'eval' and i['object'] in BLIND]:
        fetch_item(it)


def main():
    a = sys.argv[1:]
    if a[0] == 'plan':
        stage_plan()
    elif a[0] == 'human0139':
        stage_human0139()
    elif a[0] == 'blind':
        stage_blind()
    elif a[0] == 'selftest':
        sys.exit(selftest())
    elif a[0] == 'fetch' and '--segments-from' in a:
        stage_fetch(a[1], only=segments_from(a[a.index('--segments-from') + 1]))
    elif a[0] == 'fetch':
        stage_fetch(a[1], int(a[2]) if len(a) > 2 else None)
    elif a[0] == 'labels':
        stage_labels()


if __name__ == '__main__':
    main()
