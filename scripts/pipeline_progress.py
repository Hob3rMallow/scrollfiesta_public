"""Shared, optional pipeline progress. Receipts describe work; they never publish a result.

Use Progress.stage() around stages and Progress.preview() only after an immutable
artifact is complete. The existing orchestrator protocol works for native tools too:
print '[orch] stage name: description' and '[orch] progress completed/total'.
"""
from __future__ import annotations

import contextlib
import datetime
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent / 'ink'))
from workspace_lock import locked, write_json_atomic


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def report(stage=None, text=None, completed=None, total=None):
    """Unknown progress stays unknown: no invented percentages or countdowns."""
    if os.environ.get('PIPELINE_PROGRESS', '1') == '0':
        return
    clean = lambda s: ' '.join(str(s).splitlines())
    if stage:
        print(f'[orch] stage {clean(stage)}' + (f': {clean(text)}' if text else ''), flush=True)
    elif text:
        print(f'[orch] status {clean(text)}', flush=True)
    if completed is not None and total is not None and total > 0:
        print(f'[orch] progress {max(0, min(completed, total))}/{total}', flush=True)


def run_logged(argv, log, *, cwd=None, env=None, check=True):
    """Keep full child logs and forward structured progress through nested drivers."""
    path = Path(log)
    path.parent.mkdir(parents=True, exist_ok=True)
    child_env=dict(os.environ,**(env or {}))
    child_env.setdefault('PYTHONUNBUFFERED','1')
    with path.open('a', encoding='utf-8', errors='replace') as stream:
        with subprocess.Popen([str(a) for a in argv], cwd=cwd, env=child_env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace',
                              creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as child:
            for line in child.stdout:
                stream.write(line)
                stream.flush()
                if '[orch] ' in line:
                    if os.environ.get('PIPELINE_PROGRESS', '1') != '0':
                        print(line[line.index('[orch] '):].rstrip(), flush=True)
            code = child.wait()
    if check and code:
        raise subprocess.CalledProcessError(code, argv)
    return code


def estimate(history, stage, pixels=None):
    """Median of observed durations, scaled only across comparable sized inputs."""
    samples = []
    for value in history:
        item = value.get('stages', {}).get(stage, {})
        seconds = item.get('seconds')
        old_pixels = value.get('pixels')
        if item.get('state') != 'complete' or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
            continue
        if pixels and not old_pixels:
            continue
        if pixels and old_pixels:
            ratio = pixels / old_pixels
            if not 0.25 <= ratio <= 4:
                continue
            seconds *= ratio
        samples.append(seconds)
    return dict(seconds=round(statistics.median(samples)), samples=len(samples)) if samples else None


class Progress:
    def __init__(self, path, *, pixels=None):
        self.path = Path(path)
        self.pixels = pixels

    def update(self, fn):
        with locked(self.path.with_suffix('.lock')):
            value = json.loads(self.path.read_text()) if self.path.exists() else dict(schema='pipeline-progress-v1', stages={}, previews=[])
            if self.pixels is not None:
                value['pixels'] = self.pixels
            fn(value)
            value['updated_utc'] = now()
            write_json_atomic(self.path, value, allow_nan=False)

    @contextlib.contextmanager
    def stage(self, name, text=None):
        started, tick = now(), time.monotonic()
        report(name, text)
        self.update(lambda p: p['stages'].update({name: dict(state='running', started_utc=started)}))
        try:
            yield
        except BaseException as exc:
            self.update(lambda p: p['stages'].update({name: dict(state='failed', started_utc=started,
                        ended_utc=now(), seconds=round(time.monotonic()-tick, 3), error=str(exc)[:500])}))
            raise
        else:
            self.update(lambda p: p['stages'].update({name: dict(state='complete', started_utc=started,
                        ended_utc=now(), seconds=round(time.monotonic()-tick, 3))}))
            report(text=f'{name} complete', completed=1, total=1)

    def preview(self, region, kind='ct', label='CT preview; processing continues'):
        item = dict(region=region, kind=kind, label=label, draft=True, utc=now())
        def put(p):
            p['previews'] = [a for a in p['previews'] if a['region'] != region] + [item]
        self.update(put)
        report(text=label)

    def expect(self, stages, history):
        """Estimates are observations, never promises; leave new workloads unknown."""
        samples = []
        for path in history:
            if Path(path) == self.path:
                continue
            try:
                samples.append(json.loads(Path(path).read_text()))
            except (OSError, ValueError):
                continue
        estimates = {name: value for name in stages if (value := estimate(samples, name, self.pixels))}
        self.update(lambda p: p.update(estimates=estimates, order=list(stages)))
