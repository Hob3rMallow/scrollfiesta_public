"""Explicit, source-preserving adoption of a qualified native seed/cache engine."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import uuid

DEFAULT = Path(__file__).resolve().parents[2]/'configs/closeup_seed_cache.json'


def record(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def checked(item):
    if record(item['path'])['sha256'] != item['sha256']:
        raise ValueError('Changed seed execution evidence: '+item['path'])
    return Path(item['path'])


def select(source, destination, original):
    path = Path(destination).parent/'seed_execution.json'
    explicit = path.exists()
    if not path.exists():
        if not DEFAULT.exists():
            return original, None
        defaults = json.loads(DEFAULT.read_text())
        if defaults.get('engine', {}).get('sha256') != original['sha256']:
            return original, None
        path = DEFAULT
        policy = dict(defaults, schema='closeup-seed-execution-v1', mesh=source['mesh'],
                      original_engine_sha256=original['sha256'])
    else:
        policy = json.loads(path.read_text())
    if (policy.get('schema') != 'closeup-seed-execution-v1' or
            policy.get('original_engine_sha256') != original['sha256'] or
            policy.get('mesh') != source['mesh'] or not 0 < policy.get('max_warm_bytes', 0) <= 8*1024**3):
        raise ValueError('Seed engine adoption belongs to a different source or budget')
    if explicit:
        checked(policy['request'])
    engine = policy['engine']
    checked(engine)
    benchmark = json.loads(checked(policy['benchmark']).read_text())
    if (benchmark.get('complete') is not True or benchmark.get('helper_sha256') != engine['sha256'] or
            len(benchmark.get('runs', [])) < 5 or
            not all(r.get('exact_reference_bytes') and r.get('sources_unchanged') and r.get('index_unchanged')
                    for r in benchmark['runs']) or benchmark.get('holder_exit_code') != 0):
        raise ValueError('Seed/cache adoption lacks its exact-output qualification')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import engine_audit
    current = engine_audit.resolve('closeup_seed')
    if current['sha256'] != engine['sha256']:
        raise ValueError('Adopted seed engine is not the promoted record')
    return engine, dict(policy=record(path), **policy)


@contextmanager
def warmed(engine, policy, native, destination):
    """Warm only indexed pages; release our helper after extraction in all cases."""
    if policy is None:
        yield None
        return
    if not Path(native['cache']).is_file():
        print('[orch] status Building the source spatial index before cache reuse', flush=True)
        yield dict(state='index_not_built', bytes_warmed=0)
        return
    destination = Path(destination)
    destination = destination/'cache_attempts'/uuid.uuid4().hex
    destination.mkdir(parents=True, exist_ok=False)
    report = destination/'source_cache_report.json'
    stop = destination/'source_cache.stop'
    manifest = destination/'source_cache.json'
    config = dict(mesh=native['mesh'], index=native['cache'],
                  regions=[dict(box=native['box'], grow_px=native['grow_px'])],
                  max_bytes=Path(native['mesh']).stat().st_size,
                  max_warm_bytes=policy['max_warm_bytes'], lifetime_seconds=7200,
                  report=str(report), stop_file=str(stop))
    manifest.write_text(json.dumps(config, indent=2)+'\n')
    start = time.monotonic()
    with (destination/'source_cache.log').open('w') as log:
        proc = subprocess.Popen([engine['path'], '--seed-cache', str(manifest)], stdout=log,
                                stderr=subprocess.STDOUT, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        try:
            state = None
            last = -1
            while state is None:
                if report.exists():
                    try:
                        state = json.loads(report.read_text())
                    except (OSError, json.JSONDecodeError):
                        pass
                if state is not None:
                    break
                if proc.poll() is not None:
                    raise ValueError('Native cache helper exited without a complete receipt')
                elapsed = int(time.monotonic()-start)
                if elapsed//15 != last:
                    last = elapsed//15
                    print(f'[orch] status Warming selected source pages: {elapsed}s', flush=True)
                time.sleep(.5)
            if state['state'] == 'ready':
                if state['pid'] != proc.pid or proc.poll() is not None:
                    raise ValueError('Cache receipt does not name the live helper')
                print(f'[orch] status Source cache ready: {state["bytes_warmed"]/2**30:.2f}GiB', flush=True)
            elif state['state'] == 'warm_budget_exceeded':
                print('[orch] status Crop exceeds cache-page budget; retaining exact uncached extraction', flush=True)
            else:
                raise ValueError('Native cache helper refused: '+state['state'])
            yield state
        finally:
            stop.write_text('seed extraction ended\n')
            proc.wait(timeout=30)
