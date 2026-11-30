"""Orchestrator-owned map workers on local GPUs and configured SSH GPU slots.

Each worker claims one strip with an OS lock and publishes through the ordinary
verified map path. The coordinator owns round completion; workers merge only
their own record. Process death releases a claim, so another worker can resume it.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from datetime import datetime
import hashlib
import os
from pathlib import Path
import sys
import time
from urllib.error import HTTPError,URLError

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/ink')]
import ink_round_maps_worker as M
from workspace_lock import locked,LockBusy,write_json_atomic as write


def api(route,body=None):
    """Scheduler restarts must not discard a completed map or terminate its coordinator.

    Job submissions keep their submit_key across retries, including a lost response.
    A known job may briefly return 404 while the scheduler restores its state.
    """
    attempt=0
    while True:
        try:
            return M.D.I.api(route,body)
        except HTTPError as exc:
            if exc.code not in (408,429,500,502,503,504) and not (body is None and route.startswith('jobs/') and exc.code==404):
                raise
            error=exc
        except (URLError,TimeoutError,ConnectionError) as exc:
            error=exc
        if body is not None and not (route=='jobs' and body.get('submit_key')):
            raise error  # Only idempotent submissions can be safely repeated.
        attempt+=1
        delay=min(30,2*attempt)
        M.R.say('status',f'Scheduler unavailable ({error}); retrying in {delay}s; completed maps retained')
        time.sleep(delay)


def rows(run):
    p=run/'round_maps.json'
    return M.D.I.read(p) if p.exists() else []


def invalidate_changed_maps(ws,run,trained,parent):
    """Resume against the served geometry, even when acceptance resized/cleared an existing FT file.

    Keep the old ledger as evidence and keep every served map until its verified replacement arrives.
    This check runs on the CPU coordinator, before any GPU claim or worker is submitted.
    """
    regs={r['name']:r for r in M.R.served_regions(ws,trained['scroll'],M.A,trained.get('sheet'))}
    kept,stale=[],[]
    for row in rows(run):
        reg=regs.get(row['region'])
        if reg is None:
            stale.append(dict(row=row,reason='no longer served in this import'))
            continue
        try:
            with M.D.region_read_lock(ws,[reg['name']],timeout=0):
                current=M.region(ws,trained['scroll'],trained.get('sheet'),reg['name'])
                path=Path(row['map'])
                if row.get('geometry')!=M.geometry(current):
                    reason='served geometry changed'
                elif not path.is_file() or row.get('map_sha256')!=M.D.E.sha256(path):
                    reason='map missing or changed'
                else:
                    kept.append(row)
                    continue
        except LockBusy:
            # Its old record cannot certify a writer's forthcoming publication.
            # Workers defer this region normally; other strips can start now.
            reason='region writer active; refresh after publication'
        stale.append(dict(row=row,reason=reason))
    if stale:
        with locked(run/'map_records.lock',timeout=None):
            write(run/'parallel'/f'invalidated_{parent}.json',stale)
            # A recovered coordinator can overlap workers finishing valid maps.
            # Remove only the stale rows we checked, retaining new/replaced rows.
            invalid={entry['row']['region']:entry['row'] for entry in stale}
            kept=[row for row in rows(run) if row != invalid.get(row['region'])]
            write(run/'round_maps.json',kept)
        M.R.say('status',f'Refreshing {len(stale)} changed maps; {len(kept)} current maps retained')
    return stale


@contextmanager
def claim(run, regs):
    """A nonblocking strip claim; recheck completion after acquiring it."""
    done={r['region'] for r in rows(run) if Path(r['map']).is_file()}
    for reg in regs:
        if reg['name'] in done:
            continue
        path=run/'parallel/claims'/(hashlib.sha256(reg['name'].encode()).hexdigest()+'.lock')
        lease=locked(path,timeout=0)
        try:
            lease.__enter__()
        except LockBusy:
            continue
        try:
            current={r['region'] for r in rows(run) if Path(r['map']).is_file()}
            if reg['name'] in current:
                continue
            yield reg
            return
        finally:
            lease.__exit__(None,None,None)
    yield None


def worker(ws,run,parent,smallest=False):
    trained=M.D.I.read(run/'trained_round.json')
    machine=M.D.offload().placed()
    waiting=run/'parallel/writers'/f'{os.environ.get("ORCH_JOB_ID","test")}.json'
    waiting.unlink(missing_ok=True)
    deferred=set()
    while True:
        # A recovered coordinator can be queued for CPU admission while its
        # independently admitted GPU workers safely continue the same round.
        if parent and api(f'jobs/{parent}').get('state') not in ('queued','starting','running'):
            M.R.say('status','Map coordinator ended; worker releases its GPU')
            return
        regs=M.R.served_regions(ws,trained['scroll'],M.A,trained.get('sheet'))
        regs=[r for r in regs if r['name'] not in deferred]
        regs=sorted(regs,key=lambda r:r['width']*r['height'],reverse=not smallest)
        with claim(run,regs) as reg:
            if reg is None:
                M.R.say('status','All available maps are complete or claimed; deferred writers wait on the CPU'
                        if deferred else 'All pending maps are complete or claimed by other workers')
                return
            M.R.say('stage',f'{machine or "local"}: {reg["name"]}')
            try:
                M.run_maps(ws,run,trained['scroll'],trained.get('sheet'),machine,only=[reg['name']],
                           report_round=False,lock_timeout=0)
            except LockBusy as exc:
                deferred.add(reg['name'])
                write(waiting,dict(region=sorted(deferred)[0],regions=sorted(deferred),reason=str(exc)))
                M.R.say('status',f'{reg["name"]}: writer busy; continuing other strips without waiting on the GPU')
            except M.D.offload().Unreachable as exc:
                # SystemExit(75) otherwise exits silently, hiding why this slot stopped.
                M.R.say('status',f'{machine}: temporarily unavailable: {exc}; releasing worker slot')
                raise


def resume_writers(ws,run,jobs,parent,record):
    """All GPU workers have ended. Wait on the CPU, then recheck under new GPU claims."""
    completed={r['region'] for r in rows(run) if Path(r['map']).is_file()}
    resumed=False
    for job in list(jobs):
        path=run/'parallel/writers'/f'{job["id"]}.json'
        if not path.exists():
            continue
        deferred=M.D.I.read(path)
        pending=[name for name in deferred.get('regions',[deferred['region']]) if name not in completed]
        if pending:
            M.R.say('status',f'Waiting without a GPU for writer of {pending[0]}')
            M.A.set_status(run,'parallel maps: waiting for writer; GPUs released',done=False)
            with M.D.region_read_lock(ws,[pending[0]]):
                pass
            index=1+max((j.get('index',i) for i,j in enumerate(jobs)),default=-1)
            result=api('jobs',worker_spec(ws,run,int(parent),job['target'],index))
            jobs.append(dict(id=result['id'],target=job['target'],index=index));write(record,jobs)
            resumed=True
        path.unlink()
    return resumed


def worker_targets(remote_workers=None, local_gpus=None, machine=None):
    """Return one slot per configured local card and the requested slots on each SSH GPU worker."""
    machines = M.D.TE.remote_machines()
    if machine:
        if machine not in machines or not machines[machine].get('gpus'):
            raise ValueError(f'No configured GPU worker named {machine!r}')
        machines = {machine: machines[machine]}
    cards = M.D.TE.machine().get('gpus', [])
    if local_gpus is None:
        local_gpus = [] if machine else [card['name'] for card in cards]
    if remote_workers is not None and remote_workers < 0:
        raise ValueError('Remote worker count must be nonnegative')
    targets = []
    for name, config in machines.items():
        if not config.get('gpus'):
            continue
        count = config.get('map_workers', 1) if remote_workers is None else remote_workers
        if type(count) is not int or count < 0:
            raise ValueError(f'Invalid map_workers for {name!r}')
        targets.extend(['ssh:' + name] * count)
    targets.extend('local:' + name for name in local_gpus)
    if not targets:
        raise ValueError('Configure a local GPU with scripts/toolchain/detect_machine.py or an SSH GPU worker in configs/machines.local.json')
    return targets


def remote_name(target):
    # Old job ledgers stored the configured machine name without a prefix.
    if target.startswith('local:'):
        return None
    if target.startswith('ssh:'):
        return target[4:]
    return target if target in M.D.TE.remote_machines() else None


def worker_spec(ws,run,parent,target,index):
    remote=remote_name(target)
    local_card = target.removeprefix('local:')
    profile = M.D.TE.remote_machines()[remote] if remote else {}
    env=dict(PYTHONUNBUFFERED='1',PYTHONPATH=str(ROOT/'python/src'),
             RV2A_CONFIG=str(M.A.CONFIG),RV2A_GPU_FRACTION='0.8',RV2A_MAP_GPU_FRACTION=str(profile.get('map_gpu_fraction', 0)))
    resources=(dict(machine=remote,gpu='none',mem_gb=2,threads=1,
                    gpu_mem_gb=profile.get('map_gpu_mem_gb', 0)) if remote
               else dict(gpu=local_card,mem_gb=16,threads=4))
    argv=[str(M.D.TE.venv_python()),'-u',str(Path(__file__).resolve()),'worker','--workspace',str(ws),
          '--run',str(run),'--parent',str(parent)]
    cards = [g for g in M.D.TE.machine().get('gpus', []) if g.get('memory_gb')]
    if not remote and len(cards) > 1 and local_card == min(cards, key=lambda g: g['memory_gb'])['name']:
        argv.append('--smallest')
    return dict(name=f'annotator: {run.name} parallel maps {target} worker {index}',owner='annotator',
        argv=argv,cwd=str(ROOT),env=env,resources=resources,mem_cap=True,priority=8,
        tags=['annotator','parallel-ink-maps'],
        submit_key=f'ink-map-worker:{run}:{parent}:{index}')


def retry_unavailable(ws,run,jobs,states,parent,record,now=None):
    """Replace transient SSH failures after a CPU-only cooldown, with a durable retry limit.

    A new index supplies a stable submission key if the scheduler loses its response.
    The ledger links replacements so a coordinator restart cannot multiply GPU slots.
    Other failures and explicit cancellations remain failures; they are never retried here.
    """
    now=time.time() if now is None else now
    replaced={j.get('retry_of') for j in jobs}
    changed=waiting=False
    for job,state in zip(list(jobs),states):
        retries=job.get('retry_count',0)
        if (not remote_name(job['target']) or state['state']!='failed' or state.get('exit_code')!=75
                or job['id'] in replaced or retries>=5):
            continue
        ended=datetime.fromisoformat(state['ended'].replace('Z','+00:00')).timestamp()
        if now < ended+min(300,30*2**retries):
            waiting=True
            continue
        index=1+max((j.get('index',i) for i,j in enumerate(jobs)),default=-1)
        result=api('jobs',worker_spec(ws,run,int(parent),job['target'],index))
        jobs.append(dict(id=result['id'],target=job['target'],index=index,
                         retry_of=job['id'],retry_count=retries+1))
        write(record,jobs)
        M.R.say('status',f'{job["target"]} worker {job["id"]} temporarily unavailable; queued replacement {result["id"]}'
                f' (retry {retries+1}/5), retaining completed maps')
        changed=True
    return changed,waiting


def coordinate(ws,run,remote_workers=None,local_gpus=None,machine=None):
    parent=os.environ.get('ORCH_JOB_ID')
    if not parent:
        raise RuntimeError('Submit the map coordinator through the orchestrator')
    started=time.time()
    record=run/'parallel'/f'jobs_{parent}.json'
    trained=M.D.I.read(run/'trained_round.json')
    with locked(run/'map_worker.lock',timeout=0):
        M.A.set_status(run,'parallel maps starting',done=False,error=None,maps_job=parent)
        invalidate_changed_maps(ws,run,trained,parent)
        jobs=M.D.I.read(record) if record.exists() else []
        targets=worker_targets(remote_workers,local_gpus,machine)
        for i,target in enumerate(targets):
            if i < len(jobs):
                continue
            result=api('jobs',worker_spec(ws,run,int(parent),target,i))
            jobs.append(dict(id=result['id'],target=target,index=i));write(record,jobs)
        previous=None
        while True:
            states=[api(f'jobs/{j["id"]}') for j in jobs]
            complete=rows(run)
            retry_waiting=False
            if len(complete)<len(trained['strips']):
                changed,retry_waiting=retry_unavailable(ws,run,jobs,states,parent,record)
                if changed:
                    continue
            key=(len(complete),tuple(j['state'] for j in states))
            if key!=previous:
                running=sum(j['state']=='running' for j in states)
                M.A.set_status(run,f'parallel maps: {len(complete)} of {len(trained["strips"])}; {running} workers active',done=False)
                M.R.say('progress',f'{len(complete)}/{len(trained["strips"])}')
                M.R.say('status',f'{len(complete)}/{len(trained["strips"])} maps; {running} GPU workers active')
                previous=key
            if all(j['state'] in ('succeeded','failed','cancelled','blocked','lost','interrupted') for j in states):
                if retry_waiting:
                    time.sleep(5)
                    continue
                # Acceptance can land after a strip was mapped. Completion must
                # describe the currently served geometry, not only existing files.
                if invalidate_changed_maps(ws,run,trained,parent):
                    for target in targets:
                        index=1+max((j.get('index',i) for i,j in enumerate(jobs)),default=-1)
                        result=api('jobs',worker_spec(ws,run,int(parent),target,index))
                        jobs.append(dict(id=result['id'],target=target,index=index))
                        write(record,jobs)
                    continue
                if resume_writers(ws,run,jobs,parent,record):
                    continue
                break
            time.sleep(5)
        try:
            M.R.finish_maps(run,trained,rows(run),started)
        except BaseException as exc:
            failed=[dict(id=j['id'],state=j['state'],reason=j.get('reason')) for j in states if j['state']!='succeeded']
            M.A.set_status(run,'parallel maps interrupted',done=False,error=f'{exc}; worker results: {failed}')
            raise
    return jobs


def coordinator_spec(ws,run,remote_workers=None,local_gpus=None,machine=None):
    worker_targets(remote_workers, local_gpus, machine)
    argv=[str(M.D.TE.venv_python()),'-u',str(Path(__file__).resolve()),'coordinate','--workspace',str(ws),
          '--run',str(run)]
    if remote_workers is not None:
        argv += ['--remote-workers', str(remote_workers)]
    if local_gpus is not None:
        argv += ['--local-gpus='+','.join(local_gpus)]
    if machine:
        argv += ['--machine', machine]
    return dict(name=f'annotator: {run.name} parallel map coordinator',owner='annotator',
        argv=argv,cwd=str(ROOT),env=dict(PYTHONUNBUFFERED='1',RV2A_CONFIG=str(M.A.CONFIG)),
        resources=dict(mem_gb=2,threads=1,gpu='none'),priority=10,mem_cap=True,
        tags=['annotator','parallel-ink-maps'])


def submit(ws,run,remote_workers=None,local_gpus=None,machine=None):
    import uuid
    spec=coordinator_spec(ws,run,remote_workers,local_gpus,machine)
    spec['submit_key']='ink-map-coordinator:'+uuid.uuid4().hex
    return api('jobs',spec)


def queue_notification(run,coordinator):
    """A requested desktop alert follows the map coordinator, including failure outcomes."""
    trained=M.D.I.read(run/'trained_round.json')
    shell=Path(os.environ.get('SystemRoot','C:/Windows'))/'System32/WindowsPowerShell/v1.0/powershell.exe'
    spec=dict(name=f'{trained["scroll"]} {run.name}: report map completion or interruption',owner='annotator',
        argv=[str(shell),'-NoProfile','-File',str(ROOT/'scripts/ink/ink_round_notify.ps1'),'-Mode','Outcome',
              '-RunDirectory',str(run),'-ExpectedMaps',str(len(trained['strips'])),
              '-Receipt',str(run/'completion_notification.json')],cwd=str(ROOT),
        resources=dict(mem_gb=.5,threads=1,gpu='none'),priority=10,mem_cap=True,
        tags=['annotator','completion-notification',trained['scroll']],after_ended=[int(coordinator)],
        submit_key=f'ink-round-outcome:{run}:{coordinator}')
    result=api('jobs',spec)
    write(run/'notification_job.json',dict(result=result,spec=spec))
    return result


if __name__=='__main__':
    import orch_failfast
    orch_failfast.install()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['submit','coordinate','worker'])
    p.add_argument('--workspace',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--parent',type=int)
    p.add_argument('--remote-workers',type=int,help='override map slots per configured GPU worker')
    p.add_argument('--machine',help='restrict to one configured SSH GPU worker')
    p.add_argument('--local-gpus',help='comma-separated local card names, empty for remote only')
    p.add_argument('--smallest',action='store_true')
    a=p.parse_args()
    ws,run=a.workspace.resolve(),a.run.resolve()
    if a.stage=='worker':
        worker(ws,run,a.parent,a.smallest)
    else:
        fn=submit if a.stage=='submit' else coordinate
        local_gpus = None if a.local_gpus is None else [name for name in a.local_gpus.split(',') if name]
        print(fn(ws,run,a.remote_workers,local_gpus,a.machine))
