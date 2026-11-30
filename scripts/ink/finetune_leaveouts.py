"""Plan and run independent region leave-outs with the existing certified fitter.

Linux: bash scripts/ink/finetune_leaveouts.sh --help
No training happens during list/plan. Heavy stages run through the orchestrator.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'scripts/ink')]
import toolchain_env as TE
from workspace_lock import write_json_atomic as write


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def path(value):
    return (ROOT/Path(value).expanduser()).resolve()


def api(route, body=None):
    request = urllib.request.Request('http://127.0.0.1:8790/api/'+route,
        data=None if body is None else json.dumps(body).encode(), headers={'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)
    except urllib.error.URLError as error:
        raise ValueError('Orchestrator request failed: '+str(error)+
            '\nOn Linux, start it with: bash scripts/orchestrator/start_orchestrator.sh') from error


def inventory(workspace, scroll, sheet=None):
    ws = read(workspace/'workspace.json')
    entries = [e for e in ws['regions'] if e.get('scroll') == scroll and not e.get('preview')
        and not e.get('pipeline_preview') and not e.get('exploration', {}).get('draft')
        and (sheet is None or e.get('sheet') == sheet)]
    if not entries:
        raise ValueError('No served regions match this scroll/sheet. Use list to inspect the workspace.')
    if len({e['name'] for e in entries}) != len(entries):
        raise ValueError('Workspace contains duplicate served region names')
    return entries


def resolve_region(value, entries):
    exact = [e for e in entries if e['name'] == value]
    if exact:
        return exact[0]
    short = re.fullmatch(r'line0*(\d+)', value, re.IGNORECASE)
    matches = [e for e in entries if short and re.search(r'_line0*'+str(int(short[1]))+r'$', e['name'])]
    if len(matches) != 1:
        raise ValueError(f'{value!r} matches {len(matches)} regions; use its exact name from list.')
    return matches[0]


def whole_region(entry, reg, voxel_um):
    fragments = reg.get('fragments', [])
    if not fragments:
        raise ValueError('Region has no served fragments: '+entry['name'])
    for f in fragments:
        x,y,X,Y = f['crop']; sx,sy,sX,sY = f['source']
        if min(x,y,sx,sy) < 0 or X <= x or Y <= y or (X-x,Y-y) != (sX-sx,sY-sy):
            raise ValueError('Leave-out requires the saved packed translation geometry: '+entry['name'])
    bounds = [min(f['crop'][0] for f in fragments), min(f['crop'][1] for f in fragments),
              max(f['crop'][2] for f in fragments), max(f['crop'][3] for f in fragments)]
    identity = hashlib.sha256(json.dumps([entry['name'],fragments], sort_keys=True).encode()).hexdigest()[:20]
    return dict(id='leaveout_'+identity, region=entry['name'], scroll=entry['scroll'], sheet=entry['sheet'],
        closeup='packed:'+identity, display_rect=bounds, crop_rects=[f['crop'] for f in fragments],
        sheet_rects=[dict(piece=f['piece'],sheet_rect=f['source']) for f in fragments],
        voxel_um=voxel_um, area_cm2=(bounds[2]-bounds[0])*(bounds[3]-bounds[1])*voxel_um**2/1e8)


def require_file(value, label):
    p = path(value)
    if not p.is_file():
        raise ValueError(f'Missing {label}: {p}\nUse a workspace containing the CT render and its reader config.')
    return p


def plan(args):
    ws = path(args.workspace)
    entries = inventory(ws,args.scroll,args.sheet)
    sheets = {e.get('sheet') for e in entries}
    if len(sheets) != 1 or None in sheets:
        raise ValueError('Choose one sheet with --sheet; list shows the exact names.')
    sheet = next(iter(sheets))
    reader_path = path(args.reader_config) if args.reader_config else TE.config_file('configs/ink/readerv2_annotate.json','RV2A_CONFIG')
    reader = read(require_file(reader_path,'reader config'))
    base = dict(reader['model']); base.update(reader.get('model_by_scroll',{}).get(args.scroll,{}) or {})
    checkpoint = require_file(base['checkpoint'],'base checkpoint')
    if sha(checkpoint) != base['sha256']:
        raise ValueError('Configured base checkpoint checksum does not match; training refused.')
    scales = {float(s['voxel_um']) for s in reader.get('sheets',[]) if s.get('sheet')==sheet and s.get('voxel_um')}
    scale = args.voxel_um if args.voxel_um is not None else next(iter(scales)) if len(scales)==1 else None
    if scale is None or not math.isfinite(scale) or scale <= 0:
        raise ValueError('Specify the actual source scale using --voxel-um (micrometres per pixel).')
    if scales and any(not math.isclose(scale,s,abs_tol=1e-9) for s in scales):
        raise ValueError('--voxel-um differs from the selected sheet in the reader config')
    if not args.leave_out and not args.candidate:
        raise ValueError('Choose --leave-out line10 line26, or --candidate saved_id ...')
    regions = {}
    import surface_snapshot as SS
    for e in entries:
        folder = ws/e['dir']; require_file(folder/'valid.png','region validity mask')
        reg = read(require_file(folder/'region.json','region metadata'))
        report = require_file(reg.get('layers_report',''),'surface layers report')
        blocks = SS.relevant_blocks(SS.resolved_blocks(read(report)),reg['fragments'])
        for block in blocks:
            ledger = require_file(block['ledger'],'source geometry ledger')
            mesh = ledger.parent/ledger.name.removesuffix('_ledger.json')
            for axis in ('mask','x','y','z'):
                require_file(mesh/(axis+'.tif'),'native surface geometry')
        volume = path(reg.get('zarr',''))
        if not volume.exists() or (volume.is_dir() and not (volume/'.zarray').is_file()):
            raise ValueError('Missing local CT layers: '+str(volume)+'; restore depth inputs before training.')
        regions[e['name']] = dict(reg, name=e['name'], path=folder)
    if not (ws/'labels').is_dir() or not any(p.stat().st_size and any(p.name.startswith(e['name']+'_') for e in entries)
                                          for p in (ws/'labels').glob('*_edits.jsonl')):
        raise ValueError('No saved annotation stroke logs in '+str(ws/'labels'))
    selected = [whole_region(e,regions[e['name']],scale)
                for e in (resolve_region(name,entries) for name in args.leave_out)]
    if args.candidate:
        store = read(require_file(ws/'submission_candidates.json','saved submission selections'))
        by_id = {c['id']:c for c in store['candidates']}
        for cid in args.candidate:
            if cid not in by_id or by_id[cid]['region'] not in regions:
                raise ValueError('Saved candidate is missing or outside the selected sheet: '+cid)
            c = copy.deepcopy(by_id[cid])
            if not math.isclose(float(c['voxel_um']),scale,abs_tol=1e-9):
                raise ValueError('Saved candidate scale differs: '+cid)
            selected.append(c)
    if len({c['id'] for c in selected}) != len(selected):
        raise ValueError('A leave-out was selected more than once')
    # This same check runs again inside the frozen geometry snapshot.
    import submission_c21_loo as C
    for c in selected:
        C.verify_selection_sources(regions[c['region']],c)
    out = path(args.output)
    if out == ROOT or not out.is_relative_to(ROOT) or out == ws or out in ws.parents:
        raise ValueError('--output must be a new campaign directory inside this repository')
    if out.exists() and any(out.iterdir()):
        raise ValueError('Output is not empty; use submit/resume for an existing plan, or choose a new output.')
    reader = copy.deepcopy(reader); reader['workspace'] = str(ws)
    out.mkdir(parents=True,exist_ok=True)
    write(out/'reader_config.json',reader)
    write(out/'leaveout_selections.json',dict(candidates=selected))
    cfg = dict(scroll=args.scroll,sheet=sheet,lines=os.path.commonprefix([e['name'] for e in entries]),
        regions=[e['name'] for e in entries],workspace=str(ws),output=out.relative_to(ROOT).as_posix(),
        package=(out/'package').relative_to(ROOT).as_posix(),private_runs=True,candidates=[c['id'] for c in selected],
        candidate_store=str(out/'leaveout_selections.json'),candidate_store_sha256=sha(out/'leaveout_selections.json'),
        reader_config=str(out/'reader_config.json'),reader_config_sha256=sha(out/'reader_config.json'),
        base_sha256=base['sha256'],voxel_um=scale,proximity_vox=20,gpu=args.gpu,threads=args.threads,
        python_executable=sys.executable,
        reverse_control=args.reverse,base_reverse_control=args.reverse,priority=9,
        replay_mem_gb=args.memory_gb or 96,prepare_mem_gb=args.memory_gb or 64,train_mem_gb=args.memory_gb or 112)
    write(out/'leaveouts.json',cfg)
    print(f'Plan: {out/"leaveouts.json"}\nBase: {base.get("label",checkpoint.name)}\nTraining strips: {len(entries)}')
    for n,c in enumerate(selected,1):
        print(f'  {n}: leave out {c["region"]} ({c["id"]})')
    print('Each selection gets its own model: up to six scoring fits plus the final 400-step fit.\n'
          'Exclusions: complete intersecting fragments + 128 pixels, and 20 voxels in 3D across all training strips.\n'
          'No jobs started. Submit this plan when ready.')
    return out/'leaveouts.json'


def checked_config(config):
    config = path(config); cfg = read(config)
    for key in ('candidate_store','reader_config'):
        if sha(cfg[key]) != cfg[key+'_sha256']:
            raise ValueError('Planned input changed: '+key)
    return config,cfg


def submit(config):
    config,cfg = checked_config(config)
    service = api('status')
    names = [g['name'] for g in service.get('gpus',[])]
    if not names or (cfg['gpu']!='any' and cfg['gpu'] not in names):
        raise ValueError('Requested GPU is not configured in the orchestrator: '+str(names))
    import torch
    if not torch.cuda.is_available():
        raise ValueError('This Python environment cannot use CUDA. Use the annotator GPU environment before submitting.')
    os.environ['RV2A_CONFIG'] = cfg['reader_config']
    import submission_c21_loo as C
    C.submit(config)
    print('Jobs submitted. Inspect status with this same plan path. Report: '+str(ROOT/cfg['output']/'REPORT.html'))


def status(config, resume=False):
    config,cfg = checked_config(config); out = ROOT/cfg['output']
    if not (out/'jobs.json').is_file():
        raise ValueError('No jobs submitted for this plan yet')
    for stage,job_id in read(out/'jobs.json').items():
        job = api(f'jobs/{job_id}')
        if resume and job['state'] in ('failed','cancelled','interrupted','lost','blocked'):
            if stage=='freeze' and not (out/'runs.json').exists():
                raise ValueError('Snapshot did not finish. Keep its log and create a plan in a new output directory.')
            api(f'jobs/{job_id}/requeue',dict(reason='Resume the same frozen leave-out campaign'))
            job = api(f'jobs/{job_id}')
        print(f'{stage:14} {job_id:7} {job["state"]:12} {job.get("reason") or job.get("status","")}')
        if job['state'] in ('failed','interrupted','lost'):
            print('  Log: '+job.get('log_path','(see orchestrator)'))
    print('Results: '+str(out/'REPORT.html'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command',required=True)
    for command in ('list','plan'):
        s = sub.add_parser(command)
        s.add_argument('--workspace',required=True); s.add_argument('--scroll',required=True)
        s.add_argument('--sheet',help='Required when the scroll has several served sheets')
        if command=='plan':
            s.add_argument('--leave-out',nargs='+',default=[],metavar='REGION',help='Exact region names or unambiguous line10 aliases')
            s.add_argument('--candidate',nargs='+',default=[],metavar='ID',help='Saved submission candidate IDs')
            s.add_argument('--output',required=True); s.add_argument('--reader-config')
            s.add_argument('--voxel-um',type=float); s.add_argument('--gpu',default='any')
            s.add_argument('--threads',type=int,default=8)
            s.add_argument('--memory-gb',type=float,help='Override host-RAM admission claims for replay/prepare/training')
            s.add_argument('--reverse',action='store_true',help='Also make reversed-depth control images')
    for command in ('submit','status','resume'):
        sub.add_parser(command).add_argument('config',help='The leaveouts.json plan')
    a = p.parse_args()
    try:
        if a.command=='list':
            ws = path(a.workspace); entries = inventory(ws,a.scroll,a.sheet)
            for e in entries:
                print(e['name']+'\t'+str(e.get('sheet','(no sheet)')))
            if (ws/'submission_candidates.json').is_file():
                names = {e['name'] for e in entries}
                for c in read(ws/'submission_candidates.json')['candidates']:
                    if c['region'] in names: print('candidate '+c['id']+'\t'+c['region'])
        elif a.command=='plan':
            if a.threads<1 or (a.memory_gb is not None and (not math.isfinite(a.memory_gb) or a.memory_gb<=0)):
                raise ValueError('Threads and memory claims must be positive')
            plan(a)
        elif a.command=='submit': submit(a.config)
        else: status(a.config,resume=a.command=='resume')
    except (ValueError,OSError,KeyError) as error:
        p.exit(2,'Error: '+str(error)+'\n')


if __name__=='__main__':
    main()
