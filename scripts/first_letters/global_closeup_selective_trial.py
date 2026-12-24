"""Offline selective donor repair of a measured Global chart joint.

Supply a reservation receipt to pin the engine, collision checker, seed
and measured branches. A window run can reject a proposal but cannot
qualify a full export.
"""
import argparse
import csv
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

from global_closeup import ROOT, read, require, save, sha, verify
import global_closeup_chart_joints as joints
from global_closeup_joint_graph import donor_grid
from global_closeup_joint_reserve import audit_surface, check_contacts, check_export, qualify
from global_closeup_score import joint_impact, original_assignments, part_ids, placements
from global_closeup_selective import Mesh, check_samples, partition, prepare, readback, records, search


def coverage(folder):
    with (folder/'coverage.csv').open(newline='') as f:
        return {int(r['section']):tuple(int(r[k]) for k in ('pixels','connected_tray','components'))
                for r in csv.DictReader(f)}


def verify_window(prior, window, ids):
    """Never compare a cropped donor to a differently resolved baseline."""
    for k in ids:
        a,b = donor_grid(window,k),donor_grid(prior,k)
        require(all(np.array_equal(x,y) for x,y in zip(a,b)), f'Window changed baseline section {k}')
    labels = part_ids(window)
    full = part_ids(prior)
    require(labels.shape==full.shape and (labels[labels>=0]==full[labels>=0]).all(),
            'Window changed original part IDs')


def delta(before, after, donors, section):
    """Keep total coverage and useful connected area separate."""
    changes = {k:[b-a for a,b in zip(before[k],after[k])] for k in [*donors,section]}
    area = sum(r[0] for r in changes.values())
    tray = sum(r[1] for r in changes.values())
    return dict(delta=changes,coverage_change=area,undersized_change=tray,useful_change=area-tray,
                regressions=[k for k in donors if changes[k][1]>=0 or changes[k][0]<0])


def audit(folder, prior, reservation, solver, threads, *, window=False):
    ledger = read(folder/'cuts.json')
    section = ledger['section']
    edits = ledger['edits']
    ids = sorted({e['donor'] for e in edits})
    report = joints.connected_report(folder,section,reservation['seed'])
    check_export(solver,folder,report,reservation['major'],threads)
    tags = np.memmap(folder/'result/global_surface_chart.i32','<i4','r')
    used = np.zeros(ledger['original_slots']+len(edits),bool)
    for start in range(0,len(tags),4000000):
        batch = tags[start:start+4000000]
        require(batch.min()>=0 and batch.max()<len(used), 'Missing chart label')
        used[batch] = True
    require(all(used[e['chart']] and used[e['slot']] for e in edits),'Invisible chart fragment')
    contacts = {}
    with (folder/'result/sections.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            k = int(row['region'])
            if k in ids:
                bounds = [int(row[name]) for name in ('v_begin','v_end','f_begin','f_end')]
                contacts[k] = audit_surface(solver,folder/'result/global_surface.vmesh',
                                            folder/f'intersections_{k}.bin',bounds,threads)
    require(sorted(contacts)==ids, 'Missing edited donor')
    before,after = coverage(prior),coverage(folder)
    result = delta(before,after,ids,section)
    result.update(window=window,donor_intersections=contacts,seed_share=report['share'],
                  source_charts_cut=len(edits),returned_faces=sum(e['returned']['faces'] for e in edits))
    if not window:
        require(before.keys()==after.keys(), 'Changed full section set')
        others = before.keys() - set(ids) - {section}
        result['other_sections_changed'] = sorted(k for k in others if before[k]!=after[k])
    result['passes_local_checks'] = (not result['regressions'] and result['coverage_change']>=0
        and result['useful_change']>0 and result['undersized_change']<0 and report['share']>=.99
        and report['connected_faces']>=.99*read(prior/'joint_connectivity.json')['connected_faces']
        and not any(r['pairs'] for r in contacts.values()))
    save(folder/'cut_audit.json',result)
    return result


def full_metadata(parent, prior, dest, meta, hashes, slots, reservation):
    for name in set(meta['derived'])|{'growth.csv'}:
        if name!='regions.i32':
            shutil.copyfile(prior/name,dest/name)
    meta['chart_joint']['assignments'] = hashes['active/parts.i32']
    meta['derived'].update(hashes)
    meta['derived']['active/placements.csv'] = sha(dest/'active/placements.csv')
    meta['selective_cut'] = dict(hashes=hashes,slots=slots,source_regions=sha(parent/'regions.i32'),
                                reservation=sha(reservation),prior=sha(prior/'inputs.json'))
    save(dest/'inputs.json',meta)
    old = part_ids(parent)
    new = np.fromfile(meta['physical']['chart_joint_joint_parts.i32'],'<i4')
    original_assignments(dest,meta,old,new)


def run(args):
    prior,dest = args.prior.resolve(),args.out.resolve()
    require(not dest.exists(), 'Choose a new trial folder')
    require(not (args.window and args.require_preservation), 'Preservation requires a full export')
    pins = read(args.reservation)
    parent = Path(pins['source'])
    meta,pool = joints.check_source(prior,dest)
    original,_ = joints.check_source(parent,dest)
    info = meta['chart_joint']
    section = info['section']
    joint = Path(meta['physical']['chart_joint_joint_plan']).parent
    base = args.window or prior
    verify(dict(engine=args.exe,solver=args.solver,reservation=args.reservation,
                fit=parent/'active/sections.bin',prior=prior/'active/sections.bin',
                base=base/'active/sections.bin',source=joint/'active/sections.bin',
                ref=prior/'result/global_surface.vmesh',surface=base/'result/global_surface.vmesh'),dest)
    require(sha(args.exe)==pins['engine'] and sha(args.solver)==pins['solver'] and
            info['seed']==pins['seed'] and info['plan']==sha(joint/'plan.json') and
            joints.fingerprint(joint)==read(joint/'verified.json') and
            original['derived']['regions.i32']==meta['derived']['regions.i32'] and
            1<=info['depth']<=6 and meta['current_assembly_record']==original['current_assembly_record'],
            'Changed solver, source, depth or original joint')
    params = read(meta['physical']['strip'])['params']
    require(params['kibble_area_vox2']==250000 and params['merge_gap_vox']==pins['merge_gap'],
            'Unexpected size threshold or merge gap')
    check_contacts(read(prior/'joint_connectivity.json'),pins['major'])
    impact = joint_impact(parent,prior)
    require(impact==read(prior/'score/joint_impact.json'), 'Prior impact changed')
    candidates = [r['parent'] for r in impact['donors']
                  if r['change']>0 and r['parent']==r['remainder']]
    donors = args.donor or candidates
    require(donors and len(set(donors))==len(donors) and set(donors)<=set(candidates),
            'Expected unique, still present, damaged donors')
    if args.window:
        verify_window(prior,base,[section,*donors])
    old,active = part_ids(parent),part_ids(prior)
    proposal = part_ids(joint)
    require(np.array_equal(active,np.where(proposal>=0,proposal,old)), 'Stale assignment')
    regions = np.fromfile(parent/'regions.i32','<i4')
    mesh = Mesh(pool,regions)
    frames = placements(prior,{section,*donors})
    dest.mkdir(parents=True)
    selected,estimates = search(parent,base,joint,donors,mesh,frames,old,active,section,
                                args.widths,args.limit,protect_area=not args.explore)
    save(dest/'estimates.json',estimates)
    if not selected:
        require(not args.require_preservation, 'No qualifying cut')
        print('No supported improvement. Original partition unchanged.')
        return
    plan = prepare(mesh,selected,old,active,frames,section)
    originals = dict(records(parent,estimates))
    hashes = partition(base,dest,joint,originals,frames,plan,section,regions)
    readback(dest,hashes,mesh,old,part_ids(base),regions)
    save(dest/'cut_inputs.json',dict(parent=str(parent),prior=str(prior),base=str(base),window=bool(args.window),
         reservation=sha(args.reservation),engine=pins['engine'],solver=pins['solver'],hashes=hashes))
    if args.window:
        subprocess.run([args.exe,'publish',dest,str(args.threads)],check=True)
        subprocess.run([args.exe,'measure-joint',dest,str(pins['merge_gap']),'250000',
                        str(args.threads),str(section)],check=True)
    else:
        full_metadata(parent,prior,dest,meta,hashes,len(plan),args.reservation)
        for stage in ('publish','measure'):
            subprocess.run([sys.executable,'-B',ROOT/'scripts/first_letters/global_closeup_refine.py',stage,
                            '--exe',args.exe,'--out',dest,'--threads',str(args.threads)],check=True)
    samples = check_samples(dest,mesh,frames)
    save(dest/'cut_samples.json',samples)
    result = audit(dest,prior,pins,args.solver,args.threads,window=bool(args.window))
    if not args.window:
        final = joint_impact(parent,dest)
        save(dest/'score/joint_impact.json',final)
        result['full_export'] = qualify(final)
        save(dest/'cut_audit.json',result)
    print('Selective cut readback',result,flush=True)
    if args.require_preservation:
        require(result['passes_local_checks'] and result['full_export']['preserves_donors'],
                'Selective trial failed donor or full export preservation')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('prior','reservation','out','exe','solver'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--window',type=Path,help='Measured alias neighbourhood for offline tests only')
    p.add_argument('--donor',type=int,action='append',help='Restrict to this donor, repeatable')
    p.add_argument('--widths',nargs='+',type=float,default=[4,5,6,7,8,10,12,16])
    p.add_argument('--limit',type=int,default=32,help='Paths per donor')
    p.add_argument('--threads',type=int,choices=range(1,65),default=4)
    p.add_argument('--explore',action='store_true',help='Also test proposals with predicted coverage loss')
    p.add_argument('--require-preservation',action='store_true',
                   help='Fail unless both local and full donor audits pass')
    run(p.parse_args())


if __name__=='__main__':
    main()
