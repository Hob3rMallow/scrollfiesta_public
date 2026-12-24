"""Reserve donor chart bridges and check broken source seams on a scored experimental joint.

The optimizer works on the measured shared-edge graph. Its estimates are
search costs only. The full native export has the final say on every cut.
"""
import argparse
import csv
from pathlib import Path
import subprocess
import sys

import numpy as np

import global_closeup_chart_joints as joints
from global_closeup import ROOT, read, require, save, sha, storage, verify
from global_closeup_chart_partition import retain_connected, transfer
from global_closeup_joint_graph import donor_grid, graphs, observed_cut
from global_closeup_score import joint_impact


CONTACT = np.dtype([('a','<i4'),('b','<i4'),('overlap','<i4'),('crossing','<i4'),
                    ('gap','<f4'),('cosine','<f4')])


def audit_surface(solver, mesh, out, bounds, threads):
    """Use original face order and count each nonincident pair once."""
    subprocess.run([solver,'audit',mesh,out,*map(str,bounds),str(threads)],check=True)
    require(out.stat().st_size%CONTACT.itemsize==0,'Truncated intersection report')
    contacts = np.fromfile(out,CONTACT)
    return dict(pairs=len(contacts),overlaps=int(contacts['overlap'].sum()),
                crossings=int(contacts['crossing'].sum()),max_gap=float(contacts['gap'].max(initial=0)))


def check_export(solver, base, report, major, threads):
    check_contacts(report,major)
    with (base/'result/sections.csv').open(newline='') as f:
        row, = [r for r in csv.DictReader(f) if int(r['region'])==report['section']]
    bounds = [int(row[k]) for k in ('v_begin','v_end','f_begin','f_end')]
    require(bounds[1]-bounds[0]==report['vertices'] and bounds[3]-bounds[2]==report['faces'],
            'Wrong section in connectivity report')
    result = audit_surface(solver,base/'result/global_surface.vmesh',base/'intersections.bin',bounds,threads)
    save(base/'intersections.json',result)
    require(not result['pairs'],'Overlapping or crossing triangles in exported joint')


def conflicts(links, poses, regions, centres):
    """Chart boundaries that agree in both source frames but separate after placement."""
    index = np.full(len(regions), -1, '<i4')
    index[poses['chart']] = np.arange(len(poses))
    a, b = links['a'], links['b']
    require(np.all((a>=0) & (a<len(index)) & (b>=0) & (b<len(index))), 'Invalid contact chart')
    u = links[(index[a]>=0) & (index[b]>=0)]
    a, b = u['a'], u['b']
    pa, pb = poses[index[a]], poses[index[b]]
    la = u['ax'].astype(float) + 1j*u['ay']
    lb = u['bx'].astype(float) + 1j*u['by']
    before = abs(centres[a] + la - centres[b] - lb)
    after = abs(pa['center'] + pa['rotation']*la - pb['center'] - pb['rotation']*lb)
    defect = ((regions[a]==regions[b]) & (before<2.) & (u['span']>=10.) & (u['samples']>=5) &
              (u['cosine']>.94) & (u['rms']<1.) & (u['offset']<.9) & (after>=24.))
    ix = np.flatnonzero(defect)[np.argsort(-after[defect], kind='stable')]
    return np.column_stack((a[ix], b[ix])), after[ix]


def refit_subset(graph, charts, regions, seed, pairs):
    """Suggest a smaller trial when an initial mesh fails before donor transfer.

    A list of chart IDs is the only output. Refit the original geometry and
    recheck placement, seams, support and connectivity before considering it.
    """
    enabled = np.zeros(len(regions),bool)
    enabled[charts] = True
    require(len(graph.area)>0 and graph.labels.min()>=0 and enabled[graph.labels].all(),
            'Invalid graph for refit')
    touches = (regions[graph.labels]==seed).any(1)
    def score():
        on, groups, area = graph.components(enabled)
        votes = on & touches
        require(votes.any(),'Missing seed surface')
        main = np.bincount(groups[votes],weights=graph.area[votes]).argmax()
        return area[main],on & (groups==main)
    def without(i):
        enabled[i] = False
        result = score()[0]
        enabled[i] = True
        return result
    for a,b in pairs:
        if enabled[a] and enabled[b]:
            require(regions[a]==regions[b]!=seed,'Unresolved seam inside the original seed')
            enabled[a if without(a)>without(b) else b] = False
    _, core = score()
    return np.unique(graph.labels[core])


def solve(solver, out, size, charts, source, broken, active, donors):
    path = out/'graphs.bin'
    with path.open('xb') as file:
        np.array([size,len(charts),len(donors),len(broken)],'<i4').tofile(file)
        charts.astype('<i4',copy=False).tofile(file)
        broken.astype('<i4',copy=False).tofile(file)
        active.pack(file)
        for k, graph in donors.items():
            ids = charts[source==k]
            np.array([k,len(ids)],'<i4').tofile(file)
            ids.tofile(file)
            graph.pack(file)
    result = out/'subset.i32'
    subprocess.run([solver,path,result],check=True)
    ids = np.fromfile(result,'<i4')
    require(len(ids)>1 and (np.diff(ids)>0).all() and np.isin(ids,charts).all() and
            not np.isin(broken,ids).all(1).any(), 'Invalid solver selection')
    return np.isin(charts,ids)


def divide(ids, centres, depth=0):
    """Try a whole donor, then successively smaller spatially coherent branches."""
    yield ids
    if len(ids)<4 or (depth>=2 and len(ids)<24):
        return
    uv = centres[ids]
    axis = uv.real if np.ptp(uv.real)>np.ptp(uv.imag) else uv.imag
    for half in np.array_split(ids[np.argsort(axis)], 2):
        yield from divide(half,centres,depth+1)


def refine(poses, source, regions, seed, active, donors, selected, *, exchange=None, paired=None):
    """Give charts back when their loss to the receiver is small for the donor gain.

    Recalculate every affected donor after a branch falls off the seed.
    A major direct contact must keep at least 23% of its chart support
    and still pass the independent measured-contact check on export.
    """
    charts = poses['chart']
    group = regions[charts]
    index = np.full(len(regions),-1,'<i4')
    index[charts] = np.arange(len(charts))
    labels = index[active.labels]
    require(labels.min()>=0, 'Foreign chart in receiver')
    touches = group[labels]==seed
    anchors = group[np.unique(labels[touches.any(1) & ~touches.all(1)])]
    major = {int(k):np.flatnonzero(group==k) for k in np.unique(anchors)
             if k!=seed and (anchors==k).sum()>=3 and (group==k).sum()>=100}
    seed_ids = np.flatnonzero(group==seed)
    def supported(mask):
        return mask[seed_ids].sum()>=.90*len(seed_ids) and all(
            mask[ii].sum()>=.23*len(ii) for ii in major.values())

    moved = np.zeros(len(regions),bool)
    def connected(mask):
        moved[charts] = mask
        on, groups, area = active.components(moved)
        use = on & touches.any(1)
        votes = np.bincount(groups[use],weights=active.area[use],minlength=len(area))
        core = int(votes.argmax())
        take = np.zeros(len(charts),bool)
        if votes[core]>0:
            take[labels[on & (groups==core)]] = True
        return take, int(area[core])

    selected, total = connected(selected)
    require(supported(selected), 'Lost seed charts or a major branch')
    kept = np.ones(len(index),bool)
    kept[charts] = ~selected
    initial = {k:g.measure()[1] for k,g in donors.items()}
    def change(k):
        return donors[k].measure(kept)[1]-initial[k]
    costs = {k:change(k) for k in donors}
    steps = []
    # Leave a buffer for unresolved fragments in the receiver and ownership
    # changes on re-export. Bound search on large proposals.
    for _ in range(75):
        debt = sum(costs.values())
        if debt<=-90000:
            break
        best = None
        for k,value in costs.items():
            if value<9500:
                continue
            for ii in divide(np.flatnonzero(selected & (source==k)), poses['center']):
                kept[charts[ii]] = True
                gain = value-change(k)
                kept[charts[ii]] = False
                if gain<=6000:
                    continue
                trial = selected.copy()
                trial[ii] = False
                after, area = connected(trial)
                if not supported(after):
                    continue
                diff = selected & ~after
                kept[charts[diff]] = True
                delta = {int(s):change(s) for s in np.unique(source[diff])}
                kept[charts[diff]] = False
                recovered = sum(costs[s]-c for s,c in delta.items())
                # Avoid overpaying for improvements beyond the missing area.
                rate = min(recovered,max(debt+250000,100000))/max(1,total-area)
                if recovered>5000 and (best is None or rate>best[0]):
                    best = rate,after,area,delta,k
        if best is None:
            break
        _,selected,total,delta,k = best
        kept[charts] = ~selected
        costs.update(delta)
        steps.append(dict(donor=k,charts=int(selected.sum()),change=sum(costs.values()),connected=total))
    # A single chart can also bring an entire small island into the joint.
    # Reconsider both directions after the coarse cuts. Evaluate every round
    # on the seed component alone. Individual improvements can depend on
    # detached charts which will be left behind.
    trials = []
    def loss(values):
        return sum(max(c,0) for c in values.values())
    for phase, search in (('single',exchange),('paired',paired)):
        if search is None:
            continue
        # Restart from the best admissible cut. The second search must beat
        # the first on connected area without spending any of its savings.
        current = selected
        budget, gross = sum(costs.values()), loss(costs)
        for step in range(1,4):
            proposal, area = connected(search(charts[current],step))
            if not supported(proposal) or np.array_equal(proposal,current):
                break
            kept[charts] = ~proposal
            updated = {k:change(k) for k in donors}
            # Compare competing cuts with the same initial budgets. Choose
            # the largest qualifying seed surface among all three.
            better = area>total and sum(updated.values())<=budget and loss(updated)<=gross
            trials.append(dict(phase=phase,step=step,charts=int(proposal.sum()),connected=area,
                               donor_change=sum(updated.values()),gross_loss=loss(updated),improved=better))
            if better:
                selected,total,costs = proposal,area,updated
            current = proposal
    return charts[selected],dict(major=sorted(major),steps=steps,exchanges=trials,connected=total,
                                 donor_change=sum(costs.values()),gross_loss=loss(costs),
                                 worse=sum(c>0 for c in costs.values()))


def check_contacts(report, major):
    joints.check_connected(report)
    anchored = {r['region'] for r in report['groups'] if r['measured_contacts_to_seed']>=2}
    require(set(major)<=anchored,'Lost a measured branch of the seed')


def assess(impact):
    """Count gross and net losses separately. Improvements elsewhere cannot hide a cut."""
    worse = [d for d in impact['donors'] if d['change']>0]
    return dict(worse=len(worse),gross_loss=sum(d['change'] for d in worse),
                largest_loss=max((d['change'] for d in worse),default=0),
                undersized_change=impact['change'],coverage_change=impact['total_coverage_change'],
                useful_change=impact['total_coverage_change']-impact['change'],
                preserves_donors=not worse and impact['change']<=0 and impact['total_coverage_change']>=0)


def qualify(impact):
    """Reconcile the actual native counts before certifying a reservation."""
    donors = impact['donors']
    require(donors and len({row['parent'] for row in donors}) == len(donors) and
            all(row['before'] >= 0 and row['after'] >= 0 and row['transferred'] > 0 and
                row['after'] - row['before'] == row['change'] for row in donors),
            'Missing, duplicate or inconsistent donor rows')
    require(impact['donor_change'] == sum(row['change'] for row in donors) and
            impact['new_section'] >= 0 and
            impact['after'] - impact['before'] == impact['change'] ==
            impact['donor_change'] + impact['new_section'] + impact['other_change'],
            'Inconsistent full export accounting')
    report = assess(impact)
    failures = []
    if report['worse']:
        failures.append('donor_fragmentation')
    if report['undersized_change'] > 0:
        failures.append('more_undersized_area')
    if report['coverage_change'] < 0:
        failures.append('lost_surface')
    return dict(report, failures=failures)


def return_bridge(graph, receiver, moved, candidates, regions, seed):
    """Find one chart whose return is predicted to save a qualifying area."""
    left = ~moved
    small = graph.measure(left)[1]
    def gain(chart):
        left[chart] = True
        try:
            return small-graph.measure(left)[1]
        finally:
            left[chart] = False
    require(len(candidates) and moved[candidates].all(), 'Unknown bridge candidate')
    saved,chart = max((gain(c),int(c)) for c in candidates)
    require(saved>=250000, 'No qualifying bridge recovery predicted')
    active = moved.copy()
    active[chart] = False
    require(receiver.labels.min()>=0 and receiver.labels.max()<len(active) and
            moved[receiver.labels].all(), 'Unassigned receiver chart')
    on,groups,mass = receiver.components(active)
    seed_faces = on & (regions[receiver.labels]==seed).any(axis=1)
    require(seed_faces.any(), 'Return would remove the seed')
    core = int(np.bincount(groups[seed_faces],weights=receiver.area[seed_faces]).argmax())
    subset = np.unique(receiver.labels[on & (groups==core)])
    returned = np.setdiff1d(np.flatnonzero(moved),subset)
    left[returned] = True
    recovered = small-graph.measure(left)[1]
    require(recovered>=250000, 'Detached charts erase the bridge gain')
    return subset,dict(winner=chart,returned=returned.tolist(),predicted_small=small,
                       estimated_recovery=recovered,connected=int(mass[core]))


def feedback(source, joint, actual, prior, ids, regions, owners, old, report, out):
    """Replay a reserved cut against its measured donor, before a fresh export."""
    verify({tag+name:base/'result'/name for tag,base in [('old',source),('trial',actual)]
            for name in ('global_surface.vmesh','global_surface_chart.i32','sections.csv')},
           out,report_only=True)
    require(read(joint/'verified.json')==joints.fingerprint(joint) and
            np.array_equal(ids,np.fromfile(joint/'selected.bin',joints.POSES)['chart']),
            'Different predecessor selection')
    previous = read(joint/'plan.json')
    transfer_info = read(actual/'inputs.json')['chart_joint']
    require(previous['inputs']==prior['inputs'] and previous['seed']==prior['seed'] and
            previous.get('reserved_from')==report['prior'] and
            transfer_info['plan']==sha(joint/'plan.json') and transfer_info['transferred']==len(ids),
            'Different predecessor export')
    check_contacts(read(actual/'joint_connectivity.json'),report['major'])
    impact = joint_impact(source,actual)
    require(qualify(impact)['worse']>0, 'No damaged donor')
    row = max(impact['donors'],key=lambda r:r['change'])
    k = row['parent']
    moved = np.zeros(len(regions),bool)
    moved[ids] = True
    graph,missing = observed_cut(donor_grid(source,k),donor_grid(actual,row['remainder']),moved)
    require(missing>0, 'No missing donor faces')
    candidates = ids[[owners[p]==k for p in old[ids]]]
    require(len(candidates)==row['transferred'], 'Different donor assignment')
    section = transfer_info['section']
    receiver = graphs(actual,{section})[section]
    subset,result = return_bridge(graph,receiver,moved,candidates,regions,prior['seed'])
    for region,fraction in [(prior['seed'],.90)]+[(r,.23) for r in report['major']]:
        require((regions[subset]==region).sum()>=fraction*report['source_counts'][str(region)],
                'Bridge would cost too many seed or branch charts')
    result.update(donor=k,missing=missing,measured_small=row['after'],previous=sha(joint/'plan.json'))
    return subset,result


def plan(campaign, out, exe, solver, repair_from=None):
    joint = campaign/'joint'
    observed = campaign/'joint_sections'
    manifest = read(campaign/'campaign.json')
    contract = manifest['contract']
    for stage,base in [('joint.refit',joint),('joint_sections.publish',observed),
                       ('joint_sections.measure',observed)]:
        bindings = manifest['stages'][stage]['bindings']
        require(bindings and all(storage.identity((base/name).stat())==sig for name,sig in bindings.items()),
                'Changed experimental results for '+stage)
    prior = read(joint/'plan.json')
    source = Path(prior['source'])
    inputs, pool = joints.check_source(source,out)
    cfg = read(Path(inputs['physical']['strip']))['params']
    require(cfg['kibble_area_vox2']==250000, 'Reservation requires the 250,000 pixel threshold')
    evidence = contract.get('joint_evidence')
    folder = Path(evidence['path']) if evidence else campaign/'joint_evidence'
    contacts = folder/'contacts.bin'
    paths = dict(solver=solver,exe=exe,contacts=contacts)
    for tag,base in [('old',source),('full',observed),('candidate',joint)]:
        for name in ('global_surface.vmesh','global_surface_chart.i32','sections.csv'):
            paths[tag+'_'+name] = base/'result'/name
    verify(paths,out)
    require(not out.exists(), 'Reservation needs a fresh output')
    require(prior['partial_passes'] is None and prior['ledger'] and
            prior['inputs']==sha(source/'inputs.json') and prior['selected']==sha(joint/'selected.bin') and
            read(joint/'verified.json')==joints.fingerprint(joint), 'Changed or partial proposal')
    receipt = read(folder/'evidence.json')
    require((not evidence or evidence['receipt']==sha(folder/'evidence.json')) and
            sha(exe)==contract['sha256']==receipt['engine'] and
            sha(contacts)==prior['contacts']==receipt['contacts'], 'Changed engine or boundary evidence')
    measured = read(observed/'inputs.json')['chart_joint']
    require(measured['plan']==sha(joint/'plan.json') and measured['seed']==prior['seed'],
            'Wrong whole-scroll transfer')
    for base in (joint,observed):
        joints.check_connected(read(base/'joint_connectivity.json'))
    impact = joint_impact(source,observed)
    poses = np.fromfile(joint/'selected.bin',joints.POSES)
    charts = poses['chart']
    regions = np.fromfile(source/'regions.i32','<i4')
    old = np.fromfile(source/'active/parts.i32','<i4')
    require(len(charts)==measured['transferred'] and (np.diff(charts)>0).all() and
            0<=charts[0] and charts[-1]<len(old)==len(regions), 'Bad chart list')
    with (source/'active/placements.csv').open(newline='') as stream:
        owners = {int(r['region']):int(r['section']) for r in csv.DictReader(stream)}
    previous = np.array([owners[k] for k in old[charts]],'<i4')
    order = [row['parent'] for row in impact['donors']]
    require(set(previous)==set(order),'Donor list changed')
    idx = joints.source_geometry(pool,regions)[0]
    centres = np.zeros(len(regions),'<c16')
    centres[idx['id']] = joints.as_complex((idx['lo']+idx['hi'])*.5)
    pairs, gaps = conflicts(np.memmap(contacts,joints.LINKS,'r'),poses,regions,centres)
    out.mkdir(parents=True)
    with (out/'broken.csv').open('x',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(('a','b','distance'))
        for (a,b),d in zip(pairs,gaps):
            writer.writerow((a,b,d))
    section = measured['section']
    active = graphs(observed,{section})[section]
    old_graphs = graphs(source,set(order))
    donors = {k:old_graphs[k] for k in order}
    print('Audited',len(donors),'donors and',len(pairs),'broken seams',flush=True)
    subset = solve(solver,out,len(old),charts,previous,pairs,active,donors)
    def exchange(ids,step,paired=False):
        phase = 'paired_' if paired else ''
        before, after = out/f'{phase}start{step}.i32',out/f'{phase}exchange{step}.i32'
        ids.tofile(before)
        cmd = [solver,out/'graphs.bin',after,before]
        if paired:
            cmd.append('paired')
        subprocess.run(cmd,check=True)
        fresh = np.fromfile(after,'<i4')
        require(len(fresh)>1 and (np.diff(fresh)>0).all() and np.isin(fresh,charts).all() and
                not np.isin(pairs,fresh).all(1).any(), 'Exchange reopened a seam or added a foreign chart')
        return np.isin(charts,fresh)
    ids, report = refine(poses,previous,regions,prior['seed'],active,donors,subset,exchange=exchange,
                         paired=lambda ids,step: exchange(ids,step,True))
    report['prior'] = sha(joint/'verified.json')
    if repair_from:
        report['source_counts'] = {str(r):int((regions[charts]==r).sum())
                                   for r in [prior['seed']]+report['major']}
        ids,repair = feedback(source,repair_from/'joint',repair_from/'joint_sections',prior,
                              ids,regions,owners,old,report,out)
        report = dict(major=report['major'],initial=report,repair=repair,connected=repair['connected'])
    ids.tofile(out/'selection.i32')
    report.update(charts=len(ids),before=len(charts),broken=len(pairs),seed=prior['seed'],
                  source=str(source),prior=sha(joint/'verified.json'),selection=sha(out/'selection.i32'),
                  solver=sha(solver),engine=sha(exe),merge_gap=int(cfg['merge_gap_vox']))
    save(out/'reservation.json',report)
    print('Cut estimate',{k:v for k,v in report.items() if k!='steps'},flush=True)
    return report


def export(campaign, out, exe, report, threads, through, solver):
    source = Path(report['source'])
    stage = out/'joint'
    stage.mkdir()
    previous = campaign/'joint'
    require(sha(previous/'verified.json')==report['prior'] and
            joints.fingerprint(previous)==read(previous/'verified.json') and
            sha(out/'selection.i32')==report['selection'] and sha(exe)==report['engine'] and
            sha(solver)==report['solver'],
            'Changed selection or predecessor')
    section = retain_connected(source,previous,stage,transfer_charts=np.fromfile(out/'selection.i32','<i4'))
    subprocess.run([exe,'publish',stage,str(threads)],check=True)
    subprocess.run([exe,'measure-joint',stage,str(report['merge_gap']),'250000',str(threads),str(section)],
                   check=True)
    check_export(solver,stage,joints.connected_report(stage,section,report['seed']),report['major'],threads)
    save(stage/'verified.json',joints.fingerprint(stage))
    if through=='joint':
        return
    target = out/'joint_sections'
    transfer(source,stage,target)
    for step in ('publish','measure'):
        subprocess.run([sys.executable,'-B',ROOT/'scripts/first_letters/global_closeup_refine.py',step,
                        '--exe',exe,'--out',target,'--threads',str(threads)],check=True)
    check_export(solver,target,read(target/'joint_connectivity.json'),report['major'],threads)
    impact = joint_impact(source,target)
    save(target/'score/joint_impact.json',impact)
    result = qualify(impact)
    save(out/'readback.json',result)
    print('Full export',result,flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('campaign','out','exe','solver'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--through',choices=('plan','joint','sections'),default='plan')
    parser.add_argument('--repair-from',type=Path,
                        help='Use a completed sections run of this reservation to repair a lost donor bridge.')
    parser.add_argument('--require-preservation',action='store_true',
                        help='Fail after saving the full export if the donor or total area checks fail.')
    parser.add_argument('--threads',type=int,default=8)
    args = parser.parse_args()
    require(1<=args.threads<=128,'Invalid thread count')
    require(not args.require_preservation or args.through=='sections',
            'Preservation requires the whole-scroll ownership check')
    report = plan(args.campaign,args.out,args.exe,args.solver,args.repair_from)
    if args.through!='plan':
        result = export(args.campaign,args.out,args.exe,report,args.threads,args.through,args.solver)
        if args.require_preservation:
            require(result['preserves_donors'],'Reservation failed ' + ', '.join(result['failures']))


if __name__=='__main__':
    main()
