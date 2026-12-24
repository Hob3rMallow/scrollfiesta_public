"""Offline bidirectional repair of a measured chart joint.

Try moving a stranded fragment to the receiver instead of cutting a
load-bearing bridge out of it. Refit from the original source at the
existing join depth. The proposal alone grants no surface credit.
"""
import csv
import os
import shutil
import subprocess

import numpy as np

from global_closeup import read, require, save, sha
from global_closeup_chart_joints import LINKS, POSES, fingerprint
from global_closeup_chart_partition import COUNT, HEADER, MAGIC, PART, PATCH, POINT, sections, snapshot_header
from global_closeup_joint_graph import cell_keys, donor_grid, grid_edges
from global_closeup_selective import components, Mesh, records
from global_closeup_score import part_ids, placements


def stranded(previous, current, moved, threshold=250000):
    """Find newly small pieces with edges to the transferred material.

    Only propose whole charts confined to this one surviving component.
    Shared labels and pieces already small before transfer need a different
    ownership proof. An atlas offset or corner contact cannot be a bridge.
    """
    c,t,uv,h = previous
    tags,faces,xy,pitch = current
    require(h==pitch and c.min()>=0 and c.max()<len(moved) and tags.min()>=0,
            'Mismatched donor grid')
    comp,area = components(current)
    original,before = components(previous)
    _,i,j = np.intersect1d(cell_keys(uv,t,h),cell_keys(xy,faces,h),
                           assume_unique=True,return_indices=True)
    ids = np.full(len(t),-1,'<i4')
    ids[i] = comp[j]
    large = np.zeros(len(area),bool)
    large[comp[j[before[original[i]]>=threshold]]] = True
    missing = (ids<0) & moved[c[t]].any(1)
    a,b,_ = grid_edges(t,uv,h)
    touch = np.concatenate([ids[a[missing[b]]],ids[b[missing[a]]]])
    edges = np.bincount(touch[touch>=0],minlength=len(area))
    # Deduplicate chart-component incidences, including any selective
    # slots. Never use a temporary slot to look up an original chart.
    owner = tags[faces].ravel()
    stride = int(tags.max())+1
    pair = np.unique(np.repeat(comp.astype('i8'),3)*stride+owner)
    group,chart = np.divmod(pair,stride)
    count = np.bincount(chart)
    out = []
    for k in np.flatnonzero(large & (area<threshold) & (edges>=2)):
        charts = chart[group==k]
        if (count[charts]>1).any() or charts.max()>=len(moved) or moved[charts].any():
            continue
        out.append(dict(pixels=int(area[k]),edges=int(edges[k]),charts=charts.tolist()))
    return sorted(out,key=lambda entry:(-entry['pixels'],entry['charts']))


def rigid_group(left, right, rotation, span):
    """Least squares on seam midpoints and independently measured tangents."""
    n = len(left)
    require(n>=2 and len(right)==len(rotation)==len(span)==n and
            np.isfinite([left,right,rotation,span]).all() and np.allclose(abs(rotation),1.) and
            (span>0).all(), 'Invalid seam observations')
    # Uniform points across a seam have variance span**2/12.
    lever = np.minimum(36.,span/np.sqrt(12.))
    moment = np.sum((right-right.mean())*np.conj(left-left.mean())+rotation*lever**2)
    if abs(moment)<1.e-10:
        return None
    rot = moment/abs(moment)
    shift = right.mean()-rot*left.mean()
    gap = abs(rot*left+shift-right)
    angle = np.angle(rotation/rot)
    # Check each seam individually. Opposing errors must not average out.
    if gap.max()>4.5 or (abs(angle)*lever).max()>4.5:
        return None
    return rot,shift,gap,np.rad2deg(abs(angle))


def placement(patch, links, anchored, frames):
    """Fit one rigid pose for the entire fragment in its original donor frame."""
    charts = patch['charts']
    left,right,turns,span,anchors = [],[],[],[],set()
    for row in links:
        a,b = int(row['a']),int(row['b'])
        u,v = complex(row['ax'],row['ay']),complex(row['bx'],row['by'])
        angle = float(row['angle'])
        if a in anchored:
            a,b,u,v,angle = b,a,v,u,-angle
        if a not in charts or b not in anchored:
            continue
        q = anchored[b]
        base,local = frames[a]
        left.append(local+u*base)
        right.append(q['center']+v*q['rotation'])
        turns.append(q['rotation']*np.exp(-1j*angle)/base)
        span.append(float(row['span']))
        anchors.add(b)
    if len(anchors)<2:
        return None
    result = rigid_group(*map(np.asarray,(left,right,turns,span)))
    if result is None:
        return None
    rot,shift,errors,degrees = result
    poses = []
    for chart in charts:
        base,local = frames[chart]
        poses.append((chart,rot*base,rot*local+shift))
    return dict(patch,anchors=sorted(anchors),links=len(turns),max_error=float(errors.max()),
                max_angle_deg=float(degrees.max())),poses


def proposals(parent, current, joint, donors, pool, contacts, *, threshold=250000):
    """Screen against the original contact ledger and stationary receiver."""
    plan = read(joint/'plan.json')
    require(plan['inputs']==sha(parent/'inputs.json') and plan['contacts']==sha(contacts)
            and plan['partial_passes'] is None and read(joint/'verified.json')==fingerprint(joint),
            'Changed or partial joint evidence')
    originals = part_ids(parent)
    parts = part_ids(joint)
    moved = parts>=0
    require(np.array_equal(part_ids(current)[:len(parts)],np.where(moved,parts,originals)),
            'Wrong ownership reference')
    chosen = np.fromfile(joint/'selected.bin',POSES)
    # The pose alone no longer describes a previously warped rim. Only
    # unchanged rigid charts can be controls for another placement.
    warped = {c for r in plan.get('rejoined',[]) if 'deformation' in r for c in r['charts']}
    base = {int(p['chart']):p for p in chosen if p['chart'] not in warped}
    links = np.memmap(contacts,LINKS,'r')
    a,b = links['a'],links['b']
    require(min(a.min(),b.min())>=0 and max(a.max(),b.max())<len(parts), 'Bad seam endpoint')
    keep = (moved[a]!=moved[b]) & (links['rms']<=1.5) & (links['cosine']>=.94)
    keep &= (links['offset']<=.9) & (links['span']>=10.) & (links['samples']>=5)
    edges = links[keep]
    outside = np.where(moved[edges['a']],edges['b'],edges['a'])
    reg = np.fromfile(parent/'regions.i32','<i4')
    mesh = Mesh(pool,reg)
    frames = placements(parent,set(donors))
    with (parent/'active/placements.csv').open(newline='') as stream:
        depth = {int(r['region']):int(r['depth']) for r in csv.DictReader(stream)}
    possible = []
    for k in donors:
        pieces = stranded(donor_grid(parent,k),donor_grid(current,k),moved,threshold)
        for entry in pieces:
            ids = entry['charts']
            poses = {}
            for c in ids:
                owner = originals[c]
                if owner not in frames or frames[owner][0]!=k or depth[owner]>=plan['level']:
                    break
                _,_,area,band = mesh.chart(c)
                if area[band].sum()<.9*area.sum():
                    break
                _,origin,rot,shift = frames[owner]
                row = mesh.idx[mesh.ref[c]]
                center = (row['lo']+row['hi'])*.5
                poses[c] = complex(*rot[:,0]),complex(*((center-origin)@rot.T+shift))
            if len(poses)!=len(ids):
                continue
            result = placement(dict(entry,donor=k),edges[np.isin(outside,ids)],base,poses)
            if result is not None:
                possible.append(result)
        print(f'Donor {k} has {len(pieces)} isolated fragments and '
              f'{sum(e["donor"]==k for e,_ in possible)} seam fits',flush=True)
    return possible


def local_fit(joint, pool, out, exe, params, pose, step, level, threads, context=None):
    """Native fit of original charts plus their stationary seam neighbours."""
    chosen = np.fromfile(joint/'selected.bin',POSES)
    extras = np.array([(k,int(chosen['part'].max())+1+i,r,t) for i,(k,r,t) in enumerate(pose)],POSES)
    table = np.concatenate((chosen[np.isin(chosen['chart'],params['anchors'])],extras))
    require(len(table)==len(params['anchors'])+len(pose) and
            len(np.unique(table['chart']))==len(table) and 1<=level<=6,'Ambiguous local fit')
    out.mkdir()
    save(out/'hypothesis.json',params)
    table.tofile(out/'selected.bin')
    shutil.copyfile(joint/'regions.i32',out/'regions.i32')
    with (out/'fit.log').open('xb') as log:
        subprocess.run([exe,'chart-refit',pool,out,str(level),str(step),context or '-'],
                       env=dict(os.environ,OMP_NUM_THREADS=str(threads),VESUVIUS_CLOSEUP_CUDA_FIT='0'),
                       stdout=log,stderr=log,check=True)
    return table


def sample_indices(uv):
    return uv[:,1].astype('i8')*65536+uv[:,0]


def local_record(folder):
    with (folder/'active/sections.bin').open('rb') as f:
        n,p,c,t = snapshot_header(f)
        require(n==1 and p==c, 'Expected one local fit')
        (header,points,_,parts), = sections(f,n)
    return np.frombuffer(header,PATCH)[0],np.frombuffer(points,POINT),np.frombuffer(parts,PART)


def align(receiver, local, charts, *, bridge=None):
    """Embed only new measured samples in the fixed receiver grid.

    Match fitted components by shared, coincident original observations.
    Interpolated samples never vote. Existing data, including validated
    seam samples, are immutable. Reject disagreement on occupied cells.
    """
    h,grid = receiver
    q,v,_ = local
    step = int(h['step'])
    offset = (np.array([q['x'],q['y']])-[h['x'],h['y']])/step
    require(q['step']==step and np.array_equal(offset,np.round(offset)), 'Misaligned local grid')
    uv = v['uv'].astype('i4')+offset.astype('i4')
    valid = (uv>=0).all(1) & (uv<[h['w'],h['h']]).all(1)
    incoming = np.isin(v['chart'],charts)
    require(((v['component'][incoming]>>28)==0).all(),'Unmeasured local sample')
    if not valid[incoming].all():
        return None,'outside_receiver'
    coord = sample_indices(grid['uv'])
    pos = sample_indices(uv)
    j = np.minimum(np.searchsorted(coord,pos),len(grid)-1)
    hit = valid & (coord[j]==pos) & (grid['chart'][j]>=0)
    distances = np.linalg.norm(grid['xyz'][j]-v['xyz'],axis=1)
    cos = (grid['normal'][j]*v['normal']).sum(1)
    fixed = hit & (grid['chart'][j]==v['chart']) & (v['component']>>28==0)
    fixed &= (grid['component'][j]>>28==0) & (distances<=1.5) & (cos>=.94)
    overlap = incoming & hit
    if np.any(overlap & ((distances>3.)|(cos<.94))):
        return None,'occupied_cell'
    live = incoming & ~hit
    if not np.array_equal(np.unique(v['chart'][live]),sorted(charts)):
        return None,'hidden_chart'
    result = v[live].copy()
    result['uv'] = uv[live]
    for source in np.unique(result['component']):
        same = fixed & (v['component']==source)
        groups,votes = np.unique(grid['component'][j[same]],return_counts=True)
        if not len(groups) or len(np.unique(v['chart'][same]))<2:
            return None,'ambiguous_component'
        if len(groups)>1:
            if bridge is None or len(groups)!=2 or votes.min()<4 or bridge:
                return None,'ambiguous_component'
            bridge.extend(groups.tolist())
        result['component'][v['component'][live]==source] = groups[0]
    return result,'matched'


def prepare_additions(receiver, fits):
    """Replace the local anchor frame with the original receiver placement."""
    h = np.frombuffer(receiver[0],PATCH)[0]
    v = np.frombuffer(receiver[1],POINT)
    added = []
    rejected = {}
    busy = set()
    for folder in fits:
        report = read(folder/'hypothesis.json')
        charts = report['charts']
        record = local_record(folder)
        samples,reason = align((h,v),record,charts)
        if samples is None:
            rejected[folder.name] = reason
            continue
        keys = sample_indices(samples['uv'])
        if not busy.isdisjoint(keys):
            rejected[folder.name] = 'competing_additions'
            continue
        busy.update(keys)
        new = np.fromfile(folder/'selected.bin',POSES)
        indices = np.flatnonzero(np.isin(new['chart'],charts))
        parts = record[2][indices].copy()
        require(len(indices)==len(charts) and np.array_equal(new['part'][indices],parts['original']['id']),
                'Different local source chart')
        parts['pose'][:,2] += record[0]['x']-h['x']
        parts['pose'][:,3] += record[0]['y']-h['y']
        with (folder/'active/placements.csv').open(newline='') as f:
            rows = list(csv.DictReader(f))
        with (folder/'chart_stretch.csv').open(newline='') as f:
            metrics = list(csv.DictReader(f))
        for idx,part in zip(indices,parts):
            c = int(new['chart'][idx])
            placed = samples[samples['chart']==c]
            part['original']['data'] = len(placed)
            require(int(metrics[idx]['chart'])==c and float(metrics[idx]['ratio'])>=.9
                    and int(rows[idx]['region'])==new['part'][idx], 'Invalid chart after refit')
            added.append((report['donor'],new[idx].copy(),part,placed,rows[idx],metrics[idx]))
    return added,rejected


def extend(record, additions):
    """Append the new parts. Only empty halo cells may be superseded."""
    head,nodes,_,blob = record
    h = np.frombuffer(head,PATCH)[0].copy()
    parts = np.frombuffer(blob,PART)
    grid = np.frombuffer(nodes,POINT)
    points = np.concatenate([x[3] for x in additions])
    superseded = np.isin(sample_indices(grid['uv']),sample_indices(points['uv']))
    require((grid['chart'][superseded]<0).all(), 'Would replace a receiver point')
    keep = grid[~superseded]
    result = np.concatenate((keep,points))
    pos = sample_indices(result['uv'])
    order = np.argsort(pos)
    require((np.diff(pos[order])>0).all(), 'Competing grid claims')
    new = np.array([x[2] for x in additions],PART)
    merged = np.concatenate((parts,new))
    h['data'] += len(points)
    h['fill'] -= int(superseded.sum())
    for field in ('faces','area','charts'):
        h[field] = merged['original'][field].sum()
    h['gated'] += int(new['original']['gated'].sum())
    return h.tobytes(),result[order].tobytes(),COUNT.pack(len(merged)),merged.tobytes()


def assign(additions, owners, last):
    """Allocate stable chart parts and return the corresponding original debits."""
    moved = np.zeros(len(owners),bool)
    changes = {}
    for part_id,(donor,pose,part,samples,row,metric) in enumerate(additions,last+1):
        c = int(pose['chart'])
        require(0<=c<len(owners) and not moved[c] and owners[c]>=0 and part_id<2**28,
                'Duplicate or invalid new part')
        moved[c] = True
        pose['part'] = part_id
        part['original']['id'] = part_id
        debit = changes.setdefault(donor,{}).setdefault(int(owners[c]),[0,0,0.])
        debit[0] += 1
        debit[1] += int(metric['faces'])
        debit[2] += float(metric['area'])
    return moved,changes


def window_partition(base, dest, section, additions, last, *, bridges=()):
    """Replay both sides through native ownership before building a full snapshot."""
    from global_closeup_chart_partition import remainder
    before = part_ids(base)
    moved,changes = assign(additions,before,last)
    require(additions and section not in changes, 'No supported returns')
    after = before.copy()
    for _,pose,*_ in additions:
        after[pose['chart']] = pose['part']
    stage = dest/'active'
    stage.mkdir(parents=True)
    total = [0,0,0]
    seen = set()
    with (base/'active/sections.bin').open('rb') as f,(stage/'sections.bin').open('xb') as out:
        n,p,c,t = snapshot_header(f)
        out.write(HEADER.pack(MAGIC,n,p+len(additions),c,t))
        for record in sections(f,n):
            h = np.frombuffer(record[0],PATCH)[0]
            k = int(h['id'])
            if k==section:
                record = extend(relabeled(record,bridges),additions)
                seen.add(k)
            elif k in changes:
                parts = np.frombuffer(record[3],PART)
                rest = remainder(h,record[1],parts.copy(),changes[k],moved,before)
                require(rest is not None and len(rest[2])==len(parts), 'Would retire a source part')
                q,v,parts = rest
                record = q.tobytes(),v.tobytes(),COUNT.pack(len(parts)),parts.tobytes()
                seen.add(k)
            h = np.frombuffer(record[0],PATCH)[0]
            total[0] += COUNT.unpack(record[2])[0]
            total[1] += int(h['charts'])
            total[2] += int(h['faces'])
            for block in record:
                out.write(block)
    require(seen==set(changes)|{section} and total==[p+len(additions),c,t],
            'Inconsistent reverse ownership')
    after.tofile(stage/'parts.i32')
    shutil.copyfile(base/'regions.i32',dest/'regions.i32')
    if (base/'returned.u8').is_file():
        shutil.copyfile(base/'returned.u8',dest/'returned.u8')


def shifted_fits(source, receiver, joint, pool, dest, exe, threads, shifts):
    """Test a bounded change of grid phase against the same measured seams.

    A common translation cannot change the piece shape or its rotation.
    Bound every moved contact by the original worst error plus the step.
    Refuse a displacement beyond half a grid cell or two voxels.
    """
    info = read(source/'hypothesis.json')
    table = np.fromfile(source/'selected.bin',POSES)
    pose = [(int(t['chart']),t['rotation'],t['center']) for t in table
            if t['chart'] in info['charts']]
    pitch = int(receiver['step'])
    level = read(joint/'plan.json')['level']
    for du,dv in shifts:
        delta = complex(du,dv)
        if delta==0:
            yield source
        elif abs(delta)<=min(2.,pitch/2) and info['max_error']+abs(delta)<=4.5:
            path = dest/f'{du}_{dv}'/source.name
            path.parent.mkdir(exist_ok=True,parents=True)
            moved = [(c,r,z+delta) for c,r,z in pose]
            hypothesis = dict(info,shift=[du,dv],max_error_bound=info['max_error']+abs(delta))
            local_fit(joint,pool,path,exe,hypothesis,moved,pitch,level,threads)
            yield path


def measure(folder,exe,section,seed,gap,threads):
    from global_closeup_chart_joints import connected_report
    for args in (['publish',folder,str(threads)],
                 ['measure-joint',folder,str(gap),'250000',str(threads),str(section)]):
        with (folder/(args[0]+'.log')).open('xb') as log:
            subprocess.run([exe,*args],stdout=log,stderr=log,check=True)
    return connected_report(folder,section,seed)


def receiver_only(base, dest, record, additions, last, *, source=None):
    """Small native export for rejecting disconnected poses early."""
    owners = part_ids(base)
    if additions:
        assign(additions,part_ids(source) if source is not None else owners,last)
        record = extend(record,additions)
        for _,p,*_ in additions:
            owners[p['chart']] = p['part']
    h = np.frombuffer(record[0],PATCH)[0]
    parts = np.frombuffer(record[3],PART)
    owners[~np.isin(owners,parts['original']['id'])] = -1
    require(np.count_nonzero(owners>=0)==h['charts'],'Inconsistent receiving chart ledger')
    stage = dest/'active'
    stage.mkdir(parents=True)
    with (stage/'sections.bin').open('xb') as w:
        w.write(HEADER.pack(MAGIC,1,len(parts),int(h['charts']),int(h['faces'])))
        for block in record:
            w.write(block)
    owners.tofile(stage/'parts.i32')
    shutil.copyfile(base/'regions.i32',dest/'regions.i32')


def received(folder, section, groups, report):
    """Measure each addition by ablation. Two large halves are still a break."""
    from global_closeup_joint_graph import compress
    c,t,uv,pitch = donor_grid(folder,section)
    main = np.fromfile(folder/'joint_components.i32','<i4')==report['component']
    require(len(main)==len(t) and int(main.sum())==report['connected_faces'], 'Wrong component data')
    mask = np.memmap(folder/'result/global_surface_support.u8','u1','r')
    with (folder/'result/sections.csv').open(newline='') as fp:
        row, = [r for r in csv.DictReader(fp) if int(r['region'])==section]
    measured = mask[int(row['v_begin']):int(row['v_end'])]==0
    on_seed = np.zeros(len(c),bool)
    on_seed[t[main]] = True
    n = len(part_ids(folder))
    connected = np.bincount(c[on_seed & measured],minlength=n)
    total = np.bincount(c,minlength=n)
    if any('deformation' in g for g in groups):
        clean = c[t[main & measured[t].all(1)]]
        mixed = clean[(clean[:,1:]!=clean[:,:1]).any(1)]
    labels = np.zeros(n,'<i4')
    for i,group in enumerate(groups,1):
        labels[group['charts']] = i
    graph = compress(labels[c],t,uv,pitch).compact()
    full = graph.measure()
    keep = np.ones(len(groups)+1,bool)
    result = []
    for i,group in enumerate(groups,1):
        ids = group['charts']
        keep[i] = False
        remaining = graph.measure(keep)
        keep[i] = True
        on = int(connected[ids].sum())
        count = int(total[ids].sum())
        accepted = bool((connected[ids]>0).all() and 100*on>=99*count)
        if 'deformation' in group:
            # Both seams must survive actual triangulation. Merely sharing
            # a grid component with an anchor is insufficient.
            shared = mixed[np.isin(mixed,ids).any(1)]
            anchors = {e[1] for e in group['deformation']['seams']}
            votes = {str(k):int((shared==k).any(1).sum()) for k in sorted(anchors)}
            accepted = accepted and on==count and sum(v>=2 for v in votes.values())>=2
            group = dict(group,anchor_faces=votes)
        result.append(dict(group,measured_on_seed=on,vertices=count,attached=accepted,
                           received=full[0]-remaining[0],small=full[1]-remaining[1],
                           balance=full[0]-remaining[0]-group['pixels']))
    return result


def extend_joint(previous, dest, section, fits, original, *, bridges=()):
    """Make the complete, pre-selective joint against the same original fit.

    Existing pose IDs, source transforms, seam anchors and measured points
    are immutable. Reindex seam endpoints by grid location after insertion.
    """
    require(read(previous/'verified.json')==fingerprint(previous),'Receiver changed after qualification')
    plan = read(previous/'plan.json')
    require(plan['partial_passes'] is None and plan['ledger'] and plan['inputs']==sha(original/'inputs.json'),
            'Partial or different joint')
    record = relabeled(next(records(previous,[section]))[1],bridges)
    additions,rejected = prepare_additions(record,fits)
    require(additions and not rejected, 'Unverified or conflicting placement')
    old = part_ids(original)
    owners = part_ids(previous)
    moved,_ = assign(additions,old,int(owners.max()))
    require((owners[moved]<0).all(),'An incoming chart already belongs to the joint')
    prior = np.fromfile(previous/'selected.bin',POSES)
    table = np.concatenate((prior,np.array([t[1] for t in additions],POSES)))
    table = table[np.argsort(table['chart'])]
    require(table[0]['part']==section,'A reverse transfer must preserve the receiver root')
    for _,pose,part,_,_,_ in additions:
        owners[pose['chart']] = pose['part']
        require(part['depth']==plan['level'],'A repair cannot advance the growth depth')
    head,nodes,count,blob = extend(record,additions)
    h = np.frombuffer(head,PATCH)[0]
    require(h['charts']==len(table),'Invalid chart count')
    stage = dest/'active'
    stage.mkdir(parents=True)
    with (stage/'sections.bin').open('xb') as f:
        f.write(HEADER.pack(MAGIC,1,len(table),len(table),int(h['faces'])))
        for item in (head,nodes,count,blob):
            f.write(item)
    owners.tofile(stage/'parts.i32')
    table.tofile(dest/'selected.bin')
    for name in ('regions.i32','rejected.csv'):
        shutil.copyfile(previous/name,dest/name)
    with (previous/'active/placements.csv').open(newline='') as src,(stage/'placements.csv').open('x',newline='') as dst:
        reader = csv.DictReader(src)
        writer = csv.DictWriter(dst,reader.fieldnames)
        writer.writeheader()
        for row in reader:
            writer.writerow(dict(row,members=len(table)))
        for _,pose,part,_,row,_ in additions:
            writer.writerow(dict(row,region=int(pose['part']),section=section,members=len(table),
                                 tx=float(part['pose'][2]),ty=float(part['pose'][3])))
    with (previous/'chart_stretch.csv').open(newline='') as src,(dest/'chart_stretch.csv').open('x',newline='') as dst:
        reader = csv.DictReader(src)
        metrics = {int(r['chart']):r for r in reader}
        for *_,row in additions:
            metrics[int(row['chart'])] = row
        writer = csv.DictWriter(dst,reader.fieldnames)
        writer.writeheader()
        writer.writerows(metrics[c] for c in table['chart'])
    first = sample_indices(np.frombuffer(record[1],POINT)['uv'])
    final = sample_indices(np.frombuffer(nodes,POINT)['uv'])
    remap = np.searchsorted(final,first)
    require(np.array_equal(final[remap],first), 'A previous grid position disappeared')
    with (previous/'seams.csv').open(newline='') as src,(dest/'seams.csv').open('x',newline='') as dst:
        reader = csv.DictReader(src)
        writer = csv.DictWriter(dst,reader.fieldnames)
        writer.writeheader()
        for row in reader:
            writer.writerow(dict(row,**{k:int(remap[int(row[k])]) for k in ('node','left','right')}))
    regions = np.fromfile(dest/'regions.i32','<i4')
    plan.update(charts=len(table),regions=len(np.unique(regions[table['chart']])),
                selected=sha(dest/'selected.bin'),repair_of=sha(previous/'verified.json'),
                rejoined=plan.get('rejoined',[])+[read(path/'hypothesis.json') for path in fits])
    save(dest/'plan.json',plan)
    return plan


def outcome(before, after, donors, section):
    """When moving material forward, compare the remaining *useful* donor area."""
    require(before.keys()==after.keys(), 'Changed set of sections')
    changes = {k:tuple(b-a for a,b in zip(before[k],after[k])) for k in before if before[k]!=after[k]}
    affected = set(donors)|{section}
    def loss(d):
        total,small,_ = d
        return small>0 or total-small<0
    area = sum(x[0] for x in changes.values())
    small = sum(x[1] for x in changes.values())
    failed = sorted(k for k in donors if k not in changes or changes[k][1]>=0
                    or changes[k][2]>0 or loss(changes[k]))
    other = sorted(k for k,v in changes.items() if k not in affected and loss(v))
    return dict(delta=changes,donor_regressions=failed,other_regressions=other,coverage=area,
                undersized=small,useful=area-small,passes=bool(not failed and not other and
                area>=0 and small<0 and section in changes and not loss(changes[section])))


def full_snapshot(parent, previous, selective, joint, stage, dest, pool, reservation):
    """Replay the whole transfer and any prior face masks. Never cut an alias."""
    from global_closeup_chart_partition import transfer
    from global_closeup_selective import partition, prepare, readback
    from global_closeup_selective_trial import full_metadata
    old = part_ids(parent)
    regions = np.fromfile(parent/'regions.i32','<i4')
    metadata = read(selective/'inputs.json')
    mesh = Mesh(pool,regions)
    receipt = readback(selective,metadata['selective_cut']['hashes'],mesh,old,part_ids(previous),regions)
    masks = {}
    raw = np.fromfile(selective/'returned.u8','u1')
    for e in receipt['edits']:
        c = e['chart']
        masks[c],raw = raw[:e['faces']].astype(bool),raw[e['faces']:]
    info = transfer(parent,joint,stage)
    section = info['section']
    donors = {e['donor'] for e in receipt['edits']}
    active = part_ids(stage)
    frames = placements(stage,donors|{section})
    plan = prepare(mesh,masks,old,active,frames,section)
    hashes = partition(stage,dest,joint,dict(records(parent,donors)),frames,plan,section,regions)
    current = readback(dest,hashes,mesh,old,active,regions)
    require(current==receipt and hashes['returned.u8']==sha(selective/'returned.u8'),
            'Previous selective cuts changed')
    full_metadata(parent,stage,dest,read(stage/'inputs.json'),hashes,len(plan),reservation)
    save(dest/'cut_inputs.json',dict(parent=str(parent),prior=str(stage),base=str(stage),window=False,
                                     reservation=sha(reservation),hashes=hashes))
    return info


def relabeled(record, bridges):
    """For an isolated trial only, allow a new patch to span two components.

    No existing edge or face can appear solely because of a changed label.
    The two components must have no adjacent data cells, even diagonally.
    """
    if not bridges:
        return record
    head,nodes,count,parts = record
    points = np.frombuffer(nodes,POINT).copy()
    valid = points['chart']>=0
    labels = points['component'] & 0x0fffffff
    touched = set()
    for group in bridges:
        a,b = group['components']
        require(a!=b and not touched.intersection((a,b)),'Ambiguous component chain')
        touched.update((a,b))
        x = sample_indices(points['uv'][valid & (labels==a)])
        y = sample_indices(points['uv'][valid & (labels==b)])
        require(len(x) and len(y),'Empty component')
        if len(x)>len(y):
            x,y = y,x
        for offset in (1,-1,65536,-65536,65535,-65535,65537,-65537):
            require(not np.isin(x+offset,y).any(),'Would add faces between existing charts')
        points['component'][labels==b] -= b-a
    return head,points.tobytes(),count,parts


def bridge_trial(record, folders):
    """Retry a disconnected fit only where multiple controls support each side."""
    h = np.frombuffer(record[0],PATCH)[0]
    grid = np.frombuffer(record[1],POINT)
    links = []
    for path in folders:
        charts = read(path/'hypothesis.json')['charts']
        bridge = []
        points,_ = align((h,grid),local_record(path),charts,bridge=bridge)
        if points is not None and bridge:
            links.append(dict(charts=charts,components=bridge))
    trial = relabeled(record,links)
    additions,excluded = prepare_additions(trial,folders)
    require(not excluded,'A component bridge lost its supporting chart')
    return trial,additions,links


def verify_bridges(original, folder, report, bridges):
    """Require measured seed faces on both sides of every proposed bridge."""
    if not bridges:
        return []
    section = report['section']
    ch,faces,uv,h = donor_grid(folder,section)
    with (folder/'result/sections.csv').open(newline='') as f:
        row, = [r for r in csv.DictReader(f) if int(r['region'])==section]
    data = np.memmap(folder/'result/global_surface_support.u8','u1','r')[int(row['v_begin']):int(row['v_end'])]
    components = np.fromfile(folder/'joint_components.i32','<i4')
    require(len(data)==len(ch) and len(components)==len(faces) and np.all(uv%h==0),
            'Incomplete bridge evidence')
    main = faces[components==report['component']]
    clean = main[(data[main]==0).all(1)]
    points = np.frombuffer(original[1],POINT)
    grid = sample_indices(points['uv'])
    loc = sample_indices((uv/h).astype('i4'))
    idx = np.minimum(np.searchsorted(grid,loc),len(grid)-1)
    prior = np.where((grid[idx]==loc)&(points['chart'][idx]==ch),points['component'][idx],-1)
    results = []
    for link in bridges:
        new = np.isin(ch,link['charts'])
        shared = clean[new[clean].any(1)]
        votes = [int((prior[shared]==k).any(1).sum()) for k in link['components']]
        require(min(votes)>=2, 'Missing measured faces on a side of the bridge')
        results.append(dict(link,measured=votes))
    return results


def check_incoming(folder, section, charts, mesh):
    """Verify new labels against the original source in both coordinate frames."""
    from global_closeup_selective import nearest_faces, original_uv, surface_distance
    from global_closeup_extract import header
    from global_closeup_deform import material_maps
    maps = material_maps(folder,mesh)
    frames = placements(folder,{section})
    owners = part_ids(folder)
    with (folder/'result/sections.csv').open(newline='') as f:
        row, = [r for r in csv.DictReader(f) if int(r['region'])==section]
    path = folder/'result/global_surface.vmesh'
    n,_ = header(path)
    v,w = int(row['v_begin']),int(row['v_end'])
    xyz = np.memmap(path,'<f4','r',64,(n,3))[v:w]
    labels,_,uv,h = donor_grid(folder,section)
    result = {}
    for c in charts:
        first,t,area,good = mesh.chart(c)
        if owners[c] in maps:
            original,warped = maps[owners[c]]
            require(np.array_equal(original,t), 'Wrong material for transferred chart')
            t = warped
        ids = np.flatnonzero(labels==c)
        q = original_uv(frames[owners[c]],uv[ids])
        chosen = nearest_faces(t,q,h)
        require(len(ids) and (chosen>=0).all() and area[good].sum()>=.90*area.sum(),
                'Missing sample or invalid source UV')
        distance = surface_distance(mesh.xyz[mesh.faces[first+chosen]],xyz[ids])
        require(distance.max()<=h, 'Transferred sample too far from measured material')
        result[c] = dict(area_band=float(area[good].sum()/area.sum()),vertices=len(ids),
                         max_gap=float(distance.max()),mean_gap=float(distance.mean()))
    return result
