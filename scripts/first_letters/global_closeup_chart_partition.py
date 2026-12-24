"""Transfer a joint section into the Global partition exactly once.

Chart IDs and source coordinates remain anchored in the original assembly.
Unrelated sections pass through byte for byte. Only owners that donated a
chart lose samples, and every chart and every original face is accounted for.
"""
import csv
from pathlib import Path
import shutil
import struct

import numpy as np

from global_closeup import read, require, save, sha, storage, verify
from global_closeup_chart_joints import POSES, check_connected, fingerprint

HEADER = struct.Struct('<8sIIQQ')
COUNT = struct.Struct('<I')
PATCH = np.dtype([('id','<i4'),('charts','<u4'),('faces','<u4'),('gated','<u4'),('obs','<u8'),
                  ('x','<f8'),('y','<f8'),('area','<f8'),('data','<u4'),('fill','<u4'),
                  ('w','<u4'),('h','<u4'),('tray','<u4'),('step','<u4')])
POINT = np.dtype([('xyz','<f4',3),('normal','<f4',3),('chart','<i4'),('component','<i4'),('uv','<u2',2)])
PART = np.dtype([('original',PATCH),('source','<i4'),('depth','<i4'),('pose','<f8',4)])
MAGIC = b'GCSECT2\0'


def snapshot_header(stream):
    magic, sections, parts, charts, faces = HEADER.unpack(stream.read(HEADER.size))
    require(magic == MAGIC and 0 < sections <= parts <= charts, 'Invalid section snapshot')
    return sections, parts, charts, faces


def block(stream, length):
    data = stream.read(length)
    require(len(data) == length, 'Incomplete section')
    return data


def sections(stream, count):
    for _ in range(count):
        head = block(stream,PATCH.itemsize)
        info = np.frombuffer(head,PATCH)[0]
        n = int(info['data']) + int(info['fill'])
        require(1 <= info['step'] <= 4 and n <= int(info['w'])*int(info['h']), 'Invalid section grid')
        nodes = block(stream,n*POINT.itemsize)
        size = block(stream,COUNT.size)
        k, = COUNT.unpack(size)
        require(0 < k <= info['charts'], 'Invalid section members')
        parts = block(stream,k*PART.itemsize)
        yield head,nodes,size,parts
    require(not stream.read(1), 'Trailing section records')


def move_counts(selected, owners, joint):
    """Group source face and area debits by old part, including empty-grid charts."""
    with (joint/'chart_stretch.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == len(selected), 'Missing chart stretch receipts')
    changes = {}
    for entry,row in zip(selected,rows):
        k = int(entry['chart'])
        require(k == int(row['chart']) and float(row['ratio']) >= .90 and float(row['area']) > 0,
                'Unqualified source chart')
        old = int(owners[k])
        require(old >= 0, 'Moving an unassigned chart')
        a = changes.setdefault(old, [0,0,0.])
        a[0] += 1
        a[1] += int(row['faces'])
        a[2] += float(row['area'])
    return changes


def remainder(header, nodes, parts, changes, fresh, original, keep=None):
    """Cut at chart boundaries. Keep surviving grid coordinates exactly."""
    live = []
    for part in parts:
        p = part['original']
        key = int(p['id'])
        if key in changes:
            charts, faces, area = changes[key]
            require(charts <= p['charts'] and faces <= p['faces'], 'Source debit exceeds part')
            if charts == p['charts']:
                require(faces == p['faces'], 'Whole part face count mismatch')
                continue
            p['charts'] -= charts
            p['faces'] -= faces
            p['area'] = max(0.,p['area']-area)
        live.append(part)
    if not live:
        return None
    members = np.array(live,dtype=PART)
    points = np.frombuffer(nodes,POINT)
    marked = points['chart']
    valid = marked >= 0
    if keep is None:
        keep = np.ones(len(points),bool)
    keep[valid] &= ~fresh[marked[valid]]
    points = points[keep]
    label = points['chart']
    assigned = label[label>=0]
    ids, times = np.unique(original[assigned],return_counts=True)
    receipts = dict(zip(ids,times))
    q = members['original']
    require(set(receipts).issubset(set(q['id'])), 'A point crossed a source boundary')
    q['data'] = [receipts.get(i,0) for i in q['id']]
    p = header.copy()
    p['id'] = q['id'][0]
    p['faces'] = q['faces'].sum()
    p['charts'] = q['charts'].sum()
    p['area'] = q['area'].sum()
    p['data'],p['fill'] = len(assigned),len(points)-len(assigned)
    return p,points,members


def retain_connected(source, candidate, dest, *, transfer_charts=None):
    """Move only charts represented on the shared-edge component containing the seed.

    Never discard the old data for an island to make a join look cleaner.
    A chart which also covers a few disconnected triangles is indivisible.
    Keep that chart whole and measure the remaining islands again.
    """
    report = read(candidate/'joint_connectivity.json')
    check_connected(report)
    plan = read(candidate/'plan.json')
    active = candidate/'active'
    selected = np.fromfile(candidate/'selected.bin',POSES)
    owners = np.fromfile(active/'parts.i32','<i4')
    surface = candidate/'result'
    sizes = read(surface/'summary.json')
    n,m = sizes['vertices'],sizes['faces']
    roots = np.fromfile(candidate/'joint_components.i32','<i4')
    ids = np.memmap(surface/'global_surface_chart.i32','<i4','r')
    faces = np.memmap(surface/'global_surface.vmesh','<i4','r',64+28*n,(m,3))
    require(len(roots)==m and len(ids)==n and np.array_equal(selected['chart'],np.flatnonzero(owners>=0)),
            'Expected a verified single section')
    connected = np.zeros(len(owners),bool)
    for i in range(0,m,500000):
        local = faces[i:i+500000][roots[i:i+500000]==report['component']]
        connected[ids[local]] = True
    keep = connected[selected['chart']]
    require(int(keep.sum())==report['connected_source_charts'], 'Missing connected chart')
    if transfer_charts is not None:
        # A donor may need some of the connected charts as bridges. Apply
        # the reservation before checking seam endpoints and renumbering.
        wanted = np.asarray(transfer_charts)
        require(wanted.ndim==1 and len(wanted)>1 and wanted.dtype.kind in 'iu' and
                (wanted[1:]>wanted[:-1]).all() and wanted[0]>=0 and wanted[-1]<len(connected)
                and connected[wanted].all(), 'Invalid connected transfer subset')
        connected[:] = False
        connected[wanted] = True
        keep = connected[selected['chart']]
        require(int(keep.sum())==len(wanted), 'Requested a chart outside the original joint')
        plan['reserved_from'] = sha(candidate/'verified.json')
        plan['reserved_charts'] = int((~keep).sum())
    removed = np.zeros_like(connected)
    removed[selected['chart'][~keep]] = True
    accepted = selected[keep]
    original = np.fromfile(source/'active/parts.i32','<i4')
    with (source/'active/placements.csv').open(newline='') as file:
        depths = {int(row['region']): int(row['depth']) for row in csv.DictReader(file)}
    level = 1+max(depths[k] for k in original[accepted['chart']])
    require(1<=level<=plan['level'], 'Inconsistent joint depth')
    changes = {int(k):[1,0,0.] for k in selected['part'][~keep]}
    with (candidate/'chart_stretch.csv').open(newline='') as f, (dest/'chart_stretch.csv').open('x',newline='') as out:
        rows = csv.DictReader(f)
        writer = csv.DictWriter(out,rows.fieldnames)
        writer.writeheader()
        for row in rows:
            k = int(row['chart'])
            if removed[k]:
                changes[int(owners[k])][1] = int(row['faces'])
            else:
                writer.writerow(row)
    target = dest/'active'
    target.mkdir()
    with (active/'sections.bin').open('rb') as stream:
        count,parts,charts,_ = snapshot_header(stream)
        require(count==1 and parts==charts==len(selected), 'Inconsistent joint partition')
        (head,nodes,_,blob), = sections(stream,1)
        grid = np.frombuffer(nodes,POINT)
        permitted = np.ones(len(grid),bool)
        with (candidate/'seams.csv').open(newline='') as f:
            table = csv.DictReader(f)
            seams = list(table)
        # A bridge can only move if both measured endpoints move too.
        for row in seams:
            if int(row['anchored']):
                a,b = (int(row[name]) for name in ('left','right'))
                x,y = int(grid['chart'][a]),int(grid['chart'][b])
                require(x>=0 and y>=0 and x!=y,'Missing measured seam anchor')
                permitted[int(row['node'])] = connected[x] and connected[y]
        remaining = remainder(np.frombuffer(head,PATCH)[0],nodes,np.frombuffer(blob,PART).copy(),
                              changes,removed,owners,permitted)
    require(remaining is not None,'No supported joint charts')
    info,points,members = remaining
    members['depth'] = level
    require(np.array_equal(accepted['part'],members['original']['id']), 'Disconnected member mismatch')
    with (target/'sections.bin').open('xb') as stream:
        stream.write(HEADER.pack(MAGIC,1,len(members),len(accepted),int(info['faces'])))
        stream.write(info.tobytes())
        points.tofile(stream)
        stream.write(COUNT.pack(len(members)))
        members.tofile(stream)
    with (active/'placements.csv').open(newline='') as f, (target/'placements.csv').open('x',newline='') as out:
        rows = csv.DictReader(f)
        writer = csv.DictWriter(out,rows.fieldnames)
        writer.writeheader()
        for row in rows:
            if int(row['region']) not in changes:
                writer.writerow(dict(row,section=int(info['id']),members=len(members),depth=level))
    owners[removed] = -1
    owners.tofile(target/'parts.i32')
    accepted.tofile(dest/'selected.bin')
    np.flatnonzero(removed).astype('<i4').tofile(dest/'left_in_parent.i32')
    remap = np.cumsum(permitted)-1
    with (dest/'seams.csv').open('x',newline='') as out:
        writer = csv.DictWriter(out,table.fieldnames)
        writer.writeheader()
        for row in seams:
            indices = {k:int(row[k]) for k in ('node','left','right')}
            if all(permitted[j] for j in indices.values()):
                writer.writerow(dict(row,**{k:int(remap[j]) for k,j in indices.items()}))
    for name in ('regions.i32','rejected.csv'):
        shutil.copyfile(candidate/name,dest/name)
    plan.update(charts=len(accepted),selected=sha(dest/'selected.bin'),level=level,
                regions=len(np.unique(np.fromfile(dest/'regions.i32','<i4')[accepted['chart']])),
                proposed_charts=len(selected), left_in_parent=len(changes), raw_share=report['share'])
    save(dest/'plan.json',plan)
    return int(info['id'])


def transfer(source, joint, dest):
    """Stream one new complete pre-rim snapshot for Global publish and measure."""
    plan = read(joint/'plan.json')
    require(plan['partial_passes'] is None and plan['ledger'], 'Cannot transfer a partial proposal')
    require(read(joint/'verified.json')==fingerprint(joint), 'Joint changed after ownership readback')
    check_connected(read(joint/'joint_connectivity.json'))
    return _snapshot(source, joint, dest)


def _snapshot(source, joint, dest):
    info = read(source/'inputs.json')
    plan = read(joint/'plan.json')
    require(plan['inputs'] == sha(source/'inputs.json') and Path(plan['source']).samefile(source)
            and plan['selected'] == sha(joint/'selected.bin'),
            'Need a finished proposal against this source')
    before, add = source/'active',joint/'active'
    required = {f'{kind}_{name}':folder/name for kind,folder in [('parent',before),('joint',add)]
                for name in ('parts.i32','placements.csv','sections.bin')}
    required.update(joint_plan=joint/'plan.json',joint_selection=joint/'selected.bin',
                    joint_metrics=joint/'chart_stretch.csv')
    physical = verify(required, dest)
    selected = np.fromfile(joint/'selected.bin',POSES)
    require(0 < len(selected) == plan['charts'] and 1 <= plan['level'] <= 6, 'Invalid joint level')
    old = np.fromfile(before/'parts.i32','<i4')
    plus = np.fromfile(add/'parts.i32','<i4')
    reg = np.fromfile(source/'regions.i32','<i4')
    require(np.array_equal(reg<0,old<0) and old.shape == plus.shape, 'Old ownership incomplete')
    fresh = plus>=0
    require(np.array_equal(selected['chart'],np.flatnonzero(fresh)) and
            np.array_equal(plus[fresh],selected['part']) and plus[fresh].min() > old.max()
            and len(np.unique(plus[fresh])) == len(selected), 'Ambiguous new ownership')
    changes = move_counts(selected,old,joint)
    labels = np.where(fresh,plus,old)
    with (before/'placements.csv').open(newline='') as f:
        rd = csv.DictReader(f)
        fields = rd.fieldnames
        rows = {int(row['region']):row for row in rd}
    require(plan['level'] == 1+max(int(rows[k]['depth']) for k in changes), 'Depth mismatch')
    touched = {int(rows[k]['section']) for k in changes}
    with (add/'placements.csv').open(newline='') as f:
        new = {int(row['region']):row for row in csv.DictReader(f)}
    require(len(new) == len(selected) and all(int(new[i]['depth']) == plan['level'] and
            int(new[i]['source_region']) == k for i,k in zip(plus[fresh],reg[fresh])), 'Changed source of joint chart')
    dest.mkdir(parents=True,exist_ok=True)
    stage = dest/'snapshot.partial'
    stage.mkdir()
    seen = set()
    count = units = charts = faces = 0
    with (before/'sections.bin').open('rb') as a, (add/'sections.bin').open('rb') as b, \
            (stage/'sections.bin').open('xb') as out, (stage/'placements.csv').open('x',newline='') as poses:
        ns,np0,nc,nf = snapshot_header(a)
        nj,parts_j,charts_j,faces_j = snapshot_header(b)
        require(np0 == len(rows) and nc == np.count_nonzero(old>=0) and
                nj == 1 and parts_j == charts_j == len(selected) and
                sum(v[1] for v in changes.values()) == faces_j, 'Wrong original or joint totals')
        out.write(bytes(HEADER.size))
        writer = csv.DictWriter(poses,fields)
        writer.writeheader()
        for stream,n,ledger in ((a,ns,rows),(b,1,new)):
            for head,nodes,size,blob in sections(stream,n):
                h = np.frombuffer(head,PATCH)[0]
                parts = np.frombuffer(blob,PART)
                if stream is a and int(h['id']) in touched:
                    rest = remainder(h,nodes,parts.copy(),changes,fresh,old)
                    if rest is None:
                        continue
                    h,points,parts = rest
                    head,nodes,size,blob = h.tobytes(),points.tobytes(),COUNT.pack(len(parts)),parts.tobytes()
                require(h['id'] == parts['original']['id'][0] and
                        h['charts'] == parts['original']['charts'].sum() and
                        h['faces'] == parts['original']['faces'].sum(), 'Inconsistent section totals')
                for part in parts:
                    k = int(part['original']['id'])
                    require(k not in seen and k in ledger and int(ledger[k]['depth']) == part['depth'],
                            'Duplicate owner or changed depth')
                    seen.add(k)
                    writer.writerow(dict(ledger[k], section=int(h['id']), members=len(parts)))
                for data in (head,nodes,size,blob):
                    out.write(data)
                count += 1
                units += len(parts)
                charts += int(h['charts'])
                faces += int(h['faces'])
        require(charts == nc and faces == nf and units == len(seen) and
                seen == set(np.unique(labels[labels>=0])), 'Lost or duplicate source charts or faces')
        out.seek(0)
        out.write(HEADER.pack(MAGIC,count,units,charts,faces))
    labels.tofile(stage/'parts.i32')
    for name in set(info['derived']) | {'joins.csv','growth.csv','search.csv'}:
        if (source/name).is_file():
            shutil.copyfile(source/name,dest/name)
    for name,p in physical.items():
        key = 'chart_joint_'+name
        info['physical'][key] = p
        info['bindings'][key] = storage.identity(Path(p).stat())
    info['chart_joint'] = dict(section=int(plus[fresh][0]), seed=plan['seed'], piece=plan['piece'],
                              depth=plan['level'], old_sections=len(touched),
                              transferred=len(selected), sections=count, charts=charts, original_faces=faces,
                              distinct_parts=units, assignments=sha(stage/'parts.i32'), plan=sha(joint/'plan.json'))
    save(dest/'inputs.json',info)
    stage.rename(dest/'active')
    return info['chart_joint']
