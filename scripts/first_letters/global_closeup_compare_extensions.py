"""Compare two certified runs with different measured seam rotations."""
import argparse
from collections import Counter
import csv
import hashlib
from pathlib import Path
import struct

import numpy as np

from global_closeup import read, require, save, sha
from global_closeup_metrics import MAP


def records(path):
    # Match the native LinkRecord header followed by its 40-byte Joint array.
    data = path.read_bytes()
    start = 0
    while start < len(data):
        a, b, count = struct.unpack_from('<ii64xQ', data, start)
        end = start + 80 + count*40
        require(count > 0 and end <= len(data), 'Missing joint data')
        yield a, b, count, data[start:end]
        start = end


def poses(folder, base):
    primary = hashlib.sha256()
    supplied = sum(1 for name in ('diagnostic.bin','proposals.bin') for _ in records(base/name))
    turns = set()
    sides = Counter()
    with (folder/'pivots.csv').open(newline='') as f:
        used = (r for r in csv.DictReader(f) if int(r['links']))
        for i,(row,pose) in enumerate(zip(used,records(folder/'pivots.bin'),strict=True)):
            a,b,count,buf = pose
            require((a,b,count) == (int(row['a']),int(row['b']),int(row['links'])) and count >= 2,
                    'Mismatch in pivot manifest')
            if int(row.get('alternate',0)):
                turns.add(supplied+i)
                sides[a,b] += 1
            else:
                primary.update(buf)
    require(all(k <= 2 for k in sides.values()), 'More than two angle variants')
    return primary.hexdigest(),turns,len(sides)


def spaced_poses(folder, parent):
    """Recover ordinary proposals exactly, checking the additional rotations against the same rim."""
    key = lambda data: struct.unpack_from('<dd', data, 8)
    seeds = {(a,b):key(data) for a,b,n,data in records(parent/'diagnostic.bin')}
    supplied = sum(1 for name in ('diagnostic.bin','proposals.bin') for _ in records(parent/name))
    retained = hashlib.sha256()
    regular, wide = Counter(), Counter()
    sectors = set()
    turns = {}
    previous = []
    current = None
    offsets = []
    with (folder/'pivots.csv').open(newline='') as f:
        chosen = (r for r in csv.DictReader(f) if int(r['links']))
        for i,(row,pose) in enumerate(zip(chosen, records(folder/'pivots.bin'), strict=True)):
            a,b,n,data = pose
            mode = int(row['alternate'])
            confirmed, = struct.unpack_from('<i',data,44)
            require((a,b,n)==(int(row['a']),int(row['b']),int(row['links'])) and
                    n>=2 and confirmed>=2 and mode in (0,1,2), 'Mismatched pivot records')
            if (a,b)!=current:
                previous = []
                current = a,b
            if mode!=2:
                retained.update(data)
            if not mode:
                continue
            require(current in seeds,'Missing original angle')
            c,s = key(data)
            x,y = seeds[current]
            diff = x*s-y*c
            delta = abs(diff)
            require(abs(c*c+s*s-1)<1.e-7 and x*c+y*s>0 and .0025<=delta<=.15, 'Invalid measured rotation')
            side = current,diff>0
            sector = (*side,0 if mode==1 else 1+int(delta>=.06))
            require(sector not in sectors, 'Repeated rotation range on one side of the fit')
            sectors.add(sector)
            if mode==1:
                regular[current]+=1
            else:
                require((*side,0) in sectors and delta>=.024 and all(abs(c*v-s*u)>=.018 for u,v in previous),
                        'Wider pose repeats another rotation')
                wide[current]+=1
                offsets.append(delta)
                turns[supplied+i]=delta
            previous.append((c,s))
    require(max(regular.values(),default=0)<=2 and max(wide.values(),default=0)<=4,
            'Exceeded the number of rotations per pair')
    return dict(original_sha256=retained.hexdigest(), original_turns=sum(regular.values()),
                wider_turns=len(turns), wider_pairs=len(wide), minimum_sine=min(offsets,default=None),
                maximum_sine=max(offsets,default=None)), turns


def front_poses(folder, parent):
    """Remove paired rim poses and hash the complete standard search in emission order."""
    key = lambda data: struct.unpack_from('<4d', data, 8)
    seeds = {(a,b):key(data) for a,b,n,data in records(parent/'diagnostic.bin')}
    supplied = sum(1 for name in ('diagnostic.bin','proposals.bin') for _ in records(parent/name))
    retained = hashlib.sha256()
    positions = Counter()
    additions = {}
    current = None
    with (folder/'pivots.csv').open(newline='') as f:
        chosen = (r for r in csv.DictReader(f) if int(r['links']))
        for i,(row,(a,b,n,data)) in enumerate(zip(chosen, records(folder/'pivots.bin'), strict=True)):
            mode = int(row['alternate'])
            require((a,b,n)==(int(row['a']),int(row['b']),int(row['links'])) and
                    n>=2 and mode in (0,1,2,3), 'Mismatch in position manifest')
            if (a,b)!=current:
                current = a,b
                seen = {seeds[current]} if current in seeds else set()
            pose = key(data)
            if mode!=3:
                require(not positions[current], 'Original fit after additional position')
                retained.update(data)
            else:
                confirmed,span,confidence,rms = struct.unpack_from('<i3d', data, 44)
                c,s,x,y = pose
                require(confirmed>=2 and span>=6 and confidence>0 and 0<=rms<=1.25 and
                        abs(c*c+s*s-1)<1.e-7 and np.isfinite(x+y) and not int(row['whole']),
                        'Invalid position or support')
                require(pose not in seen, 'Repeated rim position')
                ids = {struct.unpack_from('<i',data,80+40*j)[0] for j in range(n)}
                require(len(ids)==n and min(ids)>=0,'Repeated or invalid contact')
                positions[current]+=1
                additions[supplied+i]=n
            seen.add(pose)
    require(max(positions.values(),default=0)<=5,'Too many additional positions')
    return dict(original_sha256=retained.hexdigest(), added_positions=len(additions),
                rim_pairs=len(positions), maximum_per_pair=max(positions.values(),default=0)), additions


def compare_spread(plain, spread, fronts=False):
    """Compare two nested sets of measured proposals at the exact same parent."""
    base = read(plain/'campaign.json')
    job = read(spread/'campaign.json')
    source = Path(base['control'])
    starting = validate(source)
    require(not base.get('islands') and not job.get('islands') and
            not base.get('fronts') and bool(job.get('fronts'))==fronts and
            bool(base.get('spread'))==fronts and job.get('spread') and job['angles'] and job['count_groups'] and
            base['old_score']==sha(starting/'score.json') and base['old_result']==sha(source/'result.json'),
            'Different angle test or parent')
    for name in ('contract','control','binary','old_result','old_score','placement','seams','whole','openings',
                 'supplement','main_chains','angles','count_groups','explore','follow','detach'):
        require(base[name]==job[name], 'Changed input or search option '+name)
    left, right = validate(plain), validate(spread)
    inspect = front_poses if fronts else spaced_poses
    observed, turns = inspect(right.parent,starting.parent)
    require(observed['original_sha256']==sha(left.parent/'pivots.bin'), 'Original measured poses changed')
    with (right.parent/'clips.csv').open() as f:
        new = [r for r in csv.DictReader(f) if int(r['proposal'])>=0]
    mapping = np.fromfile(right/'map.bin',MAP)
    groups = {int(r['component']) for r in read(spread/'history_check.json')['counted_groups']}
    moved = [r for r in new if int(r['proposal']) in turns]
    roots = {int(mapping['root'][int(r['new_donor'])]) for r in moved}
    parent = credits(starting)
    prior, current = credits(left), credits(right)
    require(not (parent-prior) and not (parent-current), 'Lost an original credit')
    gains,losses = current-prior, prior-current
    kind = 'positions' if fronts else 'wider'
    return {'control':base['old_score'], 'plain':sha(left/'score.json'),
            'fronts' if fronts else 'spread':sha(right/'score.json'),
            'poses':observed, 'attachments':len(new), 'through_'+kind:len(moved),
            'new_groups':len(groups), 'new_groups_using_'+kind:len(roots&groups),
            'ordinary_gain':sum((prior-parent).values()), kind+'_gain':sum((current-parent).values()),
            'improved':len(gains), 'declined':len(losses), 'gained':sum(gains.values()),
            'lost':sum(losses.values()), 'net':sum(gains.values())-sum(losses.values())}


def credits(trial):
    result = Counter()
    with (trial/'result/recoveries.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            result[int(r['strip_index'])] += int(r['credited_pixels'])
    require(sum(result.values())==read(trial/'score.json')['retention']['credited_pixels'],
            'Credits differ from trial score')
    return result


def validate(run):
    result = read(run/'result.json')
    atlas = Path(result['atlas'])
    proof = result['source_readback']
    audit = read(atlas/'validation/audit.json')
    require(result['retains_source'] and proof['source_faces_once'] and proof['source_world_positions_exact']
            and proof['vertex_provenance_exact'] and proof['score_sha256']==sha(atlas/'score.json')
            and result['validation']['sha256']==sha(atlas/'validation/audit.json')
            and not any(audit[k] for k in ('remaining_conflicts','incident','out_of_band_faces'))
            and not result['score']['cuts']['rollback_required'], 'Need a verified input')
    return atlas


def evaluate(path, source, control, angles):
    trial = validate(path)
    folder = trial.parent
    campaign = read(path/'campaign.json')
    history = read(path/'history_check.json')
    require(campaign['follow'] and bool(campaign.get('angles',False))==angles and Path(campaign['control']).samefile(source)
            and campaign['placement']==sha(control/'map.bin') and campaign['seams']==sha(control/'joints.bin')
            and campaign['openings']==sha(control.parent/'diagnostic.bin') and campaign['whole']==sha(control.parent/'proposals.bin')
            and campaign['old_result']==sha(source/'result.json') and not campaign['supplement']
            and history['before']==sha(control/'score.json') and history['after']==sha(trial/'score.json')
            and history['same_joint_positions'] and history['same_main_poses'] and history['max_depth']<=6
            and not history['additional_profiles'] and sha(folder/'profiles.bin')==sha(control.parent/'profiles.bin'),
            'The runs must use the same source, evidence and earlier placements')
    digest, turns, pairs = poses(folder,control.parent)
    require(angles or not turns,'Unexpected alternative poses in reference')
    mapping = np.fromfile(trial/'map.bin',MAP)
    with (folder/'clips.csv').open(newline='') as f:
        new = [r for r in csv.DictReader(f) if int(r['proposal']) >= 0]
    variant = [r for r in new if int(r['proposal']) in turns]
    targets = {int(mapping['root'][int(r['new_donor'])]) for r in variant}
    require(len(new)==history['edge_usage']['new_attachments'], 'Attachment count mismatch')
    with (trial/'result/components.csv').open(newline='') as f:
        qualified = {int(r['component']) for r in csv.DictReader(f) if int(r['qualified'])}
    require(targets.issubset(qualified),'An alternative pose failed to qualify')
    previous = credits(control)
    current = credits(trial)
    require(not (previous-current),'Lost credit on a control strip')
    decisions = dict(score=history['after'],base_poses=digest,extra_poses=len(turns),extra_pairs=pairs,
                     attachments=len(new),using_alternate=len(variant),qualifying_with_alternate=len(targets),
                     new_pixels=sum((current-previous).values()),improving_strips=len(current-previous),
                     remaining_percent=read(trial/'score.json')['retention']['tray_percent'])
    return decisions,current


def compare(plain, angles, out):
    require(not out.exists(), 'Use a fresh output file')
    source = Path(read(plain/'campaign.json')['control']).resolve(strict=True)
    control = validate(source)
    baseline, left = evaluate(plain,source,control,False)
    alternative, right = evaluate(angles,source,control,True)
    require(baseline['base_poses']==alternative['base_poses'], 'Original pose candidates changed')
    added, lost = right-left, left-right
    result = dict(control=sha(control/'score.json'),plain=baseline,angles=alternative,
                  gained=sum(added.values()),lost=sum(lost.values()),improved=len(added),declined=len(lost),
                  net=sum(added.values())-sum(lost.values()),
                  meaning='Per-strip credit differences between sibling fits. The gains cannot be summed.')
    require(result['net']==alternative['new_pixels']-baseline['new_pixels'],'Control comparison differs')
    save(out,result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plain',required=True,type=Path)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--angles',type=Path)
    choice.add_argument('--spread',type=Path)
    choice.add_argument('--fronts',type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args = parser.parse_args()
    if args.spread or args.fronts:
        require(not args.out.exists(), 'Use a fresh output file')
        result = compare_spread(args.plain,args.spread or args.fronts,bool(args.fronts))
        save(args.out,result)
        print(result)
    else:
        print(compare(args.plain,args.angles,args.out))
