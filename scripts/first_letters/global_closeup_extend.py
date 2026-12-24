"""Attach disjoint, measured portions to the open edges of a certified partition."""
from pathlib import Path
import argparse
import csv
import shutil
import subprocess
import sys

import numpy as np

from global_closeup import ROOT, engine_record, read, save, storage, sha, twin_digest, twin_matches, verify, require
from global_closeup_benchmark import execute
from global_closeup_metrics import MAP, ISLAND
from global_closeup_preservation import verify_trial
from global_closeup_stitch import audit_cuts


def checked_supplement(control, out, survey):
    """Bind extra contacts to the exact source, partition and scan that produced them."""
    from global_closeup_rescan import identities
    # extend() needs a full 64 GiB before creating any campaign. Once
    # the cut was written this function only compares frozen file IDs.
    postflight=(out/'partition/clip.json').is_file()
    paths = verify(dict(survey=survey), out,report_only=postflight)
    receipt = read(survey/'rescan.json')
    require(not receipt['rc'] and receipt['inputs'] == sha(survey/'inputs.json') and
            read(survey/'inputs.json') == identities(control, out,report_only=postflight) and
            receipt['count']*24 == (survey/'new_matches.bin').stat().st_size and
            receipt['count']*16 == (survey/'new_profiles.bin').stat().st_size and
            receipt['pairs'] == sha(survey/'new_matches.bin') and
            receipt['profiles'] == sha(survey/'new_profiles.bin'), 'Incompatible scan supplement')
    return dict(path=paths['survey'], receipt=sha(survey/'rescan.json'), count=receipt['count'])


def check_profile_history(prior, trial, survey=None):
    """Only an exact append is permitted. Match IDs remain stable across reindexing."""
    sources = [prior.parent/'profiles.bin']
    if survey is not None:
        sources.append(survey/'new_profiles.bin')
    with (trial.parent/'profiles.bin').open('rb') as target:
        for src in sources:
            with src.open('rb') as original:
                while block := original.read(4 << 20):
                    require(block == target.read(len(block)), 'Original seam evidence changed')
        require(not target.read(1), 'Unexpected additional profiles')


def verify_corner_profiles(trial, ids):
    """Rebuild installed oblique witnesses from the actual exported endpoints."""
    directory = trial.parent
    table = np.memmap(directory/'matches.bin',mode='r',dtype='<f4').reshape(-1,6)
    chosen = ids[table[ids,5] < .38]
    if not len(chosen):
        return dict(links=0, samples=0)
    measurements = table[chosen]
    fields = measurements[:,2:]
    edges = measurements[:,:2].copy().view('<i4')
    half = np.memmap(directory/'halfedges.bin',mode='r',dtype='<i4').reshape(-1,3)
    require(edges.min()>=0 and edges.max()<len(half) and len(np.unique(edges))==edges.size,
            'Invalid or reused corner edge')
    points = half[edges,:2]
    mesh = trial/'result/global_surface.vmesh'
    n = int(np.fromfile(mesh,'<u8',1,offset=24)[0])
    require(points.min()>=0 and points.max()<n, 'Missing corner endpoint')
    xyz = np.memmap(mesh,mode='r',dtype='<f4',offset=64,shape=(n,3))[points]
    normals = np.memmap(trial/'result/global_surface_nrm.f32',mode='r',dtype='<f4',shape=(n,3))[points]

    def dot(x,y):
        return (x*y).sum(axis=-1)

    def unit(v):
        length = np.sqrt(dot(v,v))
        require(np.all(length>1.e-6), 'Collapsed corner direction')
        return v/length[...,None]

    normal = unit(normals.sum(axis=2))
    mid = xyz.mean(axis=2)
    out = unit(np.cross(xyz[:,:,1]-xyz[:,:,0],normal))
    distance = mid[:,1]-mid[:,0]
    across = np.sqrt(dot(distance,distance))
    offset = dot(distance[:,None,:], normal)
    cosine = dot(normal[:,0], normal[:,1])
    facing = -dot(out[:,0], out[:,1])
    deviation = np.abs(offset.mean(axis=1))
    actual = np.column_stack((across, deviation, cosine, facing))
    require(np.allclose(actual, fields, atol=2.e-5, rtol=0), 'Corner endpoints changed since probing')
    gap, dn, angle, direction = fields.T
    require(np.all((gap>=.25)&(gap<=12)&(dn>=0)&(dn<=1.25)&(angle>=.96)&(direction>=-.5))
            and np.all(np.abs(offset)<=4.00002) and
            np.all(np.minimum(dot(distance,out[:,0]),-dot(distance,out[:,1]))>=.25*across-2.e-5),
            'Corner outside the measured corridor')
    profiles = np.memmap(directory/'profiles.bin',mode='r',dtype='u1').reshape(-1,16)[chosen]
    expected = 3*np.maximum(np.ceil(gap*.5),1).astype(int)+4
    require(np.array_equal(profiles[:,0],expected) and np.array_equal(profiles[:,1],expected)
            and not profiles[:,2:8].any(), 'Incomplete three-path corner profile')
    return dict(links=len(chosen),samples=int(expected.sum()),max_gap=float(gap.max()),
                min_cosine=float(angle.min()),max_deviation=float(dn.max()),
                min_facing=float(direction.min()),max_facing=float(direction.max()))


def verify_edge_usage(trial, after, kept, first_added):
    """Audit the reassigned free edges independently of the native replay."""
    folder = trial.parent
    files = [folder/name for name in ('matches.bin', 'profiles.bin', 'halfedges.bin')]
    require(all(f.stat().st_size and f.stat().st_size % width == 0
                for f, width in zip(files, (24,16,12))), 'Truncated contact table')
    matches = np.memmap(files[0], mode='r', dtype='<i4').reshape(-1,6)
    profiles = np.memmap(files[1], mode='r', dtype='u1').reshape(-1,16)
    boundary = np.memmap(files[2], mode='r', dtype='<i4').reshape(-1,3)
    ids = after['match']
    require(len(matches) == len(profiles) and len(ids) and ids.min() >= 0 and ids.max() < len(matches),
            'Unknown seam match')
    checks = profiles[ids,:2]
    require(np.all((checks[:,0] > 0) & (checks[:,0] == checks[:,1])), 'Unverified seam sample')
    edges = matches[ids,:2]
    require(edges.min() >= 0 and edges.max() < len(boundary) and
            len(np.unique(edges)) == 2*len(ids), 'Invalid or reused seam edge')
    ends = np.sort(boundary[edges,2], axis=1)
    require(np.array_equal(ends, after['pair']), 'Seam on different islands')
    verify_corner_profiles(trial, ids)
    # A promoted donor has exactly one parent. Count separately which
    # attachments use extra measurements and which depend on them entirely.
    from collections import Counter
    pairs = Counter(map(tuple, ends[kept:]))
    extra = Counter(map(tuple, ends[kept:][ids[kept:] >= first_added]))
    require(all(n >= 2 for n in pairs.values()), 'Only one supporting link')
    return dict(edges_used=int(edges.size), new_attachments=len(pairs),
                using_rescan=len(extra), solely_rescan=sum(n == pairs[k] for k,n in extra.items()))


def verify_private_frames(folder, old, new, ancestor, original, qualified):
    """Keep every released receiver intact, qualified and alone on its new page."""
    path = folder/'detached.i32'
    if not path.exists():
        return 0
    ids = np.fromfile(path, '<i4')
    require(path.stat().st_size == 4*len(ids) and len(np.unique(ids)) == len(ids)
            and np.all((ids >= 0) & (ids < len(old))), 'Invalid released roots')
    path_main=folder/'isolated.i32'
    campaign=folder.parent/'campaign.json'
    if campaign.is_file():
        require(bool(read(campaign).get('isolate_main'))==path_main.is_file(),'Missing or unexpected isolated sheet list')
    isolated=np.fromfile(path_main,'<i4') if path_main.is_file() else np.empty(0,'<i4')
    require((not path_main.exists() or path_main.stat().st_size==4*len(isolated)) and
            np.array_equal(ids[original[ids]],isolated),'Unregistered private page for a qualified receiver')
    if not len(ids):
        return 0
    require(np.array_equal(old['root'][ids], ids),'Only a complete root may be released')
    if len(isolated):
        roots=np.unique(old['root'][original])
        assigned=np.bincount(old['frame'][roots],minlength=len(old))
        require(np.all(assigned[old['frame'][isolated]]==1) and np.all(old['depth'][isolated]<6),
                'Another qualifying group shares the original page or the receiver is at its depth limit')
    prior = np.isin(old['root'], ids)
    mask = prior[ancestor]
    require(np.all(np.bincount(ancestor, minlength=len(old))[prior] == 1)
            and np.array_equal(old['pose'][ancestor[mask]].view('<u8'), new['pose'][mask].view('<u8')),
            'Released anchor split or changed pose')
    links = np.unique(np.column_stack((old['root'][ancestor[mask]], new['frame'][mask],
                                      new['root'][mask])), axis=0)
    require(len(links) == len(ids) == len(np.unique(links[:,1])) == len(np.unique(links[:,2]))
            and np.isin(links[:,2], qualified).all(), 'Released group failed to qualify separately')
    room = np.isin(new['frame'], links[:,1])
    by_frame=np.full(len(new),-1,'<i4')
    by_frame[links[:,1]]=links[:,2]
    require(np.array_equal(new['root'][room],by_frame[new['frame'][room]]) and
            np.all(~original[ancestor[room]] | mask[room]),'Unrelated material on a private page')
    return len(ids)


def verify_landings(folder, old, new, ancestor, original, qualified, joints):
    """Replay new parent links in order, including branches off existing main sheets."""
    layout = np.dtype([('pose','<f8',4), ('donor','<i4'), ('anchor','<i4'),
                       ('match','<i4'), ('depth','<i4')])
    path = folder/'landings.bin'
    steps = np.fromfile(path, layout)
    partition = read(folder/'partition.json')
    with (folder/'clips.csv').open() as stream:
        clips = list(csv.DictReader(stream))[partition.get('inherited_cuts', 0):]
    require(steps.nbytes == path.stat().st_size and len(steps) == len(clips) > 0,
            'Incomplete attachment history')
    arrivals = {}
    qualified = set(qualified)
    offset = direct = via = chains = longest = 0
    anchors = set()
    for row, step in zip(clips, steps):
        a, b, parent, child, count = (int(row[k]) for k in
            ('anchor', 'donor', 'new_anchor', 'new_donor', 'links'))
        require(0 <= parent < len(new) and 0 <= child < len(new) and
                ancestor[parent] == a == step['anchor'] and ancestor[child] == b == step['donor'] and
                a != b and not original[b] and b not in arrivals and b not in anchors,
                'Changed anchor or reused donor')
        require(new['root'][parent] == new['root'][child] and new['root'][child] in qualified and
                new['frame'][parent] == new['frame'][child] and
                np.array_equal(new['pose'][child].view('<u8'), step['pose'].view('<u8')),
                'Landing left the intended qualifying sheet')
        links = joints[offset:offset+count]
        require(count >= 2 and len(links) == count and step['match'] in links['match'] and
                np.all(links['pair'] == sorted((parent, child))), 'Different support for landing')
        offset += count
        if a in arrivals:
            piece, level, main, length = arrivals[a]
            require(piece == parent, 'Contact on the stationary remainder')
            via += int(main)
            chains += 1
        else:
            anchors.add(a)
            level, main, length = int(old['depth'][a]), bool(original[a]), 0
            direct += int(main)
        depth = 1 + max(level, int(old['depth'][b]))
        require(depth == step['depth'] and depth <= new['depth'][child] <= 6, 'Changed landing depth')
        arrivals[b] = (child, depth, main, length+1)
        longest = max(longest, length+1)
    require(offset == len(joints), 'Unaccounted attachment links')
    return dict(attachments=len(steps), through_donors=chains, direct_to_main=direct,
                through_donors_to_main=via, longest_chain=longest)


def verify_group_counts(trial, old, new, ancestor, old_main, qualified, counted=False):
    """Match qualified routes to their exported component after boundary reindexing."""
    folder = trial.parent
    orig = set(map(int,new['root'][old_main[ancestor]]))
    added = set(map(int,qualified))-orig
    if not (folder/'routes.csv').exists():
        require(not counted, 'Missing group counts')
        return []
    with (folder/'routes.csv').open() as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or 'preserved' not in reader.fieldnames:
            require(not counted, 'Missing group counts')
            return []
        winners = [r for r in reader if int(r['accepted'])]
    with (trial/'result/components.csv').open() as f:
        groups = {int(r['component']):r for r in csv.DictReader(f) if int(r['qualified'])}
    seen = set()
    result = []
    descendants = np.bincount(ancestor, minlength=len(old))
    child = np.empty(len(old), '<i4')
    child[ancestor] = np.arange(len(new))
    for r in winners:
        root = int(r['root'])
        require(0 <= root < len(old) and old['root'][root]==root and not old_main[root] and
                descendants[root]==1, 'Selected receiver was split or already qualified')
        current = int(new['root'][child[root]])
        require(current in added and current not in seen, 'Growth route has no unique new sheet')
        seen.add(current)
        final = groups[current]
        before, after = int(final['preserved_pixels']),int(final['rerasterized_pixels'])
        require(before==int(r['preserved']) and after==int(r['rendered']) and min(before,after)>=250000,
                'Preflight and exported group counts disagree')
        policy = int(r['policy'])
        skip = int(r['skip'])
        require(0 <= policy <= 4 and (skip==-1 or (skip>=0 and policy==0)) and
                (policy!=4 or (folder/'branch_search.csv').is_file()), 'Unknown search order')
        direction = 'skip_pose' if skip>=0 else ('original','onward','depth','size','branch')[policy]
        inside = float(r['estimated']) < (254000 if int(r['branch']) else 252000)
        result.append(dict(receiver=root, component=current, order=direction, skipped=skip,
                           inside_buffer=inside, estimate=float(r['estimated']), preserved=before,
                           rendered=after, attachments=int(r['attachments']),
                           recovered=int(final['credited_pixels'])))
    require(seen==added, 'Missing route for a new qualifying sheet')
    return result


def verify_history(prior, trial, survey=None, counted=False):
    """Reconcile the installed seams and unchanged main placements after reindexing."""
    old = np.fromfile(prior/'map.bin', MAP)
    new = np.fromfile(trial/'map.bin', MAP)
    ancestor = np.fromfile(trial.parent/'ancestor.i32', '<i4')
    require(len(ancestor) == len(new) and ancestor.min() >= 0 and ancestor.max() < len(old),
            'Invalid island ancestry')
    def mains(path):
        with (path/'result/components.csv').open() as f:
            return [int(r['component']) for r in csv.DictReader(f) if int(r['qualified'])]
    original = np.isin(old['root'], mains(prior))
    keep = original[ancestor]
    qualified = mains(trial)
    released = verify_private_frames(trial.parent, old, new, ancestor, original, qualified)
    require((np.bincount(ancestor, minlength=len(old))[original] == 1).all() and
            np.isin(new['root'][keep], qualified).all(), 'An original main was split or demoted')
    require(np.array_equal(new['pose'][keep].view('<u8'), old['pose'][ancestor[keep]].view('<u8')),
            'A saved rigid placement changed')
    frames = np.unique(np.column_stack((old['frame'][ancestor[keep]], new['frame'][keep])), axis=0)
    require(len(frames) == len(np.unique(frames[:, 0])) == len(np.unique(frames[:, 1])),
            'A saved frame split or merged with another')
    require(np.all(new['depth'] >= old['depth'][ancestor]) and new['depth'].max() <= 6,
            'A placement reset or exceeded its depth')
    # Applied records contain two island indices followed by a 40-byte Joint.
    # Compare the profile ID and source islands. Vertex IDs are renumbered
    # at the new cuts, so compare the installed 3-D faces separately.
    dtype = np.dtype([('pair','<i4',2),('match','<i4'),('faces','<i4',(2,3)),('pad','<i4'),('quality','<f8')])
    before = np.fromfile(prior/'joints.bin',dtype)
    after = np.fromfile(trial/'joints.bin',dtype)
    inherited = after[:len(before)]
    require(len(after)>len(before) and np.array_equal(inherited['match'], before['match']) and
            np.array_equal(np.sort(ancestor[inherited['pair']],axis=1),np.sort(before['pair'],axis=1)) and
            len(np.unique(after['match'])) == len(after), 'Original seam evidence changed')
    check_profile_history(prior, trial, survey)
    first_added = (prior.parent/'profiles.bin').stat().st_size // 16
    def vertices(path, records):
        mesh = path/'result/global_surface.vmesh'
        n, total = map(int, np.fromfile(mesh,'<u8',2,offset=24))
        points = np.memmap(mesh,mode='r',dtype='<u4',offset=64,shape=(int(n),3))
        if not len(records):
            return np.empty((0,2,3,3),dtype='<u4')
        require(records['faces'].min()>=0 and records['faces'].max()<int(n),'Bad seam vertices')
        first = read(path/'result/summary.json')['bridge_faces_begin']
        suffix = np.fromfile(mesh,'<i4',offset=64+28*n+12*first,count=6*len(records))
        require(total >= first+2*len(records) and np.array_equal(suffix,records['faces'].ravel()),
                'Unexpected order in the exported seam suffix')
        ids, inverse = np.unique(suffix,return_inverse=True)
        return points[ids][inverse].reshape(-1,2,3,3)
    source, target = vertices(prior,before), vertices(trial,inherited)
    # A split can reverse the sort order of the two component IDs.
    # The two triangle records then trade places. Allow cyclic rotations
    # of each triangle only, preserving winding and all coordinate bits.
    swapped = ancestor[inherited['pair'][:,0]] != before['pair'][:,0]
    require(np.array_equal(source[~swapped],target[~swapped]),'A retained seam changed')
    turned = target[swapped,::-1]
    equal = np.zeros(turned.shape[:2],bool)
    for shift in range(3):
        equal |= (source[swapped]==np.roll(turned,shift,axis=2)).all(axis=(2,3))
    require(equal.all(),'Installed seam geometry changed during reindexing')
    return dict(before=sha(prior/'score.json'),after=sha(trial/'score.json'),
                kept_islands=int(keep.sum()), kept_frames=len(frames), kept_joints=len(before),
                new_joints=len(after)-len(before), max_depth=int(new['depth'].max()),
                switched_endpoint_order=int(swapped.sum()), same_joint_positions=True,
                same_main_poses=True,same_profiles=True,
                detached_groups=released, edge_usage=verify_edge_usage(trial, after, len(before), first_added),
                landings=verify_landings(trial.parent, old, new, ancestor, original, qualified, after[len(before):]),
                counted_groups=verify_group_counts(trial,old,new,ancestor,original,qualified,counted),
                additional_profiles=(trial.parent/'profiles.bin').stat().st_size//16-first_added,
                additional_joints_from_rescan=int((after['match'] >= first_added).sum()))


def inherit(prior, folder):
    # Old qualifying islands must map one-to-one onto intact new ones.
    ancestor = np.fromfile(folder/'ancestor.i32', '<i4')
    before = np.fromfile(prior.parent/'components.bin', ISLAND)
    after = np.fromfile(folder/'components.bin', ISLAND)
    mapping = np.fromfile(prior/'map.bin', MAP)
    require(len(mapping) == len(before) and len(ancestor) == len(after) and
            ancestor.min() >= 0 and ancestor.max() < len(before), 'Invalid ancestry')
    count = np.bincount(ancestor, minlength=len(before))
    require((count > 0).all() and np.array_equal(np.bincount(ancestor, weights=after['pixels']),
            before['pixels']), 'An island lost source pixels')
    with (prior/'result/components.csv').open() as f:
        mains = [int(r['component']) for r in csv.DictReader(f) if int(r['qualified'])]
    require((count[np.isin(mapping['root'], mains)] == 1).all(), 'An existing main was divided')
    child = np.full(len(before), -1, '<i4')
    child[ancestor] = np.arange(len(after))
    with (folder/'clips.csv').open() as f:
        additions = list(csv.DictReader(f))
    with (prior.parent/'clips.csv').open() as f:
        kept = list(csv.DictReader(f))
    require(additions and all(float(r['donor_pixels']) < 250000 for r in additions), 'Unexpected donor')
    for r in kept:
        for k in ('new_anchor', 'new_donor'):
            old = int(r[k])
            require(count[old] == 1, 'A previously promoted piece was split')
            r[k] = str(child[old])
    # Old proposal numbers belong to an earlier boundary. Give them
    # unique negative keys so a future audit cannot conflate two cuts.
    for i, r in enumerate(kept):
        r['proposal'] = str(-1-i)
    with (folder/'clips.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(additions[0]))
        writer.writeheader()
        writer.writerows(kept+additions)
    stats = read(folder/'partition.json')
    require(stats['cuts'] == len(additions) and stats['retained'] == stats['before'] and
            not stats['faces_removed'] and not stats['vertices_removed'], 'Bad extension')
    stats.update(cuts=len(kept)+len(additions), inherited_cuts=len(kept), additional_cuts=len(additions))
    save(folder/'partition.json', stats)
    print('Extended partition', stats, flush=True)


def checked_projections(control,out,path):
    from global_closeup_main_join import identity
    report=read(path/'offers.json')
    exe=Path(report['control']['executable']).resolve(strict=True)
    require(not report['run']['rc'] and report['run']['cmd'][1]=='fit-group-cuts' and
            report['control']==identity(control,out,exe,False,'groups') and
            sha(path/'pivots.bin')==report['proposals'] and sha(path/'pivots.csv')==report['table'],
            'Changed contour offers or geometry')
    checks=read(control/'rim_checks.json')
    old=read(control/'result.json')
    prior=Path(old['atlas'])
    require(old['terminal_rims']==dict(checks=sha(control/'rim_checks.json'),audit=sha(prior/'result/rim_validation.json'))
            and checks['motions']==sha(prior.parent/'rim_delta.csv'),'Changed inherited corrections')
    return dict(path=str(path),offers=sha(path/'offers.json'),source=sha(control/'result.json'),
                prior_motion=checks['motions'],prior_audit=old['terminal_rims']['audit'])


def recheck_inherited(prior,folder,proof):
    """Every correction stays on its original face corner at the original magnitude."""
    def motions(path):
        with (path/'rim_delta.csv').open() as stream:
            return list(csv.DictReader(stream))
    a,b=motions(prior.parent),motions(folder)
    labels=np.memmap(prior.parent/'face_component.i32','<i4','r')
    require(len(a)==len(b)==read(prior/'result/rim_validation.json')['shifted_vertices'] and
            len({p['corner'] for p in a})==len(a),'Changed displacement count')
    for x,y in zip(a,b):
        require(x['proposal']==y['proposal'] and x['corner']==y['corner']
                and labels[int(x['corner'])//3]==int(y['island']) and
                all(float(x[k]).hex()==float(y[k]).hex() for k in ('dx','dy')),'Changed inherited motion')
    # Validate the actual selected counts after clipping. No short seam
    # can carry a bigger patch than its independent observations support.
    with (folder/'clips.csv').open() as stream:
        cuts=list(csv.DictReader(stream))[read(folder/'partition.json')['inherited_cuts']:]
    with (Path(proof['path'])/'pivots.csv').open() as stream:
        proposals=list(csv.DictReader(stream))
    for row in cuts:
        offer=proposals[int(row['proposal'])]
        amount=max(float(row['moved']),int(row['new_donor_pixels']))
        span=min(float(row['span']),float(offer['span']))
        links=int(row['links'])
        require({row['anchor'],row['donor']}=={offer['a'],offer['b']} and 2<=links<=int(offer['links'])
                and span>=6 and int(row['new_donor_pixels'])>0 and
                (amount<=5000 or (amount<=50000 and links>=3 and span>=7)),'Unsupported projected cut')
    return dict(**proof,shifted_vertices=len(a),motions=sha(folder/'rim_delta.csv'),
                cuts=sha(folder/'clips.csv'),openings=sha(folder/'openings.csv'),transfers=len(cuts))


def extend(control, out, exe, threads, gather=False, pivots=False, relay=False, separate=False, refit_chain=False, survey=None, detach=False, follow=False, angles=False, main_chains=False, explore=False, count_groups=False, spread=False, fronts=False, islands=False, allow_empty=False, trim_seams=False, reroute=False, fit_joints=False, isolate_main=False, refit_whole=False, small_pieces=False, pair_edges=False, groups_first=False, portion_support=False, receiver_fits=False, direct_limit=0, group_minimum=0, finish_rims=None, group_cuts=None):
    reroute = reroute or groups_first
    require(type(direct_limit) is int and direct_limit>=0,'Invalid direct donor limit')
    require(type(group_minimum) is int and 0<=group_minimum<=250000 and (not group_minimum or direct_limit),
            'Use a positive direct donor limit with the group search')
    refit_whole = refit_whole or small_pieces or pair_edges or portion_support or receiver_fits or bool(direct_limit)
    fit_joints = fit_joints or refit_whole
    trim_seams = trim_seams or fit_joints
    islands = islands or trim_seams or reroute or isolate_main
    explore = explore or reroute
    require(not allow_empty or finish_rims is not None or (islands and (not explore or reroute)), "Empty search fallback needs the standard or branching island search")
    fronts = fronts or islands
    spread = spread or fronts
    angles = angles or spread
    count_groups = count_groups or explore or islands
    if count_groups:
        main_chains=True
    if angles or main_chains:
        follow=True
    if follow:
        detach=True
    if detach:
        refit_chain=True
    if survey is not None:
        survey=survey.resolve(strict=True)
        refit_chain=True
    if refit_chain:
        separate=True
    if separate:
        relay=True
    if relay:
        pivots=True
    if finish_rims is not None:
        require(not (gather or pivots or survey or reroute),'Final directed pass uses its own measured searches')
        finish_rims=finish_rims.resolve(strict=True)
        gather=relay=separate=detach=islands=isolate_main=small_pieces=count_groups=True
    old = read(control/'result.json')
    if group_cuts is not None:
        require(old.get('terminal_rims') and not (gather or pivots or survey or reroute or finish_rims),
                'Projected cuts require a verified rim-corrected parent and their own offer list')
        group_cuts=group_cuts.resolve(strict=True)
        gather=relay=separate=detach=islands=isolate_main=small_pieces=count_groups=allow_empty=True
    else:
        require(not old.get('terminal_rims'),'Use the last rigid parent for a further search')
    prior = Path(old['atlas']).resolve(strict=True)
    folder = out/'partition'
    trial = folder/'assembly'
    parent = prior.parent
    source = Path(old['source']).resolve(strict=True)
    info = read(parent/'source.json')
    require(Path(info['parent']).samefile(source) and info['cut']['keep_faces'] and
            old['retains_source'] and old['source_readback']['source_faces_once'] and
            old['source_readback']['score_sha256'] == sha(prior/'score.json') and
            old['validation']['sha256'] == sha(prior/'validation/audit.json') and
            not old['score']['cuts']['rollback_required'] and not old['validation']['counts']['remaining_conflicts']
            and not old['validation']['counts']['incident'], 'Uncertified input')
    for k, signature in info['cut']['bindings'].items():
        require(storage.identity((parent/k).stat()) == signature, 'Modified partition '+k)
    for k, signature in info['bindings'].items():
        require(storage.identity(Path(info['physical'][k]).stat()) == signature, 'Modified source '+k)
    if not group_cuts:
        receipt = read(parent/'diagnose.json')
        require(not receipt['rc'] and receipt['inputs'] == sha(parent/'source.json'), 'Need same-partition diagnosis')
    if pivots:
        gather = True
        bridge = read(parent/'bridge.json')
        require(not bridge['rc'] and bridge['inputs'] == sha(parent/'source.json'), 'Need same-partition proposals')
    pin = engine_record('asm_ribbon')
    if (control/'rejoin.json').exists():
        contract = read(control/'rejoin.json')['inherited']
    else:
        contract = read(control/'campaign.json')['contract']
    require(pin['sha256'] == contract['workstation'] == sha(ROOT/pin['path']) and
            twin_digest(pin) == contract['worker'] and twin_matches(pin) and
            pin['chart_min_area_within10_fraction'] >= .90 and 'afgw8b' in pin['engine'] and
            contract['max_rounds'] == 6, 'Assembly contract changed')
    rim_proof=checked_projections(control,out,group_cuts) if group_cuts else {}
    if finish_rims:
        from global_closeup_final_rims import evidence, recheck
        require(read(parent/'bridge.json')['inputs']==sha(parent/'source.json') and
                not read(parent/'bridge.json')['rc'],'Incomplete proposal prefix')
        rim_proof=evidence(prior,finish_rims)
    verify(dict(source=source, prior=prior, **info['physical'],
                **({'rim_inputs':finish_rims or group_cuts} if finish_rims or group_cuts else {})), out,
           terminal_parent=parent if finish_rims or group_cuts else None)
    require(not out.exists(), 'Use a fresh SSD directory')
    supplement=checked_supplement(control, out, survey) if survey is not None else None
    trial.mkdir(parents=True)
    binary = sha(exe)
    save(out/'campaign.json', dict(contract=contract, control=str(control), old_result=sha(control/'result.json'),
        old_score=sha(prior/'score.json'), executable=str(exe), binary=binary, gather=gather, pivots=pivots,
        whole=sha(parent/'proposals.bin') if pivots else None, relay=relay, separate_points=separate,
        refit_chain=refit_chain, supplement=supplement, detach=detach, follow=follow, angles=angles,
        main_chains=main_chains, explore=explore, count_groups=count_groups, spread=spread, fronts=fronts, islands=islands,
        placement=sha(prior/'map.bin'), seams=sha(prior/'joints.bin'), openings=None if group_cuts else sha(parent/'diagnostic.bin'),
        **({'group_cuts':rim_proof} if group_cuts else {}),
        **({'terminal_rims':rim_proof} if finish_rims else {}),
        **({'trim_seams':True} if trim_seams else {}), **({'reroute':True} if reroute else {}),
        **({'fit_joints':True} if fit_joints else {}), **({'isolate_main':True} if isolate_main else {}),
        **({'groups_first':True} if groups_first else {}),
        **({'pair_edges':True} if pair_edges else {}),
        **({'portion_support':True} if portion_support else {}),
        **({'receiver_fits':True} if receiver_fits else {}),
        **({'direct_limit':direct_limit} if direct_limit else {}),
        **({'group_minimum':group_minimum} if group_minimum else {}),
        **({'refit_whole':True} if refit_whole else {}), **({'small_pieces':True} if small_pieces else {})))
    for name in ('tray.bin','tray.json','orientation.i8','orientation.json','directions.csv'):
        if (parent/name).exists():
            shutil.copyfile(parent/name,folder/name)

    def native(name, cmd, dest, reference):
        print('Running', name, flush=True)
        require(sha(exe) == binary, 'Binary changed')
        result = execute([exe,*cmd], dest, name, threads)
        save(dest/(name+'.json'), dict(**result, sha256=binary, inputs=sha(reference/'source.json')))
        print((dest/(name+'.log')).read_bytes()[-390:].decode(errors='replace'), flush=True)
        require(not result['rc'], 'Failed '+name)

    def stage(name):
        print('Checking', name, flush=True)
        require(sha(exe) == binary, 'Binary changed')
        cmd = [sys.executable,'-B',str(Path(__file__).with_name('global_closeup_stitch.py')),name,
               '--out',str(folder),'--exe',str(exe),'--trial','assembly','--threads',str(threads)]
        subprocess.run(cmd, cwd=ROOT, check=True)

    extra = [survey] if supplement else []
    if pivots:
        probe = 'trim-pivots' if trim_seams else 'island-pivots' if islands else 'front-pivots' if fronts else 'spread-pivots' if spread else 'angle-pivots' if angles else 'pivots'
        if fit_joints:
            probe = 'small-pivots' if small_pieces else 'refit-whole' if refit_whole else 'fit-joints'
        if pair_edges:
            probe = 'pair-small' if small_pieces else 'pair-edges'
        if portion_support:
            probe = 'portion-'+probe
        if receiver_fits:
            probe = 'receiver-'+probe
        native('pivots', [probe, source, prior, folder, threads, *extra], folder, parent)
        if direct_limit:
            # Append after ordinary poses so that proposal numbers survive.
            # Each alternative passes the same serial collision checks.
            from global_closeup_direct_rims import rank, append_direct
            extra_dir=folder/'direct'
            extra_dir.mkdir()
            native('physical', ['physical-links', source, prior, extra_dir, threads], extra_dir, parent)
            targets=extra_dir/'targets'
            chosen=rank(control,None,extra_dir,targets,direct_limit)
            if chosen['receivers']:
                native('guided', ['direct-pivots', source, prior, extra_dir, threads, targets/'pairs.csv', *extra],
                       extra_dir, parent)
            if group_minimum:
                from global_closeup_group_rims import prepare
                other=extra_dir/'groups'
                summary=prepare(control,extra_dir,other,group_minimum)
                if summary['directed']:
                    native('groups', ['group-pivots',source,prior,other,threads,other/'pairs.csv',*extra],
                           other,parent)
            append_direct(folder,chosen,binary,prior,direct_limit,group_minimum)
    operation = 'relay' if relay else 'pivot-join' if pivots else 'gather' if gather else 'extend'
    if separate:
        operation = 'refit-chain' if refit_chain else 'release-corners'
    if detach:
        operation = 'main-chains' if main_chains else 'follow' if follow else 'detach'
    if count_groups:
        operation = 'explore' if explore else 'count-groups'
    if islands:
        operation = 'try-islands' if allow_empty else 'explore-islands' if explore else 'islands'
    if reroute:
        operation = 'try-branches' if allow_empty else 'branch-islands'
    if isolate_main:
        operation = 'isolate-'+operation
    if small_pieces:
        operation = 'small-'+operation
    if groups_first:
        operation = 'groups-'+operation
    if group_cuts:
        native('clip',['install-group-cuts',source,prior,group_cuts,folder,threads],folder,parent)
        require(checked_projections(control,out,group_cuts)==rim_proof,'Changed projected cuts')
    elif finish_rims:
        native('clip', ['install-rims',source,prior,finish_rims/'two_sided',finish_rims/'rigid',folder,threads],folder,parent)
    else:
        native('clip', [operation, source, prior, folder, threads, *extra], folder, parent)
    if supplement:
        require(supplement == checked_supplement(control, out, survey), 'Scan changed while fitting')
    empty = folder/'no_landings.json'
    if allow_empty and empty.is_file():
        require(read(empty)['attachments']==0 and not (folder/'landings.bin').exists(),
                'Inconsistent empty selection')
        save(out/'unchanged.json',dict(reason='no disjoint additions', evidence='partition/no_landings.json',
                                       sha256=sha(empty), parent=sha(control/'result.json')))
        return
    inherit(prior, folder)
    bindings = ('components.bin','halfedges.bin','face_component.i32','matches.bin','profiles.bin',
                'excluded.i32','clips.csv','partition.json','split_corners.u32','split_diagonals.i32',
                'connections.bin','landings.bin','ancestor.i32')
    if finish_rims or group_cuts:
        bindings+=('rim_delta.csv',)
        movement=(recheck_inherited if group_cuts else recheck)(prior,folder,rim_proof)
        save(out/'rim_checks.json',movement)
    if pivots:
        bindings += ('pivots.bin','pivots.csv')
    if detach:
        bindings += ('detached.i32',)
    if isolate_main:
        bindings += ('isolated.i32',)
    if count_groups:
        bindings += ('openings.csv','routes.csv')
    if reroute:
        bindings += ('branch_search.csv',)
    info['cut'] = dict(prior=info['cut']['prior'], extended=str(prior), keep_faces=True, exact_pack=True,
                       bindings={k:storage.identity((folder/k).stat()) for k in bindings})
    save(folder/'source.json',info)
    stage('ledger')
    native('stitch', ['landings', source, prior, trial], trial, folder)
    proposed = audit_cuts(trial,True)
    save(trial/'provisional.json',proposed)
    require(not proposed['rollback_required'], 'A proposed attachment did not qualify')
    stage('atlas')
    score = read(trial/'score.json')
    if allow_empty and not score['cuts']['rollback_required'] and (
            score['retention']['credited_pixels'] == old['score']['retention']['credited_pixels']):
        save(out/'unchanged.json',dict(reason='no additional credit', evidence='partition/assembly/score.json',
                                       sha256=sha(trial/'score.json'), parent=sha(control/'result.json')))
        return
    require(not score['cuts']['rollback_required'] and
            score['retention']['credited_pixels'] > old['score']['retention']['credited_pixels'],
            'No verified increase in recovery')
    if finish_rims or group_cuts:
        check=read(trial/'result/rim_validation.json')
        if group_cuts:
            require(check['touched_faces']==read(prior/'result/rim_validation.json')['touched_faces'],
                    'Changed affected face count')
        require(check['shifted_vertices']==movement['shifted_vertices'] and
                bool(check['touched_faces'])==bool(movement['shifted_vertices']) and
                check['max_distortion']<=.10000001 and not check['flat_overlaps'],'Unverified local correction')
    save(out/'history_check.json',verify_history(prior, trial, survey, count_groups))
    if reroute:
        from global_closeup_branches import branch_history
        save(out/'branch_check.json',branch_history(folder,np.fromfile(trial/'map.bin',MAP),
                                                   read(out/'history_check.json')['counted_groups']))
    if trim_seams:
        from global_closeup_seam_cuts import verify_campaign_trims
        save(out/'seam_cuts.json',verify_campaign_trims(prior,trial))
    def recovered(path):
        with (path/'result/recoveries.csv').open() as f:
            result = {}
            for row in csv.DictReader(f):
                key = row['strip_index']
                result[key] = result.get(key, 0)+int(row['credited_pixels'])
            return result
    after = recovered(trial)
    require(all(after.get(k, 0) >= v for k,v in recovered(prior).items()), 'An original strip lost credit')
    stage('audit')
    audit = trial/'validation/audit.json'
    status = read(audit)
    require(not status['out_of_band_faces'] and not status['incident'] and not status['remaining_conflicts'],
            'Extension failed geometry checks')
    proof = verify_trial(trial)
    save(out/'source_readback.json',proof)
    save(out/'result.json',dict(sheet=old['sheet'], input_hash=old['input_hash'], source=str(source),
        atlas=str(trial), control=old['score']['retention'], retains_source=True, geometry_only=True,
        source_readback=proof, score=score, validation=dict(path=str(audit),sha256=sha(audit),
        counts=status,auditor=binary),
        **({'terminal_rims':dict(checks=sha(out/'rim_checks.json'),audit=sha(trial/'result/rim_validation.json'))}
           if finish_rims or group_cuts else {})))
    print('Certified',score['retention'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--control',required=True,type=Path)
    p.add_argument('--exe',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--threads',type=int,default=12,choices=range(1,65))
    p.add_argument('--group-cuts',type=Path,help='Test measured portions on a verified corrected mesh')
    p.add_argument('--finish-rims',type=Path,help='Finish on the recorded rigid and two-sided direct offers, including corrected UVs')
    p.add_argument('--gather',action='store_true',help='Also join undersized neighbours that qualify together')
    p.add_argument('--pivots',action='store_true',help='Refit contact poses and allow whole and partial placements together')
    p.add_argument('--relay',action='store_true',help='Also use exposed edges of transferred pieces in later rounds')
    p.add_argument('--release-corners',action='store_true',help='Separate point contacts while preserving every original triangle')
    p.add_argument('--refit-chain',action='store_true',help='Retry undersized chains against their actual destination contours')
    p.add_argument('--rescan',type=Path,help='Append a verified scan of the remaining edges and refit chains')
    p.add_argument('--detach',action='store_true',help='Fit unqualified groups on separate pages, retaining all original faces')
    p.add_argument('--follow',action='store_true',help='Retry blocked links on the actual transferred contour of a fragment')
    p.add_argument('--angles',action='store_true',help='Fit an additional measured pose on either side of an overlapping seam')
    p.add_argument('--allow-empty',action='store_true',help='Record a completed island search with no improvement and retain its parent')
    p.add_argument('--isolate-main',action='store_true',help='Give a qualifying receiver its own page if it shares space with loose pieces')
    p.add_argument('--groups-first',action='store_true',help='Try new qualifying groups before attachments to main sheets. Includes --reroute')
    p.add_argument('--group-minimum',type=int,default=0,help='Also fit ordered pairs of small pieces with at least this many total pixels. Use with --direct-limit.')
    p.add_argument('--direct-limit',type=int,default=0,help='Try additional constrained poses for up to this many high-area donors per step')
    p.add_argument('--receiver-fits',action='store_true',help='Refit blocked pairs against the installed surface. Includes --refit-whole')
    p.add_argument('--portion-support',action='store_true',help='Apply short seam limits to the actual transferred portion. Includes --refit-whole')
    p.add_argument('--pair-edges',action='store_true',help='Also try disjoint matches on contested rims. Includes --refit-whole')
    p.add_argument('--small-pieces',action='store_true',help='Include islands and cuts below 256 pixels with measured seam support. Includes --refit-whole')
    p.add_argument('--refit-whole',action='store_true',help='Retry earlier whole placements using unoccupied edge pairs. Includes --fit-joints')
    p.add_argument('--fit-joints',action='store_true',help='Fit both links of a missed seam together. Includes --trim-seams')
    p.add_argument('--reroute',action='store_true',help='Search alternative growth sequences for failed groups. Includes --islands and --explore')
    p.add_argument('--trim-seams',action='store_true',help='Keep donor faces that block a proposed seam on the original page. Includes --islands')
    p.add_argument('--islands',action='store_true',help='Refit disconnected islands from the same page with independent UV and seam checks')
    p.add_argument('--fronts',action='store_true',help='Also test paired hinge fits and distinct contact locations on a blocked rim')
    p.add_argument('--spread',action='store_true',help='Keep up to four more distinct measured rotations on obstructed rims')
    p.add_argument('--main-chains',action='store_true',help='Follow newly attached edges on existing qualifying groups, within the same six rounds')
    p.add_argument('--count-groups',action='store_true',help='Use exact grid counts before deciding whether a group qualifies')
    p.add_argument('--explore',action='store_true',help='Try alternate growth orders and count near-threshold groups on the actual grid')
    args=p.parse_args()
    extend(args.control.resolve(strict=True),args.out.resolve(),args.exe.resolve(strict=True),args.threads,
           args.gather,args.pivots,args.relay,args.release_corners,args.refit_chain,args.rescan,args.detach,args.follow,args.angles,args.main_chains,args.explore,args.count_groups,args.spread,args.fronts,args.islands,allow_empty=args.allow_empty,trim_seams=args.trim_seams,reroute=args.reroute,fit_joints=args.fit_joints,isolate_main=args.isolate_main,refit_whole=args.refit_whole,small_pieces=args.small_pieces,pair_edges=args.pair_edges,groups_first=args.groups_first,portion_support=args.portion_support,receiver_fits=args.receiver_fits,direct_limit=args.direct_limit,group_minimum=args.group_minimum,finish_rims=args.finish_rims,group_cuts=args.group_cuts)
