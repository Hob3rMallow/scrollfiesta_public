"""Check a certified continuation against its parent and attribute new credit once."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path
import struct

import numpy as np

from global_closeup import read, require, save, sha
from global_closeup_compare_extensions import credits, records, validate
from global_closeup_extend import verify_corner_profiles, verify_history
from global_closeup_metrics import ISLAND, MAP
from global_closeup_score import rows


def options(folder, main):
    # Compare paths that led directly to a qualified sheet, excluding
    # simultaneous attempts to form a separate group from small pieces.
    levels = ('occupied', 'no_link', 'locked_to_main', 'corner_only', 'small', 'measured')
    offers = Counter()
    best = {}
    next_ids = defaultdict(set)
    for r in rows(folder/'openings.csv'):
        a, b = int(r['anchor']), int(r['donor'])
        if main[a]:
            v = r['verdict']
            offers[v] += 1
            best[b] = max(best.get(b, 0), levels.index(v))
        else:
            next_ids[a].add(int(r['proposal']))
    return dict(offers=offers, best_by_donor=Counter(levels[k] for k in best.values())), next_ids


def onward(prior, folder, candidates, parents, ancestor, occupied):
    """Count pairs of free witnesses remaining on the portion that actually moved."""
    wanted = defaultdict(set)
    for donor in parents:
        for k in candidates[donor]:
            wanted[k].add(donor)
    found = Counter()
    if wanted:
        boundary = np.memmap(folder/'halfedges.bin', mode='r', dtype='<i4').reshape(-1, 3)
        matches = np.memmap(folder/'matches.bin', mode='r', dtype='<i4').reshape(-1, 6)
        tables = (prior.parent/'diagnostic.bin', prior.parent/'proposals.bin', folder/'pivots.bin')
        for k, (a, b, n, buf) in enumerate(chain.from_iterable(map(records, tables))):
            if k not in wanted:
                continue
            for source in wanted.pop(k):
                require(source in (a,b), 'Unrelated offer in continuation')
                carried = free = 0
                for j in range(n):
                    ix, = struct.unpack_from('<i', buf, 80+40*j)
                    require(0 <= ix < len(matches), 'Missing match')
                    u, v = matches[ix,:2]
                    left, right = boundary[u,2], boundary[v,2]
                    require({ancestor[left],ancestor[right]} == {a,b}, 'Contact changed islands')
                    if parents[source] in (left, right):
                        carried += 1
                        free += int(u not in occupied and v not in occupied)
                found['offers'] += 1
                found['two_on_moved_piece'] += int(carried >= 2)
                found['two_still_unused'] += int(free >= 2)
            if not wanted:
                break
        require(not wanted, 'Opening points past end of proposals')
    return found


def carried_edges(clips, landings, folder, original, joints, matches):
    """Expose exact installed links for each later hop onto a pre-existing sheet."""
    boundaries = np.memmap(folder/'halfedges.bin',mode='r',dtype='<i4').reshape(-1,3)
    offset = 0
    arrivals = {}
    paths = []
    for row, step in zip(clips,landings,strict=True):
        donor, anchor, _, depth = map(int, step[8:])
        child = int(row['new_donor'])
        receiver = int(row['new_anchor'])
        count = int(row['links'])
        selected = joints[offset:offset+count]
        offset += count
        if original[anchor]:
            arrivals[donor] = (child, depth, anchor, 1)
        elif anchor in arrivals:
            parent, level, start, distance = arrivals[anchor]
            require(parent==receiver and level<depth<=6, 'Wrong carried portion or round')
            ends = matches[selected,:2]
            owners = boundaries[ends,2]
            require(len(selected)==count>=2 and len(np.unique(ends))==2*count and
                    np.all(np.sort(owners,axis=1)==sorted((child,parent))),
                    'Carried attachment used edges on another piece')
            edge_ids = ends[owners==parent]
            paths.append(dict(start=start, previous_donor=anchor, moved_child=parent,
                              next_donor=donor, next_child=child, hop=distance+1,
                              prior_round=level, final_round=depth, matches=selected.tolist(),
                              carried_edges=edge_ids.tolist()))
            arrivals[donor] = (child,depth,start,distance+1)
    require(offset==len(joints), 'Support runs past the recorded joints')
    return paths


def attribute(folder, ancestor, old_main, new_main, tags):
    # Exact claim groups are disjoint in the ledger. A group that could
    # already qualify through any owner does not increase the score.
    counted = Counter()
    per_strip = Counter()
    for r in rows(folder/'claims.csv'):
        ids = [int(r['component']), *map(int, r['alternatives'].split())]
        if any(old_main[ancestor[i]] for i in ids):
            continue
        who = {tags.get(i, 'new_group') for i in ids if new_main[i]}
        if not who:
            continue
        amount = int(r['pixels'])
        counted[who.pop() if len(who)==1 else 'shared'] += amount
        per_strip[int(r['strip'])] += amount
    return counted, per_strip


def island_joins(prior, trial, cuts):
    """Trace joins between independent components of one old section or page."""
    original = np.fromfile(prior.parent/'components.bin', ISLAND)
    old = np.fromfile(prior/'map.bin', MAP)
    new = np.fromfile(trial/'map.bin', MAP)
    released = set(np.fromfile(trial.parent/'detached.i32','<i4'))
    moved = {}
    entries = []
    for row in cuts:
        a,b,c,d = (int(row[k]) for k in ('anchor','donor','new_anchor','new_donor'))
        same_page = old['frame'][a] == old['frame'][b]
        same_section = original['section'][a] == original['section'][b]
        if same_page or same_section:
            require(old['root'][a]!=old['root'][b] and new['root'][c]==new['root'][d],
                    'Disconnected islands failed to join')
            if same_page:
                require((a in moved and moved[a]==c) or old['root'][a] in released,
                        'Old page reused without releasing or transferring the anchor')
            entries.append(dict(anchor=a, donor=b, receiver=c, child=d, group=int(new['root'][d]),
                                same_page=bool(same_page), same_section=bool(same_section),
                                onward=a in moved, links=int(row['links']),
                                transferred=int(row['new_donor_pixels'])))
        moved[b]=d
    return dict(same_page=sum(x['same_page'] for x in entries),
                same_section=sum(x['same_section'] for x in entries),
                distinct_groups=len({x['group'] for x in entries}), attachments=entries)


def check(run):
    job = read(run/'campaign.json')
    parent = Path(job['control'])
    trial, prior = validate(run), validate(parent)
    folder = trial.parent
    require(job['old_score'] == sha(prior/'score.json') and job['old_result'] == sha(parent/'result.json')
            and job['placement'] == sha(prior/'map.bin') and job['seams'] == sha(prior/'joints.bin')
            and job['follow'], 'Different starting point')
    survey = job.get('supplement')
    scan = Path(survey['path']) if survey else None
    if scan:
        require(survey['receipt']==sha(scan/'rescan.json'), 'Changed scan receipt')
    counted = job.get('count_groups') or job.get('explore',False)
    verified = verify_history(prior,trial,scan,counted)
    saved = read(run/'history_check.json')
    require({k:verified[k] for k in saved} == saved, 'History changed')

    def active(path):
        roots = [int(r['component']) for r in rows(path/'result/components.csv') if int(r['qualified'])]
        return np.isin(np.fromfile(path/'map.bin', MAP)['root'], roots)

    old_main, new_main = active(prior), active(trial)
    ancestor = np.fromfile(folder/'ancestor.i32','<i4')
    search, candidates = options(folder,old_main)
    joints = np.fromfile(trial/'joints.bin','<i4').reshape(-1,12)[:,2]
    matches = np.memmap(folder/'matches.bin',mode='r',dtype='<i4').reshape(-1,6)
    first = (prior.parent/'profiles.bin').stat().st_size//16
    offset = verified['kept_joints']
    threshold = read(folder/'partition.json')['inherited_cuts']
    landings = np.fromfile(folder/'landings.bin','<i4').reshape(-1,12)
    remaining = list(rows(folder/'clips.csv'))[threshold:]
    carried_paths = carried_edges(remaining, landings, folder, old_main, joints[offset:], matches)
    require(len(carried_paths)==verified['landings']['through_donors_to_main'], 'Missing carried route')
    usage, tags, parents, depths = Counter(), {}, {}, Counter()
    for row, placed in zip(remaining, landings, strict=True):
        size = int(row['links'])
        ids = joints[offset:offset+size]
        offset += size
        count = int((ids >= first).sum())
        kind = 'prior_only' if not count else 'all_new' if count == size else 'mixed'
        usage[kind] += 1
        donor, anchor, _, depth = map(int, placed[8:])
        child = int(row['new_donor'])
        tags[child] = kind
        if old_main[anchor]:
            depths[depth] += 1
            if depth < 6:
                parents[donor] = child
    require(usage['mixed']+usage['all_new']==verified['edge_usage']['using_rescan'], 'Rescan count differs')
    occupied = set(matches[joints,:2].ravel())
    carried = onward(prior,folder,candidates,parents,ancestor,occupied)
    gains, by_strip = attribute(folder,ancestor,old_main,new_main,tags)
    before, after = credits(prior), credits(trial)
    require(not (before-after) and after-before == by_strip, 'Per-strip claim attribution differs')
    deferred = {}
    if job.get('reroute'):
        from global_closeup_branches import branch_history
        deferred['branch_search']=branch_history(folder,np.fromfile(trial/'map.bin',MAP),verified['counted_groups'])
    if job.get('trim_seams'):
        from global_closeup_seam_cuts import verify_trims
        base = Path(read(folder/'source.json')['parent'])
        deferred['seam_cuts']=verify_trims(base,prior,trial,remaining)
    return dict(control=job['old_score'], score=sha(trial/'score.json'), audit=verified['landings'],
                search=search, direct_depth=depths, onward=carried, attachment_support=usage,
                installed_corners=verify_corner_profiles(trial, joints), groups=verified['counted_groups'],
                credited=gains, gained=sum(gains.values()), improved=len(by_strip),
                **deferred, **(dict(carried_paths=carried_paths) if carried_paths else {}),
                **(dict(island_joins=island_joins(prior,trial,remaining)) if job.get('islands') else {}),
                note='Attribution describes the links used by each new donor. It does not measure the effect of removing an observation.')


def same_matches(plain, explored):
    # Cutting changes the half-edge numbering, and can exchange the two
    # ends of a match. Compare the measured values and the original island
    # pair at each fixed profile ID, never the two local edge numbers.
    def index(folder):
        matches = np.memmap(folder/'matches.bin', mode='r', dtype='<i4').reshape(-1,6)
        edges = np.memmap(folder/'halfedges.bin', mode='r', dtype='<i4').reshape(-1,3)
        ancestor = np.fromfile(folder/'ancestor.i32','<i4')
        def batch(start):
            m = matches[start:start+262144]
            require(m[:,:2].min()>=0 and m[:,:2].max()<len(edges), 'Invalid matched edge')
            owners = edges[m[:,:2],2]
            require(owners.min()>=0 and owners.max()<len(ancestor), 'Invalid matched island')
            return np.sort(ancestor[owners],axis=1), m[:,2:]
        return len(matches), batch
    n, left = index(plain)
    m, right = index(explored)
    require(n==m, 'Different measurement counts')
    for start in range(0,n,262144):
        a, x = left(start)
        b, y = right(start)
        require(np.array_equal(a,b) and np.array_equal(x,y), 'Changed measurement or endpoint owner')
    return n


def compare_routes(plain, explored):
    """Isolate changes to group selection on unchanged inputs and offers."""
    left, right = read(plain/'campaign.json'), read(explored/'campaign.json')
    require(not (left.get('explore') or left.get('count_groups')) and
            (right.get('explore') or right.get('count_groups')) and left['main_chains'],
            'Need one ordinary and one exact-count main-chain run')
    for key in ('control', 'old_result', 'old_score', 'contract', 'placement', 'seams', 'openings',
                'whole', 'supplement', 'angles', 'main_chains', 'follow', 'detach', 'refit_chain'):
        require(left[key]==right[key], 'Changed control or search inputs: '+key)
    first, second = validate(plain), validate(explored)
    hashes = {}
    matched = same_matches(first.parent, second.parent)
    for name in ('pivots.csv','pivots.bin','openings.csv','profiles.bin'):
        hashes[name] = sha(first.parent/name)
        require(hashes[name]==sha(second.parent/name), 'Changed offer or measurement: '+name)
    base, trial = check(plain), check(explored)
    history = read(explored/'history_check.json')
    report = trial['groups']
    require(report and len(report)==len({row['component'] for row in report}),
            'Missing or duplicate group counts')
    older, newer = credits(first), credits(second)
    added, lost = newer-older, older-newer
    gain = sum(added.values())-sum(lost.values())
    require(gain==trial['gained']-base['gained'], 'Net gain differs from the source tally')
    offers = sum(1 for _ in rows(first.parent/'openings.csv'))
    retries = Counter()
    for r in rows(second.parent/'routes.csv'):
        if int(r['policy']) or int(r['skip'])>=0:
            retries['attempts'] += 1
            retries['accepted'] += int(r['accepted'])
    require(retries['accepted']==sum(row['order']!='original' for row in report), 'Retry count differs')
    return dict(control=base['control'], plain=base, explored=trial, offers=offers, hashes=hashes, matched=matched,
                history=history['after'], attempts=retries['attempts'], accepted=retries['accepted'],
                below_old_margin=sum(r['inside_buffer'] for r in report),
                gained=sum(added.values()), lost=sum(lost.values()), improved=len(added), declined=len(lost),
                net=gain, note='Each run starts from the same parent. Only the per-strip difference compares these siblings.')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--compare-plain', type=Path, help='Compare an explored campaign to a control with the same offers')
    args = parser.parse_args()
    require(not args.out.exists(), 'Need a fresh report destination')
    result = (compare_routes(args.compare_plain,args.campaign) if args.compare_plain else check(args.campaign))
    save(args.out,result)
    print(result)
