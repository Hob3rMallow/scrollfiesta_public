"""Classify uncredited original pixels by unused seam support and remaining depth."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import struct

import numpy as np

from global_closeup import read, require, save, sha
from global_closeup_metrics import ISLAND, MAP
from global_closeup_score import rows


# Highest applicable category wins, including across alternate claims.
LEVELS = ('no_two_link_fit', 'edges_in_use', 'small_or_same_frame',
          'fragment_at_limit', 'main_at_limit', 'fragment_open', 'main_open', 'recovered')


def proposals(folder):
    # Binary LinkRecord followed by Joint[count]. Preserve each candidate
    # as a unit. Two incompatible single-link poses cannot support a join.
    for name in ('diagnostic.bin', 'proposals.bin'):
        data = (folder/name).read_bytes()
        offset = 0
        while offset < len(data):
            a,b,count = struct.unpack_from('<ii64xQ',data,offset)
            offset += 80
            require(0 < count <= (len(data)-offset)//40, 'Incomplete proposal')
            yield a,b,[struct.unpack_from('<i',data,offset+40*k)[0] for k in range(count)]
            offset += 40*count


def reachability(mapping,islands,qualified,routes):
    """Optimistic whole-island mass, respecting the six-round height of a chain.

    At its original location a component can use every member's edges. On
    arrival only the transferred island can carry another edge. Every
    receiver gets the benefit of all compatible poses simultaneously here.
    """
    starts=defaultdict(list)
    root=mapping['root']
    for a in routes:
        starts[int(root[a])].append(a)
    area=np.bincount(root, weights=islands['pixels'], minlength=len(root)).astype(np.int64)
    depth=mapping['depth'].tolist()
    pixels=islands['pixels'].tolist()
    # 1 = secondary donor, 2 = possible centre, 3 = reachable from a main.
    paths=np.zeros(len(root),'u1')
    centres=np.zeros(len(root),bool)
    counts=Counter()
    for r,members in starts.items():
        if not qualified[r] and area[r]>=250000:
            continue
        wave=[[] for _ in range(7)]
        for a in members:
            wave[depth[a]].append(a)
        seen=set()
        total=int(area[r])
        for level in range(6):
            for a in wave[level]:
                for b in routes.get(a,()):
                    if b in seen or root[b]==r:
                        continue
                    # A first visit in this level order gives the minimum
                    # possible depth. Opposite directions cannot double-count b.
                    seen.add(b)
                    total+=pixels[b]
                    wave[1+max(level,depth[b])].append(b)
        if qualified[r]:
            counts['existing_receivers']+=1
            for b in seen:
                paths[b]=3
        elif total>=250000:
            counts['potential_centres']+=1
            centres[r]=True
            for b in seen:
                if not paths[b]:
                    paths[b]=1
        else:
            counts['insufficient_centres']+=1
    paths=np.maximum(paths,2*centres[root].astype('u1'))
    return paths,counts


def classify(folder, mapping, islands, qualified, small_pieces=False):
    root = mapping['root']
    levels = np.zeros(len(root),'u1')
    levels[qualified[root]] = len(LEVELS)-1
    half = np.memmap(folder/'halfedges.bin',mode='r',dtype='<i4').reshape(-1,3)
    matches = np.memmap(folder/'matches.bin',mode='r',dtype='<i4').reshape(-1,6)[:,:2]
    profiles = np.memmap(folder/'profiles.bin',mode='r',dtype='u1').reshape(-1,16)
    joints = np.fromfile(folder/'assembly/joints.bin','<i4').reshape(-1,12)[:,2]
    require(len(matches)==len(profiles) and np.all((joints>=0)&(joints<len(matches))),
            'Missing seam evidence')
    occupied = np.zeros(len(half),bool)
    occupied[matches[joints]] = True
    require(occupied.sum()==2*len(joints), 'Installed edge reused')
    depth,frame,pixels = mapping['depth'],mapping['frame'],islands['pixels']
    counts = Counter()
    routes = defaultdict(set)
    for a,b,links in proposals(folder):
        if len(links)<2 or root[a]==root[b] or (qualified[root[a]] and qualified[root[b]]):
            continue
        free = set()
        for k in links:
            require(0<=k<len(matches) and profiles[k,0]>0 and profiles[k,0]==profiles[k,1],
                    'Invalid supporting measurement')
            u,v = matches[k]
            require((half[u,2],half[v,2]) in ((a,b),(b,a)), 'Mismatched edge pair')
            if occupied[u] or occupied[v]:
                continue
            require(u not in free and v not in free, 'Boundary repeated within a fitted pose')
            free.update((u,v))
        counts['fits']+=1
        counts['at_least_two_unused']+=int(len(free)>=4)
        for x,y in ((a,b),(b,a)):
            if qualified[root[x]]:
                continue
            if len(free)<4:
                level=1
            elif frame[x]==frame[y] or pixels[x]>=250000 or (not small_pieces and pixels[x]<256):
                level=2
            elif max(depth[x],depth[y])>=6:
                level=4 if qualified[root[y]] else 3
            else:
                level=6 if qualified[root[y]] else 5
                routes[y].add(x)
            levels[x]=max(level,levels[x])
    return levels,counts,routes


def examine(trial,out):
    folder=trial.parent
    require(trial.name=='assembly' and not out.exists(), 'Need an assembly and a fresh report path')
    status=read(trial/'validation/audit.json')
    require(not any(status[k] for k in ('remaining_conflicts','incident','out_of_band_faces')),
            'Need a clean triangle audit')
    score=read(trial/'score.json')
    mapping=np.fromfile(trial/'map.bin',MAP)
    islands=np.fromfile(folder/'components.bin',ISLAND)
    require(len(mapping)==len(islands) and mapping['depth'].max()<=6,'Invalid placement')
    qualified=np.zeros(len(mapping),bool)
    for r in rows(trial/'result/components.csv'):
        qualified[int(r['component'])]=bool(int(r['qualified']))
    job=folder.parent/'campaign.json'
    small_pieces=job.exists() and bool(read(job).get('small_pieces'))
    levels,counts,routes=classify(folder,mapping,islands,qualified,small_pieces)
    reach,starts=reachability(mapping,islands,qualified,routes)
    totals=Counter()
    names=('below_threshold','donor_to_small','centre','through_main')
    secondary=Counter()
    for r in rows(folder/'claims.csv'):
        candidates=[int(r['component']),*map(int,r['alternatives'].split())]
        label=LEVELS[max(levels[x] for x in candidates)]
        totals[label]+=int(r['pixels'])
        if label=='fragment_open':
            secondary[names[max(reach[x] for x in candidates)]]+=int(r['pixels'])
    missing=sum(int(r['covered'])-int(r['mapped']) for r in rows(folder/'availability.csv'))
    expected=score['retention']
    require(totals['recovered']==expected['credited_pixels'] and
            sum(totals.values())+missing-totals['recovered']==expected['remaining_original_tray_pixels'],
            'Original material did not reconcile')
    require(sum(secondary.values())==totals['fragment_open'],'Fragment counts disagree')
    summary=dict(score=sha(trial/'score.json'),fits=dict(counts),unmapped=missing,
                 small_pieces=small_pieces,
                 pixels={k:totals[k] for k in LEVELS},
                 sources=dict(starts),fragment_open={k:secondary[k] for k in names},
                 reachability='Optimistic chain reach on those same fits. Counts each island once. '
                              'Allows all neighbours of a root and all contacts on a transferred piece. '
                              'Excludes future searches and ignores competing donors and cuts.',
                 scope='Direct transfers of mapped islands using the current whole and partial fits. '
                       'Open means two edges per side are unused and depth remains. '
                       'Size, competition, seam collisions and final certification can still prevent recovery. '
                       'The separate fragment breakdown includes indirect growth.')
    save(out,summary)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--atlas',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    args=p.parse_args()
    print(examine(args.atlas.resolve(strict=True),args.out.resolve()))
