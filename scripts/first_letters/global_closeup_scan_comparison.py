"""Compare a matched island search with and without additional CT profiles."""
import argparse
from pathlib import Path
import numpy as np

from global_closeup import read, require, save, sha
from global_closeup_compare_extensions import credits, validate
from global_closeup_metrics import ISLAND, MAP
from global_closeup_mode import select_recovery


def primary_vertices(trial):
    """Undo UV seam splits using the certified face-corner ledger."""
    mesh = trial/'result/global_surface.vmesh'
    nv, nf = map(int, np.fromfile(mesh, '<u8', 2, offset=24))
    corners = np.fromfile(trial.parent/'split_corners.u32', '<u4')
    faces = np.memmap(mesh, '<i4', mode='r', offset=64+28*nv, shape=(3*nf,))
    require(not len(corners) or int(corners.max()) < len(faces), 'Unknown split corner')
    second = np.unique(faces[corners])
    proof = read(trial.parents[1]/'result.json')['source_readback']
    require(len(second) == proof['boundary_vertices'] == nv-proof['source_vertices'] and
            (not len(second) or (second.min() > 0 and second.max() < nv and np.all(np.diff(second)>1))),
            'Invalid secondary vertex IDs')
    # Each split makes a single adjacent copy. Both UV vertices map
    # to the same source ID. Reindexing never changes the face order.
    return second


def boundary(trial, parent=False):
    second = primary_vertices(trial)
    folder = trial.parent
    edges = np.memmap(folder/'halfedges.bin', '<i4', mode='r').reshape(-1,3)
    ancestors = None if parent else np.fromfile(folder/'ancestor.i32', '<i4')
    def lookup(records):
        ids = records[:,:2]
        require(ids.min()>=0 and ids.max()<len(edges), 'Unknown measured half-edge')
        v = edges[ids]
        require(v.min()>=0, 'Negative endpoint or island')
        if ancestors is not None:
            v[:,:,2] = ancestors[v[:,:,2]]
        v[:,:,:2] -= np.searchsorted(second,v[:,:,:2],side='right').astype('<i4')
        return v
    return lookup


def key(records):
    a, b = records[:,:2].T
    return (np.minimum(a,b).astype('<i8')<<32) | np.maximum(a,b)


def check_inputs(prior, plain, scanned, survey):
    """Check the directed physical edges and the exact measurement bits at every ID."""
    def table(path):
        require(path.stat().st_size % 24 == 0, 'Incomplete matches')
        return np.memmap(path, '<i4', mode='r').reshape(-1,6)
    before, left, right = (table(t.parent/'matches.bin') for t in (prior, plain, scanned))
    extra = table(survey/'new_matches.bin')
    require(len(before)==len(left) and len(right)==len(left)+len(extra), 'Unexpected match count')
    source, baseline, candidate = boundary(prior,True), boundary(plain), boundary(scanned)
    def same(block, stored, original, rebuilt):
        require(np.array_equal(block[:,2:],stored[:,2:]), 'Changed match fields')
        result = rebuilt(stored)
        require(np.all(np.all(original==result,axis=(1,2)) | np.all(original==result[:,::-1],axis=(1,2))),
                'Match moved to a different physical edge or island')
    for start in range(0,len(before),262144):
        subset = slice(start,min(start+262144,len(before)))
        block = before[subset]
        original = source(block)
        same(block,left[subset],original,baseline)
        same(block,right[subset],original,candidate)
    ends = source(extra)
    same(extra,right[len(before):],ends,candidate)
    unique = np.unique(key(extra))
    require(len(unique)==len(extra) and not np.isin(key(before),unique).any(), 'Repeated edge pair')
    prior_ids = np.fromfile(prior/'joints.bin','<i4').reshape(-1,12)[:,2]
    require(not np.isin(extra[:,:2],before[prior_ids,:2]).any(), 'Probe on an occupied edge')
    a,b = ends[:,:,2].T
    parts = np.fromfile(prior.parent/'components.bin',ISLAND)
    places = np.fromfile(prior/'map.bin',MAP)
    require(np.all((a<b) & (places['root'][a]!=places['root'][b])) and
            np.all(places['depth'][ends[:,:,2]]<6), 'Invalid physical group or depth')
    section = parts['section'][a]==parts['section'][b]
    page = places['frame'][a]==places['frame'][b]
    probes = np.fromfile(survey/'new_profiles.bin','u1').reshape(-1,16)
    clear = (probes[:,0]>0) & (probes[:,0]==probes[:,1])
    joints = np.fromfile(scanned/'joints.bin','<i4').reshape(-1,12)[:,2]
    installed = joints[joints>=len(before)]-len(before)
    require(clear[installed].all() and len(np.unique(installed))==len(installed), 'Invalid new joint')
    def counts(ids):
        return dict(total=len(ids),same_section=int(section[ids].sum()),same_page=int(page[ids].sum()),
                    either=int((section[ids]|page[ids]).sum()),oblique=int((extra[ids,5].view('<f4')<.38).sum()))
    return dict(previous=len(before),measured=counts(np.arange(len(extra))),
                clear=counts(np.flatnonzero(clear)),installed=counts(installed))


def compare(plain, scanned):
    left, right = (read(run/'campaign.json') for run in (plain,scanned))
    require(left['supplement'] is None and right['supplement'] and
            dict(left,supplement=right['supplement'])==right, 'Search inputs differ beyond the extra profiles')
    parent = Path(left['control'])
    survey = Path(right['supplement']['path'])
    radius = read(survey/'rescan.json')['radius']
    digest = left['binary']
    require(sha(Path(left['executable']))==digest and
            select_recovery(parent,plain,digest)[0]==plain and
            select_recovery(parent,scanned,digest,survey,radius)[0]==scanned,'Unverified sibling run')
    prior, a, b = map(validate,(parent,plain,scanned))
    evidence = check_inputs(prior,a,b,survey)
    hist = read(scanned/'history_check.json')
    require(evidence['installed']['total']==hist['additional_joints_from_rescan'] and
            evidence['measured']['total']==hist['additional_profiles'],'Different profile counts')
    base, first, last = map(credits,(prior,a,b))
    added, lost = last-first, first-last
    return dict(parent=sha(prior/'score.json'),plain=sha(a/'score.json'),scanned=sha(b/'score.json'),
                executable=digest,receipt=right['supplement']['receipt'],evidence=evidence,
                plain_gain=sum((first-base).values()),scan_gain=sum((last-base).values()),
                improved=len(added),declined=len(lost),added=sum(added.values()),lost=sum(lost.values()),
                net=sum(added.values())-sum(lost.values()))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plain',type=Path,required=True)
    parser.add_argument('--scanned',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    require(not args.out.exists(),'Choose a new report file')
    result = compare(args.plain.resolve(strict=True),args.scanned.resolve(strict=True))
    save(args.out,result)
    print(result)
