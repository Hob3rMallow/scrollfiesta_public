"""Trace potential direct joins through the next cut and count actual recovery once."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from global_closeup import read, require, save, sha, storage
from global_closeup_compare_extensions import credits, validate
from global_closeup_metrics import MAP
from global_closeup_score import rows
from global_closeup_small_pieces import qualified


def owners(r, n):
    ids = [int(r['component']), *map(int, r['alternatives'].split())]
    require(min(ids) >= 0 and max(ids) < n and len(ids) == len(set(ids)) and int(r['pixels']) > 0,
            'Invalid ownership claim')
    return ids


def classify(before, after, good, now, ancestor, previous, current):
    """Return counts by initial contact status. Splits must reconstruct each parent claim."""
    allocation = {}
    previous_use, current_use = Counter(), Counter()
    parent_credit, credit = Counter(), Counter()
    area, recovered = Counter(), Counter()
    fit, gained = Counter(), Counter()
    require(len(ancestor) == len(now) and len(ancestor) and min(ancestor) >= 0 and
            max(ancestor) < len(good), 'Invalid split ancestry')
    for row in before:
        strip, pixels = int(row['strip']), int(row['pixels'])
        ids = owners(row, len(good))
        old = new = None
        if any(good[k] for k in ids):
            kind = 'credited'
            parent_credit[strip] += pixels
        else:
            old = next((k for k in ids if k in previous), None)
            new = next((k for k in ids if k in current), None)
            if old is not None:
                previous_use[old] += pixels
            if new is not None:
                current_use[new] += pixels
            kind = ('indirect', 'earlier_only', 'new_direct', 'both_direct')[int(old is not None)+2*int(new is not None)]
        category = current[new][1] if new is not None else None
        key = strip, tuple(sorted(ids))
        record = allocation.setdefault(key, [0,kind,category])
        require(record[1:] == [kind,category], 'Inconsistent parent ownership')
        record[0] += pixels
        area[kind] += pixels
        if category is not None:
            fit[category] += pixels
    for used, table in ((previous_use,previous),(current_use,current)):
        require(used == Counter({i:r[0] for i,r in table.items()}), 'Direct contact totals changed')
    for row in after:
        strip, pixels = int(row['strip']), int(row['pixels'])
        ids = owners(row, len(now))
        key = strip, tuple(sorted({int(ancestor[k]) for k in ids}))
        record = allocation.get(key)
        require(record is not None and record[0] >= pixels, 'Changed or repeated parent claim')
        record[0] -= pixels
        _, kind, category = record
        if any(now[k] for k in ids):
            recovered[kind] += pixels
            credit[strip] += pixels
            if category is not None:
                gained[category] += pixels
        else:
            require(kind != 'credited', 'Previously covered claim lost')
    require(not any(r[0] for r in allocation.values()), 'Incomplete ownership partition')
    def summary(total, earned):
        return {k:dict(original=v,recovered=earned[k],remaining=v-earned[k])
                for k,v in sorted(total.items())}
    return parent_credit, credit, summary(area,recovered), summary(fit,gained)


def direct(folder, atlas, digest):
    table = folder/'donors.csv'
    record = read(folder/'targets.json')
    require(record['score'] == digest and record['table'] == sha(table) and
            record['placement'] == sha(atlas/'map.bin') and record['claims'] == sha(atlas.parent/'claims.csv'),
            'Changed direct contact list or schedule')
    result = {int(x['donor']):(int(x['uncredited']),x['previous_fit']) for x in rows(table)}
    require(len(result) == record['donors'] and sum(x[0] for x in result.values()) == record['pixels']['direct'],
            'Repeated or missing donor')
    return result


def measure(trial, prior_contacts, replay_contacts):
    job = read(trial/'campaign.json')
    parent = Path(job['control'])
    replay = read(parent/'campaign.json')['schedule']
    old = Path(replay['proposals'])
    proposal, prior, atlas = map(validate, (old, parent, trial))
    digest = sha(prior/'score.json')
    plan = read(parent/'rounds.json')
    receipt = read(parent/'result.json')
    require(proposal.parent.samefile(prior.parent) and digest == sha(proposal/'score.json') ==
            plan['nomination'] == job['old_score'] and receipt['schedule'] == sha(parent/'rounds.json')
            and job['old_result'] == sha(parent/'result.json') and job['placement'] == sha(prior/'map.bin')
            and plan['ledger'] == sha(parent/'rounds.csv') and
            sha(proposal/'result/recoveries.csv') == sha(prior/'result/recoveries.csv'),
            'Different nomination, placements or claims')
    def load(folder):
        require(storage.identity((folder/'ancestor.i32').stat()) ==
                read(folder/'source.json')['cut']['bindings']['ancestor.i32'], 'Changed split ancestry')
        return rows(folder/'claims.csv')
    def keep(path):
        return np.isin(np.fromfile(path/'map.bin', MAP)['root'], list(qualified(path)))
    before,after,groups,fit = classify(load(prior.parent),load(atlas.parent),keep(prior),keep(atlas),
            np.fromfile(atlas.parent/'ancestor.i32','<i4'),direct(prior_contacts,proposal,digest),
            direct(replay_contacts,prior,digest))
    require(before == credits(prior) and after == credits(atlas), 'Ownership differs from score')
    return dict(prior=digest,after=sha(atlas/'score.json'),claims=sha(atlas.parent/'claims.csv'),prior_ledger=sha(prior_contacts/'targets.json'),
                replay_ledger=sha(replay_contacts/'targets.json'),gain=sum((after-before).values()),
                contacts=groups,whole_fit=fit,
                note='Each claim uses its strongest available contact, including alternative owners. '
                     'New direct means a direct contact was available only in the replay. '
                     'Indirect includes all other mapped claims without a direct contact in either case. '
                     'The final assembly may have used a different contact or a new scan.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('trial','prior-contacts','replay-contacts','out'):
        parser.add_argument('--'+key, type=Path, required=True)
    args = parser.parse_args()
    require(not args.out.exists(), 'Choose a new file')
    report = measure(args.trial,args.prior_contacts,args.replay_contacts)
    save(args.out,report)
    print(report['contacts'])
