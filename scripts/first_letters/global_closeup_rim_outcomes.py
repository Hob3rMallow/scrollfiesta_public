"""Identify the strongest attempted direct transfer of each uncredited donor."""
from argparse import ArgumentParser
from collections import Counter
from itertools import islice
from pathlib import Path
import numpy as np

from global_closeup import read, require, save, sha, storage
from global_closeup_compare_extensions import credits, validate
from global_closeup_metrics import MAP
from global_closeup_score import rows
from global_closeup_small_pieces import qualified
from global_closeup_target_yield import classify, direct


# Use all direct receivers, including alternatives to the one listed in
# donors.csv. A moved donor's remaining pixels stay in its original bin.
PRIORITY=('no_offer','occupied','no_link','locked_to_main','corner_only','small',
          'insufficient_span','measured','transferred_via_other','transferred_directly')


def outcomes(donors, good, offers, cuts):
    level={k:0 for k in donors}
    for row in offers:
        donor,anchor=int(row['donor']),int(row['anchor'])
        if donor not in level or not good[anchor]:
            continue
        level[donor]=max(level[donor],PRIORITY.index(row['verdict']))
    seen=set()
    for row in cuts:
        donor,anchor=int(row['donor']),int(row['anchor'])
        require(donor not in seen and not good[donor], 'Repeated or qualifying donor')
        seen.add(donor)
        if donor in level:
            level[donor]=PRIORITY.index('transferred_directly' if good[anchor] else 'transferred_via_other')
    return {k:(donors[k][0],PRIORITY[v]) for k,v in level.items()}


def measure(trial, contacts):
    job=read(trial/'campaign.json')
    parent=Path(job['control'])
    before,after=validate(parent),validate(trial)
    folder=after.parent
    first=read(folder/'partition.json')['inherited_cuts']
    ancestor=folder/'ancestor.i32'
    digest=sha(before/'score.json')
    require(job['old_result']==sha(parent/'result.json') and job['old_score']==digest and
            job['placement']==sha(before/'map.bin') and
            storage.identity(ancestor.stat())==read(folder/'source.json')['cut']['bindings']['ancestor.i32'],
            'Changed parent or split ancestry')
    def keep(path):
        return np.isin(np.fromfile(path/'map.bin',MAP)['root'],list(qualified(path)))
    good=keep(before)
    donors=direct(contacts,before,digest)
    labels=outcomes(donors,good,rows(folder/'openings.csv'),islice(rows(folder/'clips.csv'),first,None))
    old,new,groups,categories=classify(rows(before.parent/'claims.csv'),rows(folder/'claims.csv'),
            good,keep(after),np.fromfile(ancestor,'<i4'),{},labels)
    require(old==credits(before) and new==credits(after) and not old-new, 'Strip credit changed')
    counts=Counter(x[1] for x in labels.values())
    for k,totals in categories.items():
        totals['donors']=counts[k]
    require(sum(x['original'] for x in categories.values())==sum(v[0] for v in labels.values())
            and sum(x['recovered'] for x in categories.values())==groups.get('new_direct',{}).get('recovered',0),
            'Unreconciled donor attribution')
    return dict(prior=digest,score=sha(after/'score.json'),contacts=sha(contacts/'targets.json'),
                inputs={f:sha(folder/f) for f in ('clips.csv','openings.csv','claims.csv')},
                direct=categories,gain=sum((new-old).values()),
                note='One bin per direct donor. Each claim keeps its original attribution across all split descendants. '
                     'Recovery may come through another owner. No offer means no two-link pose reached the direct placement test.')


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    for key in ('trial','contacts','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args()
    require(not args.out.exists(),'Choose a fresh output')
    report=measure(args.trial,args.contacts)
    save(args.out,report)
    print(report['direct'])
