"""Compare demo coordinates to the included Windows reference in scanner space."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import check

BASE=Path(__file__).resolve().parent/'sample'


def cloud(folder):
    blocks=[]
    for d in sorted(folder.glob('PHerc0343_p*')):
        xyz,ok,_=check.load_grid(d)
        blocks.append(xyz[ok])
    if not blocks:
        raise ValueError(f'No segments at {folder}')
    return np.concatenate(blocks)


def agreement(arm,folder):
    a,b=cloud(BASE/arm),cloud(folder)
    results={'expected_points':len(a),'actual_points':len(b)}
    ref=check.measure(BASE/arm,False)
    actual=check.measure(folder,False)
    for key in ('segments','components','quads'):
        results['expected_'+key]=ref[key]
        results[key]=actual[key]
    for key,src,dst in (('reference_to_run',a,b),('run_to_reference',b,a)):
        d=cKDTree(dst).query(src)[0]
        results[key]=dict(within_one_voxel=float(np.mean(d<=1)),maximum=float(d.max()),median=float(np.median(d)))
    results['matches']=(ref['segments']==actual['segments'] and ref['components']==actual['components']
                        and abs(len(b)-len(a))<=.001*len(a)
                        and all(results[key]['within_one_voxel']>=.999 for key in
                                ('reference_to_run','run_to_reference')))
    return results


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--off',type=Path,default=Path('output/control/segments'))
    ap.add_argument('--on',type=Path,default=Path('output/first-mesh/segments'))
    args=ap.parse_args()
    result={k:agreement(k,getattr(args,k)) for k in ('off','on')}
    print(json.dumps(result,indent=2))
    if not all(x['matches'] for x in result.values()):
        raise SystemExit('Investigate the geometry difference before using these exports.')
