"""Retry withheld Atlas strips one observed cell inward on a frozen layout.

Make a fresh fit receipt for independent review. Never attach an accepted
patch twice, transfer its approval, or alter the original measured layout.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from atlas_curved import inset
from atlas_mesh_first import _fingerprint, digest, load_tile, run_tiles
from atlas_mesh_sequence import PlacedSupport


def retry_tiles(tiles, load, receipt, admission, engine, directory, threads=2):
    """Refit a bank of withheld patches. The returned stage is review_only."""
    receipt = Path(receipt)
    admission = Path(admission)
    old, verdict = json.loads(receipt.read_bytes()), json.loads(admission.read_bytes())
    fit_hash, decision_hash = digest(receipt), digest(admission)
    if (old['stage'] != 'review_only' or verdict['receipt'] != fit_hash
            or verdict['stage'] != 'augmented_world' or digest(engine) != old['engine']):
        raise ValueError("inconsistent original fit or admission")
    decisions = {int(k): v['decision'] for k, v in verdict['decisions'].items()}
    tiles = list(tiles)
    if set(decisions) != set(old['emitted']) or len(tiles) != len(old['sources']):
        raise ValueError("incomplete admission or inputs")
    rejected = {k for k, value in decisions.items() if value != 'added'}
    by_tile = {}
    for row in old['patches']:
        if row['patch'] in rejected:
            by_tile.setdefault(row['tile'], []).append(row)

    def propose(layout, evidence, first_id, *, phases):
        tile = first_id//100000
        source = old['sources'][str(tile)]
        if (not np.array_equal(layout.origin, source['origin'])
                or _fingerprint(layout, evidence) != source['digest']):
            raise ValueError("inset requires unchanged input geometry and observations")
        if tile not in by_tile:
            return
        support = PlacedSupport(layout.measured.mesh)
        for row in by_tile[tile]:
            k = row['patch']
            path = receipt.parent/f'controls_{k}.npz'
            if digest(path) != row['controls']:
                raise ValueError("source controls changed before retry")
            with np.load(path, allow_pickle=False) as control:
                plan, reason = inset(support, k, control)
            if plan:
                plan.phase, plan.trace = row['phase'], row['trace']
            yield k, plan, reason

    result = run_tiles(tiles, load, engine, directory, threads, phases=old['phases'], propose=propose)
    if (digest(receipt) != fit_hash or digest(admission) != decision_hash
            or result['engine'] != old['engine'] or not set(result['emitted']).issubset(rejected)):
        raise ValueError("source fit or eligibility changed")
    source = dict(fit=fit_hash, admission=decision_hash, retry=digest(Path(directory)/'receipt.json'))
    (Path(directory)/'inset_source.json').write_text(json.dumps(source, indent=2), encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--admission', type=Path, required=True)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('tiles', type=Path, nargs='+')
    args = parser.parse_args()
    print(retry_tiles(args.tiles, load_tile, args.receipt, args.admission, args.engine,
                      args.out, args.threads)['decisions'])
