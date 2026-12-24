"""Measure additional free-edge correspondences using the frozen probability and CT volumes."""
import argparse
from pathlib import Path

from global_closeup import ROOT, engine_record, read, require, save, sha, storage, twin_digest, twin_matches, verify
from global_closeup_benchmark import execute


def identities(control, destination, *, report_only=False):
    previous = read(control/'result.json')
    prior = Path(previous['atlas']).resolve(strict=True)
    parent = prior.parent
    meta = read(parent/'source.json')
    base = Path(meta['parent']).resolve(strict=True)
    contract = read(control/'campaign.json')['contract']
    pin = engine_record('asm_ribbon')
    require(contract['workstation'] == pin['sha256'] == sha(ROOT/pin['path']) and
            contract['worker'] == twin_digest(pin) and twin_matches(pin) and
            pin['chart_min_area_within10_fraction'] >= .90 and 'afgw8b' in pin['engine'] and
            contract['max_rounds'] == 6, 'Assembly contract changed')
    audit = read(prior/'validation/audit.json')
    require(meta['cut']['keep_faces'] and previous['retains_source'] and
            previous['source_readback']['source_faces_once'] and
            previous['source_readback']['score_sha256'] == sha(prior/'score.json') and
            previous['validation']['sha256'] == sha(prior/'validation/audit.json') and
            not any(audit[k] for k in ('incident','remaining_conflicts','out_of_band_faces')) and
            not previous['score']['cuts']['rollback_required'], 'Need a verified whole-face partition')
    paths = verify(dict(source=base, prior=prior, **meta['physical']), destination,report_only=report_only)
    for name, sig in meta['bindings'].items():
        require(storage.identity(Path(paths[name]).stat()) == sig, 'Original changed '+name)
    for name, sig in meta['cut']['bindings'].items():
        require(storage.identity((parent/name).stat()) == sig, 'Partition changed '+name)
    inputs = read(base/'inputs.json')
    layout = storage.layout_reads(inputs['physical']['layout'],seed=True)
    require(sha(base/'inputs.json') == meta['input_hash'] and
            (layout/'stage6_repaired.vmesh').samefile(inputs['physical']['mesh']) and
            storage.identity((layout/'stage6_repaired.vmesh').stat()) == inputs['bindings']['mesh'],
            'Original mesh changed')
    roots = [Path(paths[k]) for k in ('colours','raw')]
    arrays = [read(r/'0/.zarray') for r in roots]
    require(arrays[0]['shape'] == arrays[1]['shape'], 'Different scan dimensions')
    for a in arrays:
        require(a['chunks']==[128]*3 and a['dtype']=='|u1' and a['compressor'] is None and
                a['dimension_separator']=='/' and a['order']=='C', 'Unsupported scan storage')
    files = [prior/k for k in ('joints.bin','map.bin','result/components.csv')]
    files += [parent/k for k in ('orientation.i8','profiles.bin','matches.bin','halfedges.bin','components.bin',
                                 'split_corners.u32','split_diagonals.i32')]
    files += [r/'0/.zarray' for r in roots]
    return dict(control=str(control), contract=contract, source=str(base), prior=str(prior),
                raw=paths['raw'], colours=paths['colours'], result_hash=sha(control/'result.json'),
                inputs_hash=sha(parent/'source.json'), files={str(p):sha(p) for p in files})


def run(control, out, exe, threads, radius, corners=False, islands=False, small_pieces=False):
    if small_pieces:
        corners=islands=True
    identities_before = identities(control, out)
    out.mkdir(parents=True, exist_ok=False)
    signature = sha(exe)
    save(out/'inputs.json',identities_before)
    operation = 'rescan-corners' if corners else 'rescan'
    if islands:
        operation = 'rescan-island-corners' if corners else 'rescan-islands'
    if small_pieces:
        operation = 'rescan-small'
    command = [exe, operation, identities_before['source'], identities_before['prior'], out,
               identities_before['colours'], identities_before['raw'], threads, radius]
    result = execute(command, out, 'rescan', threads)
    require(result['rc'] == 0 and sha(exe) == signature, 'Search failed or executable changed')
    require(identities_before == identities(control, out), 'Source changed during measurement')
    pairs, profiles = out/'new_matches.bin', out/'new_profiles.bin'
    n = pairs.stat().st_size//24
    require(n*24 == pairs.stat().st_size and n*16 == profiles.stat().st_size, 'Incomplete measurements')
    save(out/'rescan.json',dict(**result, binary=signature, radius=radius, corners=corners, islands=islands, inputs=sha(out/'inputs.json'),
                                count=n, pairs=sha(pairs), profiles=sha(profiles), small_pieces=small_pieces))
    print(n, 'additional measured spans')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--control', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--exe', required=True, type=Path)
    p.add_argument('--radius', default=24, type=int, choices=range(4,33))
    p.add_argument('--threads', default=12, type=int, choices=range(1,65))
    p.add_argument('--small-pieces', action='store_true', help='Include pieces below 256 pixels. Includes --islands and --corners')
    p.add_argument('--corners', action='store_true', help='Also probe short oblique edges along three scan paths')
    p.add_argument('--islands', action='store_true',
                   help='Include separate physical groups from the same original section or saved page')
    args = p.parse_args()
    run(args.control.resolve(strict=True),args.out.resolve(),args.exe.resolve(strict=True),args.threads,args.radius,args.corners,args.islands,args.small_pieces)
