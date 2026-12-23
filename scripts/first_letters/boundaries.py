"""Rebuild all twelve controlled exports. No upstream model or CT download required."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'examples/first_mesh'


def run(out, ct):
    out.mkdir(parents=True)
    failures = []
    with zipfile.ZipFile(BASE/'boundary_cases.zip') as bundle:
        for i, case in enumerate(json.loads((BASE/'boundaries.json').read_text())):
            key = case['id']
            folder = out/key/'grid'
            (folder/'cubes_PRED').mkdir(parents=True)
            for name, digest in case['sha256'].items():
                buf = bundle.read(key+'/cubes_PRED/'+name)
                if hashlib.sha256(buf).hexdigest() != digest:
                    raise ValueError(f'Input checksum failed for {key}/{name}')
                (folder/'cubes_PRED'/name).write_bytes(buf)
            cli = [sys.executable, str(ROOT/'fiesta.py'), 'region', '--scroll', case['scroll'],
                   '--box', *map(str, case['box']), '--voxel-um', str(case['voxel_um']),
                   '--grid', str(folder), '--mode', 'tiles', '--threads', '4']
            if ct:
                cli += ['--ct', str(ct/case['scroll']/'raw.zarr/0')]
            for arm in (('off','on') if i%2 == 0 else ('on','off')):
                print(key,arm,flush=True)
                cmd = cli + ['--out', str(out/key/arm)] + (['--no-stitch'] if arm=='off' else [])
                if subprocess.call(cmd):
                    failures.append(f'{key}/{arm}')
    if failures:
        raise SystemExit(f'Incomplete runs {failures}. Check the receipts and stage logs.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path, help='new directory')
    parser.add_argument('--ct', type=Path, help='optional directory containing <scroll>/raw.zarr/0')
    args = parser.parse_args()
    run(args.out.resolve(), args.ct)
