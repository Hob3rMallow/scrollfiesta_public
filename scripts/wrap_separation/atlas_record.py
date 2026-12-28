"""Mesh-first Atlas record. Produce review supplements, preserving the frozen sheet."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

from atlas_mesh_first import digest, load_tile, run_tiles
from atlas_inset import retry_tiles
from atlas_augment import augment_tiles

ROLE = 'atlas_augmentation'
from atlas_pin import NAME, NATIVE


def native():
    file = Path(__file__).resolve().parents[1] / NAME
    if not file.is_file() or digest(file) != NATIVE:
        raise ValueError('missing or changed Atlas quadribbon executable')
    return file


def run(mode, tiles, directory, *, load=load_tile, threads=2, receipt=None, admission=None, review=None):
    """Check all input fingerprints and keep inferred geometry outside reviewed world meshes."""
    engine = native()
    if threads < 1:
        raise ValueError('expected a positive thread count')
    if mode == 'fit' and not any((receipt, admission, review)):
        return run_tiles(tiles, load, engine, directory, threads, phases=4)
    if receipt is None or json.loads(Path(receipt).read_bytes())['engine'] != NATIVE:
        raise ValueError('matching source fit required')
    if mode == 'inset' and admission and not review:
        return retry_tiles(tiles, load, receipt, admission, engine, directory, threads)
    if mode == 'review' and review and not admission:
        return augment_tiles(tiles, load, receipt, directory, review=review)
    raise ValueError('invalid arguments for this stage')


def selftest():
    import selftest_scratch
    os.environ['VESUVIUS_QUADRIBBON_BIN'] = str(native())
    # Keep the registry release immutable, including during the native controls.
    selftest_scratch.DIR = Path(tempfile.gettempdir()) / 'vesuvius-atlas-selftest'
    suite = unittest.defaultTestLoader.loadTestsFromNames([
        'atlas_extra_surface_test', 'atlas_mesh_first_test', 'atlas_augment_test', 'atlas_local_chart_test'])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if not result.wasSuccessful() or result.skipped or result.testsRun < 31:
        raise SystemExit(1)


def main():
    if sys.argv[1:] == ['--selftest']:
        return selftest()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['fit', 'review', 'inset'])
    parser.add_argument('--receipt', type=Path)
    parser.add_argument('--admission', type=Path)
    parser.add_argument('--review', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('tiles', type=Path, nargs='+')
    args = parser.parse_args()
    result = run(args.mode, args.tiles, args.out, threads=args.threads,
                 receipt=args.receipt, admission=args.admission, review=args.review)
    print(json.dumps(dict(stage=result['stage'], engine=NATIVE, output=str(args.out))))


if __name__ == '__main__':
    main()
