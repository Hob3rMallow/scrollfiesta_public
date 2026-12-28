"""Reconcile published counts and optionally run the portable CLI on six real fixture folders."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'results'


def read(name):
    with (DATA/name).open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


def check():
    stats = json.loads((DATA/'measurements.json').read_bytes())
    summary = stats['systematic']
    segments = read('segments.csv')
    lines = read('lines.csv')
    assert len(segments) == len(set(r['segment'] for r in segments)) == 38
    assert len(lines) == 77
    for k, v in summary.items():
        assert sum(int(r[k]) for r in segments) == v, k
        if k not in ('samples', 'face3', 'missing6'):
            assert sum(int(r[k]) for r in lines) == v, k
    assert summary['far'] == 4677 and summary['aligned'] == 1918649
    assert all(int(s['far_jump']) < int(s['far_guard']) <= int(s['far']) for s in segments)
    assert sum(100 * int(s['far_guard']) >= 95 * int(s['far']) for s in segments) == 36
    weakest = min(segments, key=lambda s: int(s['far_guard']) / int(s['far']))
    largest = max(segments, key=lambda s: int(s['lost_guard']) / int(s['aligned']))
    assert (weakest['winding'], weakest['far_guard'], weakest['far']) == ('w045', '54', '58')
    assert (largest['winding'], largest['lost_guard'], largest['aligned']) == ('w036', '414', '37397')
    groups = {69: [2166, 256, 2146, 3078, 1102645], 72: [1455, 146, 1443, 1499, 251642],
              74: [792, 107, 775, 1219, 434353], 0: [264, 48, 257, 334, 130009]}
    for group, expected in groups.items():
        selection = [r for r in lines if (int(r['line']) if int(r['line']) in groups else 0) == group]
        assert [sum(int(r[k]) for r in selection) for k in
                ('far', 'far_jump', 'far_guard', 'lost_guard', 'aligned')] == expected
    all_cells = stats['all_reader_pixels']
    assert all_cells['excluded'] == all_cells['conflict'] + all_cells['jump'] - all_cells['both']
    rules = read('ablation.csv')
    assert len(rules) == 4
    for r, key in zip(rules, ('', 'jump', 'owner', 'guard')):
        far = int(r['far_withheld'])
        lost = int(r['aligned_withheld'])
        assert far == (summary['far_'+key] if key else 0)
        assert lost == (summary['lost_'+key] if key else 0)
        assert far + int(r['far_remaining']) == summary['far']
        assert lost + int(r['aligned_retained']) == summary['aligned']
    # The mesh replay, geometry sample and paired ink sample have different denominators.
    mesh = read("mesh-replay.csv")
    assert len(mesh) == 8 and all(r["variant"] == "uncapped" for r in mesh)
    assert len({r["cube"] for r in mesh}) == 8
    for key in ("original_faces", "missing_faces", "new_faces", "gains6", "losses6",
                "precise", "ranked", "regained_ranked"):
        assert sum(int(r[key]) for r in mesh) == stats["targeted_mesher"][key]
    geom = read("by_winding.csv")
    assert geom[0]["winding"] == "all" and len(geom) == 39
    for column, key in (("samples", "samples"), ("mesh3", "face3"), ("no6", "missing6"),
                        ("far", "far"), ("quarantined_far", "far_guard")):
        assert sum(int(r[column]) for r in geom[1:]) == int(geom[0][column]) == summary[key]
    losses = read("meshing_summary.csv")[0]
    assert losses["group"] == "all" and int(losses["count"]) == summary["missing6"]
    assert int(losses["incomplete"]) == 176 and int(losses["after_step12"]) == 34
    assert sum(int(losses[k]) for k in ("neither_model", "selector", "repair", "decoupling",
               "stitch", "cube_rejected", "extraction_or_later")) == 114046
    ink = read("paired_ink.csv")[0]
    reference = stats["fixed_model_ink"]
    assert ink["winding"] == ink["subset"] == "all" and int(ink["n"]) == reference["n"]
    for prefix, key in (("", "reader"), ("human_", "human")):
        cells = [int(ink[prefix + k]) for k in ("TN", "FP", "FN", "TP")]
        assert cells == reference[key] and sum(cells) == int(ink["n"])
    assert int(ink["wrong_both"]) == reference["wrong_on_both"]
    assert int(ink["fixed_on_human"]) + int(ink["wrong_both"]) == sum(reference["reader"][1:3])
    assert int(ink["new_errors_on_human"]) + int(ink["wrong_both"]) == sum(reference["human"][1:3])
    print("Eight mesh replays and the paired ink comparison agree with the measurement record.")
    cases = read('cases.csv')
    assert len(cases) == 6 and sum(int(r['valid']) for r in cases) == 837941
    print(f"{summary['far_guard']:,}/{summary['far']:,} severe cases withheld")
    print(f"{summary['lost_guard']:,}/{summary['aligned']:,} aligned controls withheld")
    print('Tables agree across 38 references and 77 lines.')
    return cases


def check_fixtures(source, cases, dest):
    hashes = json.loads((source/'files.json').read_bytes())
    for r in cases:
        name = r['example']
        if name not in {f'L{j}_{k}' for j in (69, 72, 74) for k in ('owner', 'both')}:
            raise ValueError('Unexpected crop identifier')
        folder = source/name
        for file in ('nodes/x.tif', 'nodes/y.tif', 'nodes/z.tif', 'ct.tif', 'valid.tif', 'mesh.npz', 'expected.tif'):
            assert hashlib.sha256((folder/file).read_bytes()).hexdigest() == hashes[name+'/'+file]
        sub = dest/name
        subprocess.run([sys.executable, '-B', str(ROOT.parents[1]/'scripts/reader_guard/reader_guard.py'), str(folder/'nodes'),
                        str(folder/'mesh.npz'), str(folder/'valid.tif'), str(sub), '--ct', str(folder/'ct.tif')], check=True)
        valid = tifffile.imread(folder/'valid.tif')
        ct = tifffile.imread(folder/'ct.tif')
        flags = tifffile.imread(folder/'expected.tif')
        np.testing.assert_array_equal(tifffile.imread(sub/'reason.tif'), flags)
        np.testing.assert_array_equal(tifffile.imread(sub/'valid.tif'), np.where(flags, 0, valid))
        np.testing.assert_array_equal(tifffile.imread(sub/'ct.tif'), np.where(flags, 0, ct))
        assert np.count_nonzero(valid) == int(r['valid'])
        assert np.count_nonzero(flags) == int(r['withheld'])
    print('All six decision maps, masks and CT crops agree.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Checks require assertions to be enabled')
    rows = check()
    if len(sys.argv) == 2:
        with tempfile.TemporaryDirectory() as tmp:
            check_fixtures(Path(sys.argv[1]), rows, Path(tmp))
    elif len(sys.argv) != 1:
        raise SystemExit('Usage: python check_results.py [fixture-directory]')
