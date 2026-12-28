"""Create two analytic sheets, run the actual CLI and verify every emitted field."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import tifffile


def demo(path):
    path.mkdir(parents=True, exist_ok=False)
    nodes = path/'nodes'
    nodes.mkdir()
    yy, xx = np.mgrid[0:66, 0:98]
    # The exported grid is perfectly smooth. A second sheet covers some
    # of the same addresses, displaced by 12 voxels in the volume.
    xyz = np.stack((xx+300, yy+400, np.full(xx.shape, 900)), -1).astype('f4')
    for ax, v in zip('xyz', xyz.transpose(2, 0, 1)):
        tifffile.imwrite(nodes/(ax+'.tif'), v)
    uv = np.array([[0, 0], [97, 0], [97, 65], [0, 65],
                   [40, 25], [55, 25], [55, 38], [40, 38]], float)
    vertices = xyz[uv[:, 1].astype(int), uv[:, 0].astype(int)].copy()
    vertices[4:, 2] += 12
    faces = np.array([[0, 1, 2], [2, 3, 0], [4, 5, 6], [6, 7, 4]], dtype='i4')
    np.savez(path/'mesh.npz', xyz=vertices, uv=uv, faces=faces)
    mask = np.full((64, 96), 255, dtype='u1')
    mask[0] = 0
    data = np.broadcast_to(np.arange(100, 121, dtype='u1')[:, None, None], (21, 64, 96)).copy()
    data[:, 0] = 0
    for k, a in [('valid', mask), ('ct', data)]:
        tifffile.imwrite(path/(k+'.tif'), a, photometric='minisblack')
    result = path/'result'
    subprocess.run([sys.executable, '-B', str(Path(__file__).with_name('reader_guard.py')), str(nodes),
                    str(path/'mesh.npz'), str(path/'valid.tif'), str(result), '--ct', str(path/'ct.tif')], check=True)
    # Union of all cell footprints touching the 16 x 14 contested rectangle.
    expected = np.zeros(mask.shape, bool)
    expected[24:39, 39:56] = True
    expected[24:38, 38] = True
    expected[23, 39:55] = True
    np.testing.assert_array_equal(tifffile.imread(result/'reason.tif'), expected.astype('u1'))
    np.testing.assert_array_equal(tifffile.imread(result/'valid.tif'), np.where(expected, 0, mask))
    np.testing.assert_array_equal(tifffile.imread(result/'ct.tif'), np.where(expected, 0, data))
    np.testing.assert_array_equal(tifffile.imread(path/'ct.tif'), data)
    actual = json.loads((result/'counts.json').read_bytes())
    if actual['withheld'] != 285:
        raise ValueError('Unexpected number of withheld samples')
    print('Verified 285 cells and all 21 CT planes. Source unchanged.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path, help='New folder for inputs and outputs')
    demo(p.parse_args().out)
