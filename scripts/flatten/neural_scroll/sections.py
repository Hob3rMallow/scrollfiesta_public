"""Draw the fit over a slice of the scan and measure how far it runs from the prediction, by length of sheet.

Blue: within 2 voxels of the prediction. Yellow: 2 to 6. Magenta: farther. Grey: outside the scan. A blue line can still
be on the wrong turn, so look at the pictures too. Needs OpenCV."""
import argparse
from pathlib import Path

import cv2
import numpy as np

import frame as fr
from volume import Volume

COLOURS = [(237, 140, 51), (5, 142, 210), (139, 77, 226), (55, 41, 48)]       # BGR, also apart for colour-blind readers


def curves(frame, radii, z):
    """All turns at box height z, as pixels of the slice, and the length of each step."""
    i = min(z / fr.DZ, len(radii) - 1)
    j = min(int(i), len(radii) - 2)
    r = radii[j].astype('f8') * (j + 1 - i) + radii[j + 1] * (i - j)
    phi = np.arange(r.shape[1]) * (2 * np.pi / r.shape[1]) * frame.direction
    cy, cx = frame.centre(z + frame.bounds[0])
    x = cx + np.cos(phi) * r - frame.bounds[4]
    y = cy + np.sin(phi) * r - frame.bounds[2]
    return x, y, np.hypot(np.gradient(x.ravel()), np.gradient(y.ravel())).reshape(x.shape)


def measure(ct, f0, x, y, ds, level=160):
    def at(a):
        return cv2.remap(a, x.astype('f4'), y.astype('f4'), cv2.INTER_LINEAR)

    def distance(mask):
        return cv2.distanceTransform((~mask).astype('u1'), cv2.DIST_L2, 5)
    surface = (f0 >= level) & (ct > 0)
    if not surface.any():
        raise ValueError('The prediction is empty in this slice')
    inside, off = at(ct) > 0, at(distance(surface))
    w = ds * inside
    line = np.zeros_like(ct)
    cv2.polylines(line, [np.rint(np.stack((x.ravel(), y.ravel()), 1) * 16).astype('i4')], False, 255, 1, 8, 4)
    result = dict(length=float(ds.sum()), in_scan=float(w.sum() / ds.sum()), within_2=float((w * (off <= 2)).sum() / w.sum()),
                  beyond_6=float((w * (off > 6)).sum() / w.sum()),
                  prediction_within_3=float(np.mean(distance(line > 0)[surface] <= 3)))
    return result, np.select([~inside, off > 6, off > 2], [3, 2, 1], default=0)


def paint(ct, x, y, quality):
    grey = np.clip((ct.astype('f4') - 18) * 1.66, 0, 255).astype('u1')
    vis, over = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR), np.zeros((*ct.shape, 3), 'u1')
    points = np.rint(np.stack((x.ravel(), y.ravel()), 1) * 16).astype('i4')
    labels = quality.ravel()
    edges = np.r_[0, np.nonzero(np.diff(labels))[0] + 1, len(labels)]
    for label, colour in enumerate(COLOURS):
        parts = [points[a:b + 1] for a, b in zip(edges[:-1], edges[1:]) if labels[a] == label]
        cv2.polylines(over, parts, False, colour, 1, cv2.LINE_AA, 4)
    alpha = over.max(2, keepdims=True) * (.76 / 255)
    return np.minimum(255, vis * (1 - alpha) + over * .81).astype('u1')


def run(root, prediction, scan, heights):
    """scan: the CT volume, or the prediction again if there is none at hand. heights: scanner z."""
    frame = fr.load(root)
    out = frame.root / 'sections'
    out.mkdir(exist_ok=True)
    radii = np.load(frame.root / 'fit' / 'radii.npy', mmap_mode='r')
    z0, z1, y0, y1, x0, x1 = frame.bounds
    f0, ct = Volume(prediction), Volume(scan)
    rows = []
    for z in heights:
        if not z0 <= z < z1:
            raise ValueError(f'Height {z} is not in the box')
        a, b = (v.box((z, y0, x0), (z + 1, y1, x1))[0] for v in (ct, f0))
        x, y, ds = curves(frame, radii, z - z0)
        result, quality = measure(a, b, x, y, ds)
        for tag, image in (('scan', paint(a, x, y, np.full_like(quality, 4))), ('fit', paint(a, x, y, quality))):
            if not cv2.imwrite(str(out / f'{tag}_{z}.png'), image):
                raise OSError(f'Could not write {out / tag}_{z}.png')
        rows.append(dict(z=z, **result))
        print(f'z {z}: {100 * result["within_2"]:.0f}% of the sheet within 2 voxels of the prediction, '
              f'{100 * result["beyond_6"]:.0f}% farther than 6, {100 * result["prediction_within_3"]:.0f}% of the '
              'prediction within 3 voxels of the sheet', flush=True)
    fr.write(out / 'sections.json', rows)
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('prediction', type=Path)
    p.add_argument('scan', type=Path)
    p.add_argument('heights', type=int, nargs='+')
    run(**vars(p.parse_args()))
