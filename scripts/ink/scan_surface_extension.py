"""Barycentric projection of the registered source triangles, with exact pixel centres."""

import numpy as np


def sample_grid(f, xyz, uv, axis):
    norm = np.zeros_like(xyz, dtype='d')
    v = xyz[f].astype('d')
    cross = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    for j in range(3):
        np.add.at(norm, f[:, j], cross)
    # Make the depth convention independent of chart parity.
    z, y, x = xyz.T
    radial = np.column_stack(
        (np.zeros_like(z), y - np.interp(z, axis[:, 0], axis[:, 1]), x - np.interp(z, axis[:, 0], axis[:, 2]))
    )
    norm[(radial * norm).sum(1) < 0] *= -1
    norm /= np.maximum(1.0e-12, np.linalg.norm(norm, axis=1, keepdims=True))
    q = uv[f]
    l, t = np.floor(q.min((0, 1))).astype(int)
    r, b = np.ceil(q.max((0, 1))).astype(int)
    pos = np.full((b - t, r - l, 3), np.nan)
    ns = np.zeros_like(pos)
    coverage = np.zeros(pos.shape[:2], np.int32)
    for k in range(0, len(f), 10000):
        fs = f[k : k + 10000]
        u = uv[fs]
        lo = np.floor(u.min(1)).astype(int)
        span = np.ceil(u.max(1)).astype(int) - lo
        counts = span[:, 0] * span[:, 1]
        if counts.max() >= 1_000_000:
            raise ValueError('A single projected face is too large')
        i = np.repeat(np.arange(len(fs)), counts)
        index = np.arange(counts.sum()) - np.repeat(counts.cumsum() - counts, counts)
        x = lo[i, 0] + index % span[i, 0]
        y = lo[i, 1] + index // span[i, 0]
        a, b1, c = u.transpose(1, 0, 2)
        mat = np.stack((b1 - a, c - a), 1)
        inv = np.linalg.inv(mat)
        bc = np.einsum('ij,ijk->ik', np.c_[x + 0.5, y + 0.5] - a[i], inv[i])
        bary = np.c_[1 - bc.sum(1), bc]
        inside = bary.min(1) >= -1.0e-9
        f0 = fs[i[inside]]
        w = bary[inside]
        px, py = x[inside] - l, y[inside] - t
        meet = np.einsum('ij,ijk->ik', w, xyz[f0])
        np.add.at(coverage, (py, px), 1)
        ns[py, px] = np.einsum('ij,ijk->ik', w, norm[f0])
        pos[py, px] = meet
    ns /= np.maximum(1.0e-12, np.linalg.norm(ns, axis=2, keepdims=True))
    pos[coverage != 1] = np.nan
    pos[np.linalg.norm(ns, axis=2) < 0.999] = np.nan
    return l, t, pos, ns, int((coverage > 1).sum())


def crop(page, x, y, w, h):
    a = np.zeros((h, w, 3), 'u1')
    for j in range(y // 512, (y + h - 1) // 512 + 1):
        for i in range(x // 512, (x + w - 1) // 512 + 1):
            if min(i, j) < 0 or i * 512 >= page.shape[1] or j * 512 >= page.shape[0]:
                raise ValueError('Extension exceeds comparison')
            n = j * ((page.shape[1] + 511) // 512) + i
            page.parent.filehandle.seek(page.dataoffsets[n])
            tile = page.decode(page.parent.filehandle.read(page.databytecounts[n]), n)[0][0]
            yy = max(y, j * 512)
            xx = max(x, i * 512)
            x1 = min(x + w, (i + 1) * 512)
            y1 = min(y + h, (j + 1) * 512)
            a[yy - y : y1 - y, xx - x : x1 - x] = tile[
                yy - j * 512 : y1 - j * 512, xx - i * 512 : x1 - i * 512
            ]
    return a


def admissible(old, reference, layers, high, clear=16, min_seam=32):
    """Only surface connected to the parent may extend it across the cut.
    Protect the old pixels, and keep the normal gutter around other material.
    """
    from scipy import ndimage as ndi

    if reference.shape != layers.shape or high.shape != layers.shape[1:] or old.shape != high.shape + (3,):
        raise ValueError('Mismatched extension geometry')
    occupied = old.any(axis=2)
    parent = reference.any(axis=0) & occupied
    other = occupied & ~parent
    blocked = ndi.maximum_filter(other, size=clear * 2 + 1, mode='constant')
    complete = layers.min(0) > 0
    mask = high & complete & ~occupied & ~blocked
    lab, n = ndi.label(mask)
    at_rim = ndi.binary_dilation(parent) & mask
    lengths = np.bincount(lab[at_rim], minlength=n + 1)
    lengths[0] = 0
    return mask & (lengths[lab] >= min_seam), lengths[1:].tolist()


def reader_direction(data, native, control):
    """Test both orders against the known bank without access to any ink labels."""
    sample = control & (data.min(0) > 0) & (native.min(0) > 0)
    if int(sample.sum()) < 128:
        raise ValueError('Not enough common CT samples')

    def norm(field):
        x = field[:, sample].astype('f4')
        return (x - x.mean(0)) / np.maximum(1, x.std(0))

    r = norm(native)
    values = [float(np.median((r * norm(v)).mean(0))) for v in (data, data[::-1])]
    if max(values) < 0.9 or abs(values[0] - values[1]) < 0.2:
        raise ValueError('No clear CT depth registration')
    return bool(values[1] > values[0]), values, int(sample.sum())
