"""Short rectangular filters on binary fields and labeled XY planes."""

import numpy as np


def expand(field, size=3, op=np.maximum):
    """Odd centered box, clipped at the boundary as for reflected min/max.

    Each step combines three translated intervals. Grow only by the
    remaining radius so the last step never overshoots the requested box.
    """
    if isinstance(size, int):
        size = (size,) * field.ndim
    for axis, width in enumerate(size):
        remaining = width // 2
        radius = 0
        while remaining:
            # A shifted center outside the array contributes nothing.
            # The unshifted interval must cover every closer edge voxel.
            step = min(remaining, radius + 1)
            remaining -= step
            radius += step
            out = field.copy()
            a = field.swapaxes(0, axis)
            b = out.swapaxes(0, axis)
            op(a[step:], b[:-step], out=b[:-step])
            op(a[:-step], b[step:], out=b[step:])
            field = out
    return field


def core(mask, radius=1):
    """Square XY erosion with a zero exterior, also on a stack of planes."""
    out = expand(mask, (1,) * (mask.ndim - 2) + (2 * radius + 1,) * 2, np.minimum)
    out[..., :radius, :] = out[..., -radius:, :] = False
    out[..., :, :radius] = out[..., :, -radius:] = False
    return out
