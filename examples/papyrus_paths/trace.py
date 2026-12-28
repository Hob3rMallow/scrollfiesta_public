"""Route through occupied chart cells. Coordinates below are in working voxels."""
from collections import deque

import numpy as np
from scipy import ndimage


def screen(mask, nodes):
    """One horizontal band of 8x8 tiles, with the extra bottom and right nodes.

    Check every native edge on the two centre lines, including their endpoints.
    nodes has shape (H+1,W+1,3). Its last axis is Z,Y,X.
    """
    h, w = mask.shape
    if h % 8 or w % 8 or nodes.shape != (h + 1, w + 1, 3):
        raise ValueError("Expected complete 8-pixel tiles and a one-node rim")
    n, m = h // 8, w // 8
    centres = nodes[4::8, 4::8]
    dx = np.linalg.norm(np.diff(nodes[4::8], axis=1), axis=2).reshape(n, m, 8)
    dy = np.linalg.norm(np.diff(nodes[:, 4::8], axis=0), axis=2).reshape(n, 8, m).transpose(0, 2, 1)
    full = mask.reshape(n, 8, m, 8).all((1, 3)) & (centres > 0).all(2)
    lo = np.minimum(dx.min(2), dy.min(2))
    hi = np.maximum(dx.max(2), dy.max(2))
    return full, centres, lo, hi


def tiles(full, centres, lo, hi):
    """Discard both ends of a gap or a collapsed edge in the coarse lattice."""
    ok = full & (lo >= 0.8) & (hi <= 1.2)
    # Check both seams of a blocked export even if each block passed in isolation.
    bad = np.zeros_like(ok)
    for sign in (1, -1):
        for ax in (0, 1):
            left = [slice(None)] * 2
            right = left.copy()
            left[ax], right[ax] = slice(1, None), slice(None, -1)
            a, b = tuple(left), tuple(right)
            if sign == -1:
                a, b = b, a
            for start in range(0, ok[a].shape[0], 64):
                band = slice(start, start + 64)
                d = np.linalg.norm(centres[a][band] - centres[b][band], axis=2)
                bad[a][band] |= ok[a][band] & ok[b][band] & ~((d >= 6.4) & (d <= 9.6))
    return ok & ~bad


def widest(ok):
    """Return the component with the widest horizontal span. Ties use scan order."""
    labels, count = ndimage.label(ok)
    if count == 0:
        raise ValueError("No connected cells")
    boxes = ndimage.find_objects(labels)
    i = max(range(count), key=lambda k: boxes[k][1].stop - boxes[k][1].start)
    return labels == i + 1


def straight(ok):
    """Longest uninterrupted row under exactly the same eligibility test."""
    best = 0
    for row in ok:
        edges = np.flatnonzero(np.diff(np.r_[False, row, False]))
        best = max(best, int(np.max(edges[1::2] - edges[::2], initial=0)))
    return best


def route(ok):
    """Shortest four-neighbour walk between left and right extremes of widest component."""
    comp = widest(ok)
    height, width = comp.shape
    cols = np.flatnonzero(np.any(comp, axis=0))
    first, last = int(cols[0]), int(cols[-1])
    # One-cell border allows flat offsets and rules out wraparound.
    pitch = width + 2
    state = np.pad(comp.astype(np.int8), 1).ravel()
    todo = deque((int(y) + 1) * pitch + first + 1 for y in np.flatnonzero(comp[:, first]))
    state[list(todo)] = 2
    step = (1, pitch, -pitch, -1)
    while todo:
        i = todo.popleft()
        if i % pitch == last + 1:
            path = []
            while True:
                y, x = divmod(i, pitch)
                path.append((y - 1, x - 1))
                if state[i] == 2:
                    return np.array(path[::-1], dtype=np.int32)
                i -= step[state[i] - 3]
        for code, d in enumerate(step, 3):
            if state[i + d] == 1:
                state[i + d] = code
                todo.append(i + d)
    raise RuntimeError("Inconsistent connectivity")


def trace_array(mask, nodes):
    """Process one cropped piece. Exclude any incomplete outer tiles."""
    h, w = mask.shape
    if nodes.shape != (h + 1, w + 1, 3) or h < 8 or w < 8:
        raise ValueError("Supply an H by W mask and (H+1) by (W+1) by 3 nodes")
    h, w = h // 8 * 8, w // 8 * 8
    full, centres, lo, hi = screen(mask[:h, :w], nodes[:h+1, :w+1])
    ok = tiles(full, centres, lo, hi)
    path = route(ok)
    return dict(path=path, ps=centres[tuple(path.T)], ok=np.packbits(ok, axis=1),
                width=ok.shape[1], straight_px=(straight(ok)-1)*8,
                span_px=(path[-1, 1]-path[0, 1])*8)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Trace one masked mesh grid")
    parser.add_argument("piece", type=Path, help="NPZ with mask and nodes in ZYX order")
    parser.add_argument("output", type=Path, help="New NPZ for the walk and eligible tiles")
    args = parser.parse_args()
    with np.load(args.piece, allow_pickle=False) as data:
        result = trace_array(data["mask"].astype(bool), data["nodes"].astype(float))
    with args.output.open("xb") as f:
        np.savez_compressed(f, **result)
    print(f"Straight {result['straight_px']} px, routed {result['span_px']} px")
