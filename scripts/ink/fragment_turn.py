"""A line fragment's turn (2026-10-24, the user: "specify that a given chart in a sheet is the wrong orientation and
must be rotated 90 degrees (and then all charts in the sheet should shuffle to make room for it)").

A fragment of a line pack places a rectangle of the sheet volume on the line's crop page:
    {piece, crop: [c0, r0, c1, r1], source: [s0, t0, s1, t1], turn: {"rot": 0 | 90 | 180 | 270, "flip": bool}}
The source block (rows t0..t1, columns s0..s1) is mirrored left-right when flip, then turned rot degrees clockwise,
and the result is the crop block: for rot 90 and 270 the crop is (s1 - s0) rows by (t1 - t0) columns. No turn
member = the identity (every pack built before 2026-10-24).

The eight turns are the symmetries of the rectangle; the three the display already knows (readerv2_annotate
piece_turns / ann_workspace turn_point: rot180, flip_lr, flip_ud, which keep the rectangle) are the elements with
rot in {0, 180}. Everything that maps crop pixels to source pixels, or source arrays to crop arrays, goes through
this module: apply / unapply for arrays, crop_to_source / source_to_crop for pixel coordinates, and the tests check
the two against each other on index images for all eight turns.
"""
import numpy as np

ROTS = (0, 90, 180, 270)
IDENTITY = (0, False)
LEGACY = {'none': (0, False), 'rot180': (180, False), 'flip_lr': (0, True), 'flip_ud': (180, True)}


def normalize(rot, flip=False):
    """(rot, flip) with rot in ROTS."""
    rot = int(rot) % 360
    if rot not in ROTS:
        raise ValueError(f'a turn is a multiple of 90 degrees, not {rot}')
    return rot, bool(flip)


def turn_of(f):
    """A fragment's turn (rot, flip); the identity when it has none."""
    t = f.get('turn') if isinstance(f, dict) else None
    if not t:
        return IDENTITY
    if isinstance(t, str):
        if t not in LEGACY:
            raise ValueError(f'unknown turn {t!r}')
        return LEGACY[t]
    return normalize(t.get('rot', 0), t.get('flip', False))


def is_identity(turn):
    return normalize(*turn) == IDENTITY


def turn_json(turn):
    """The fragment member for a turn; None for the identity (the member is left out)."""
    rot, flip = normalize(*turn)
    return None if (rot, flip) == IDENTITY else dict(rot=rot, flip=flip)


def swaps_axes(turn):
    return normalize(*turn)[0] in (90, 270)


def turned_shape(h, w, turn):
    """(rows, cols) of the turned block of a (h, w) source block."""
    return (int(w), int(h)) if swaps_axes(turn) else (int(h), int(w))


def crop_size(f):
    """(rows, cols) the fragment's crop must have for its source and turn."""
    s0, t0, s1, t1 = (int(v) for v in f['source'])
    return turned_shape(t1 - t0, s1 - s0, turn_of(f))


def apply(arr, turn):
    """A source array [..., rows, cols] as the crop sees it (the last two axes turned)."""
    rot, flip = normalize(*turn)
    a = np.asarray(arr)
    if flip:
        a = a[..., :, ::-1]
    if rot:
        a = np.rot90(a, k=-(rot // 90), axes=(-2, -1))      # np.rot90 turns counter-clockwise for k > 0
    return a


def unapply(arr, turn):
    """The inverse of apply: a crop array back on the source axes."""
    rot, flip = normalize(*turn)
    a = np.asarray(arr)
    if rot:
        a = np.rot90(a, k=rot // 90, axes=(-2, -1))
    if flip:
        a = a[..., :, ::-1]
    return a


def inverse(turn):
    """The turn that undoes this one: (rot, flip) -> the element with apply(unapply(x)) = x."""
    rot, flip = normalize(*turn)
    # apply = R(rot) F^flip; inverse = F^flip R(-rot) = R(flip ? rot : -rot) F^flip (F R(a) = R(-a) F)
    return normalize(rot if flip else -rot, flip)


def compose(first, then):
    """The turn equal to `first` followed by `then` (both applied as apply does): apply(apply(x, first), then)."""
    r1, f1 = normalize(*first)
    r2, f2 = normalize(*then)
    # then . first = R(r2) F^f2 R(r1) F^f1 = R(r2) R(f2 ? -r1 : r1) F^f2 F^f1
    return normalize(r2 + (-r1 if f2 else r1), f1 != f2)


def source_to_crop_local(u, v, h, w, turn):
    """Source-local pixel (column u, row v) of a (h, w) block -> crop-local (x, y) after the turn (arrays ok)."""
    rot, flip = normalize(*turn)
    u = np.asarray(u, np.int64)
    v = np.asarray(v, np.int64)
    if flip:
        u = w - 1 - u
    if rot == 0:
        return u, v
    if rot == 90:                                           # clockwise: the top-left corner goes to the top-right
        return h - 1 - v, u
    if rot == 180:
        return w - 1 - u, h - 1 - v
    return v, w - 1 - u                                     # 270: the top-left corner goes to the bottom-left


def crop_to_source_local(x, y, h, w, turn):
    """The inverse of source_to_crop_local: crop-local (x, y) -> source-local (u, v) of the (h, w) source block."""
    rot, flip = normalize(*turn)
    x = np.asarray(x, np.int64)
    y = np.asarray(y, np.int64)
    if rot == 0:
        u, v = x, y
    elif rot == 90:
        u, v = y, h - 1 - x
    elif rot == 180:
        u, v = w - 1 - x, h - 1 - y
    else:
        u, v = w - 1 - y, x
    if flip:
        u = w - 1 - u
    return u, v


def crop_to_source(f, xs, ys):
    """Crop pixels (xs, ys) of a fragment -> sheet pixels (us, vs); the caller keeps the pixels inside f['crop']."""
    c0, r0 = (int(v) for v in f['crop'][:2])
    s0, t0, s1, t1 = (int(v) for v in f['source'])
    u, v = crop_to_source_local(np.asarray(xs, np.int64) - c0, np.asarray(ys, np.int64) - r0, t1 - t0, s1 - s0, turn_of(f))
    return u + s0, v + t0


def source_to_crop(f, us, vs):
    """Sheet pixels (us, vs) inside a fragment's source -> crop pixels (xs, ys)."""
    c0, r0 = (int(v) for v in f['crop'][:2])
    s0, t0, s1, t1 = (int(v) for v in f['source'])
    x, y = source_to_crop_local(np.asarray(us, np.int64) - s0, np.asarray(vs, np.int64) - t0, t1 - t0, s1 - s0, turn_of(f))
    return x + c0, y + r0


def check_fragment(f):
    """The fragment's crop is the turned size of its source (raises otherwise)."""
    c0, r0, c1, r1 = (int(v) for v in f['crop'])
    h, w = crop_size(f)
    if (r1 - r0, c1 - c0) != (h, w):
        raise ValueError(f"fragment crop {f['crop']} is not the turned size {(w, h)} (cols, rows) of its source "
                         f"{f['source']} under turn {turn_of(f)}")


def any_turned(frs):
    return any(not is_identity(turn_of(f)) for f in frs)


def require_untouched(frs, what):
    """For a reader that does not compose turns yet: refuse a turned fragment instead of misreading it."""
    if any_turned(frs):
        raise NotImplementedError(f'{what} does not read turned fragments yet (a chart turned 90 degrees in this line)')
