"""Two close-ups grow over one made-up sheet, cross a crack and settle who shows what.

    python demo.py [--library PATH/TO/the closeup_ownership library]

A wavy sheet with a second layer close below it.  Piece A is on one image, piece B, which belongs 80 px to its right, on
another.  Both images have blank papyrus next to the piece.  The foreground prediction has a crack in the middle of the
gap, and a small island C lies there without a place.  The steps are those of docs/CLOSEUP_OWNERSHIP.md:

    propose_frame   grows each piece into the blank part of its image, up to the crack
    crack_wave      does the same and crosses the crack where the scan shows the sheet going on
    support         tells where island C belongs
    resolve         gives papyrus that both images claim to one of them

Exit 0 when every pixel is where the sheet has it, 1 when anything is wrong, 2 when the library is not found.
Needs numpy.
"""
import argparse
import ctypes as ct
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/first_letters"))
try:
    import numpy as np
except ImportError as missing:
    print(f"skipped: {missing}", file=sys.stderr)
    sys.exit(77)                                # ctest reports this as skipped
import closeup_ownership as ownership

# Records of the native interface, beside ownership.SITE.
SEED = np.dtype([("xy", "<f4", 2), ("p", "<f4", 3), ("u", "<f4", 3), ("v", "<f4", 3), ("hand", "<f4"), ("local", "<f4", 2)])
ITEM = np.dtype([("site", ownership.SITE), ("origin", "<i4")])
assert SEED.itemsize == 56 and ITEM.itemsize == 48
ORDINARY, REPAIRED, BEYOND = 0, 1, 2

# The scan, in blocks of 128 voxels.  Only a box of two blocks is on disk, somewhere inside it.
SCAN = np.array([2, 2, 4], "i4")
BOX = np.array([128, 128, 256, 1, 1, 2], "i4")          # ZYX origin in voxels, ZYX number of blocks

# The sheet, in pixels along it (columns) and across it (rows).  One pixel is one voxel.
TOP, GAP, CRACK = 16, (70, 150), (104, 110)             # voxels above row 0; columns of the gap; of the crack
A, B, C = (10, 70, 8, 88), (150, 220, 8, 88), (84, 98, 36, 60)      # columns and rows of the pieces
SHAPE = 240, 96                                         # width and height of an image
SHIFT = 0, 50                                           # sheet column of column 0 on the image of A and of B


class Sheet:
    def __init__(self):
        self.x = np.linspace(0, 256, 25601)
        self.length = np.concatenate([[0], np.cumsum(np.hypot(np.diff(self.x), np.diff(self.height(self.x))))]) - 4

    @staticmethod
    def height(x):
        return 60 + 8 * np.sin(x / 32)

    def point(self, column, row):
        """Scan position, ZYX."""
        x = np.interp(column, self.length, self.x)
        return np.stack([self.height(x) + BOX[0], np.asarray(row, float) + TOP + BOX[1], x + BOX[2]], -1)

    def tangents(self, column):
        slope = np.cos(np.interp(column, self.length, self.x) / 32) / 4
        u = np.stack([slope, 0 * slope, 1 + 0 * slope], -1) / np.hypot(1, slope)[..., None]
        return u, np.broadcast_to([0., 1., 0.], u.shape)

    def foot(self, z, x):
        """The column of the sheet nearest to a point of the box, and how far the point lies from it."""
        slope, up = np.cos(x / 32) / 4, z - self.height(x)
        return np.interp(x + up * slope / (1 + slope ** 2), self.x, self.length), up / np.hypot(1, slope)

    def place(self, p):
        """Column, row and distance from the middle of the sheet of scan positions."""
        column, away = self.foot(p[:, 0].astype(float) - BOX[0], p[:, 2].astype(float) - BOX[2])
        return column, p[:, 1] - BOX[1] - TOP, away

    def scan(self):
        """The foreground prediction and the CT values of the box."""
        column, away = self.foot(np.arange(128)[:, None], np.arange(256)[None])
        cracked = (column > CRACK[0] - .5) & (column < CRACK[1] - .5)
        foreground = (abs(away) < 2.4) & ~cracked | (abs(away - 14) < 2.4)
        value = 40 + 140 * np.exp(-(away / 2.5) ** 2) * np.where(cracked, .6, 1) + 140 * np.exp(-((away - 14) / 2.5) ** 2)
        return (np.repeat(a[:, None], 128, 1) for a in (foreground, value.astype("u1")))


def blocks(volume):
    """A volume as 128^3 blocks in ZYX order."""
    n = [s // 128 for s in volume.shape]
    return volume.reshape(n[0], 128, n[1], 128, n[2], 128).transpose(0, 2, 4, 1, 3, 5).reshape(-1, 128 ** 3).copy()


def address(a):
    return a.ctypes.data_as(ct.c_void_p)


class Library:
    """The functions of the shared library that this example uses, besides those in closeup_ownership.py."""

    def __init__(self, path):
        # winmode=0 lets Windows look for the runtime of a MinGW build on the PATH; other systems ignore it.
        self.lib, p, i, s = ct.CDLL(str(path), winmode=0), ct.c_void_p, ct.c_int, ct.c_char_p
        for name, result, arguments in (
                ("ownership_open", p, [p, p, p, p, i, p, i, p, p, i, p]),
                ("ownership_free", None, [p]),
                ("propose_frame", i, [p, p, i, i, p, i, i, i, s, s, p]),
                ("crack_wave", i, [p, p, p, p, i, i, p, i, i, i, i, i, s, p])):
            f = getattr(self.lib, name)
            f.restype, f.argtypes = result, arguments


def name_for_c(path):
    return str(path).encode("mbcs" if os.name == "nt" else sys.getfilesystemencoding())


def mesh(sheet):
    """The vertices of all three pieces.  Their uv lie side by side: the middle between two pieces tells them apart."""
    points, uv = [], []
    for k, (x0, x1, y0, y1) in enumerate((A, B, C)):
        x, y = (g.ravel() for g in np.meshgrid(np.arange(x0, x1, 2), np.arange(y0, y1, 2), indexing="ij"))
        points.append(sheet.point(x, y))
        uv.append(np.stack([x - x0 + 200 * k, y - y0], -1))
    return np.concatenate(points).astype("<f4"), np.concatenate(uv).astype("<f8"), np.array([100., 300.])


def image(piece, shift):
    """Which pixels of an image are blank papyrus to grow into, and which are taken: a bit each, a column at a time."""
    masks = np.zeros((SHAPE[0], 2, SHAPE[1]), bool)
    masks[GAP[0] - shift:GAP[1] - shift, 0, piece[2]:piece[3]] = True
    masks[piece[0] - shift:piece[1] - shift, 1, piece[2]:piece[3]] = True
    return np.packbits(masks, axis=-1, bitorder="little")


def rim(sheet, piece, owner, column, shift):
    """Seeds along the rim of a piece: where it lies on the image and in the scan, and how a step of one pixel goes on there."""
    seeds = np.zeros(piece[3] - piece[2], SEED)
    row = np.arange(piece[2], piece[3])
    at = np.full(len(row), float(column))
    seeds["xy"] = np.stack([at - shift, row], -1)
    seeds["p"], (seeds["u"], seeds["v"]) = sheet.point(at, row), sheet.tangents(at)
    seeds["hand"] = owner + 1                           # negative where the image shows the other side of the sheet
    seeds["local"] = np.stack([at - piece[0], row - piece[2]], -1)
    return seeds


def off(sheet, sites, shift):
    """How far sites lie from where the sheet has them: along it, and from its middle."""
    column, row, away = sheet.place(sites["p"])
    return np.hypot(column - shift - sites["x"], row - sites["y"]).max(), abs(away).max()


def run(path, folder):
    """All faults, and lines to print."""
    sheet, faults, lines = Sheet(), [], []

    def expect(right, what):
        if not right:
            faults.append(what)

    foreground, value = sheet.scan()
    bits = np.packbits(blocks(foreground), axis=-1, bitorder="little")
    value = blocks(value)
    cubes = (ct.c_void_p * int(SCAN.prod()))()          # one pointer per block of the whole scan; None: not there
    for k in range(2):
        cubes[(1 * SCAN[1] + 1) * SCAN[2] + 2 + k] = value[k].ctypes.data
    points, uv, middle = mesh(sheet)
    placed = np.array([1, 1, 0], "u1")                  # C has no place yet

    native, counts = Library(path).lib, np.zeros(4, "i8")
    context = native.ownership_open(address(bits), address(BOX), address(points), address(uv), len(points),
                                    address(middle), len(placed), address(placed), None, 0, address(counts))
    if not context:
        return ["ownership_open refused its input"], lines
    expect(counts.tolist() == [0, *(int((placed[np.searchsorted(middle, uv[:, 0])] == k).sum()) for k in (0, 1)), 0],
           f"ownership_open counted {counts.tolist()}")
    grown, crossed = [], []
    try:
        for k, (piece, column) in enumerate(((A, A[1] - 1), (B, B[0]))):
            mask, seeds, stats = image(piece, SHIFT[k]), rim(sheet, piece, k, column, SHIFT[k]), np.zeros(56, "i8")
            code = native.propose_frame(context, address(mask), *SHAPE, address(seeds), len(seeds), 0, SHAPE[0],
                                        name_for_c(folder / "sites"), name_for_c(folder / "vetoes"), address(stats))
            expect(code == 0, f"propose_frame returned {code}")
            grown.append(np.fromfile(folder / "sites", ownership.SITE))
            stats[:] = 0
            code = native.crack_wave(context, cubes, address(SCAN), address(mask), *SHAPE, address(seeds), len(seeds), 0, SHAPE[0],
                                     50, 8, name_for_c(folder / "items"), address(stats))
            expect(code == 0, f"crack_wave returned {code}")
            crossed.append(np.fromfile(folder / "items", ITEM))
    finally:
        native.ownership_free(context)
    if not all(map(len, grown + crossed)):
        return [*faults, "a piece did not grow at all"], lines

    # At the edge of the crack a profile sees both sides, so growth may stop one pixel early, and repair begins there.
    rows, repaired = A[3] - A[2], []
    reach = [int(s["d"].max()) for s in grown]
    for k, far in enumerate((CRACK[0] - GAP[0], GAP[1] - CRACK[1])):
        expect(far - 1 <= reach[k] <= far, f"growth {'AB'[k]} reached {reach[k]} px, the crack is {far} px away")
    lines.append(f"growth    A grows {reach[0]} px and B {reach[1]} px, both up to the crack")
    for k, items in enumerate(crossed):
        columns = np.unique(items["site"]["x"][items["origin"] == REPAIRED]) + SHIFT[k]
        inside = set(range(*CRACK)) <= set(columns.tolist()) <= set(range(CRACK[0] - 1, CRACK[1] + 1))
        expect(inside, f"repair {'AB'[k]} is on columns {columns.tolist()}")
        repaired.append(int((items["origin"] == REPAIRED).sum()))
        expect((items["origin"] == BEYOND).any() and items["site"]["d"].max() == 50, f"{'AB'[k]} did not go on behind the crack")
        for what, sites in ("growth", grown[k]), ("repair", items["site"]):
            along, away = off(sheet, sites, SHIFT[k])
            expect(along < 1 and away < .75, f"{what} {'AB'[k]}: a pixel lies {along:.2f} px and {away:.2f} voxels off")
    lines.append(f"repair    both cross the {CRACK[1] - CRACK[0]} missing columns and go on: {repaired[0]} and {repaired[1]} px repaired")

    # Where the front met the island: the difference between the place on the image and the place on the island.
    sites = np.concatenate([s["site"] for s in crossed[:1]])
    near, own = sites[sites["support"] == 3], np.searchsorted(middle, uv[:, 0]) == 2
    distance = np.linalg.norm(near["p"][:, None] - points[own][None], axis=-1)
    match = distance.min(1) < .5
    offset = np.stack([near["x"], near["y"]], -1)[match] - (uv[own] - [400, 0])[distance.argmin(1)[match]]
    place = np.median(offset, 0) if len(offset) else np.zeros(2)
    expect(np.array_equal(place, [C[0], C[2]]), f"island C belongs at {place}, not {C[0], C[2]}")
    lines.append(f"island    C belongs at column {place[0]:.0f}, row {place[1]:.0f} of the image of A ({match.sum()} matches)")

    # The two images now claim part of the papyrus twice.  A has the better rank.  Within a rank the better evidence goes first.
    sites = np.concatenate([s["site"] for s in crossed])
    which = np.repeat([0, 1], [len(s) for s in crossed])
    order = np.lexsort((sites["quality"], which))
    sites, which = sites[order], which[order]
    keep = ownership.resolve(Path(path), BOX, sites, which, [0, 1, 2], threads=2)
    column, row, _ = sheet.place(sites["p"])
    twice = both_show(column, row, which)
    left = both_show(column[keep], row[keep], which[keep])
    share = keep.sum() / ((GAP[1] - GAP[0]) * rows)
    expect(twice > 1000 and left == 0, f"{twice} px were claimed twice, {left} still are")
    expect(keep[which == 0].all(), "A lost papyrus although it has the better rank")
    expect(.95 < share <= 1, f"{share:.1%} of the gap is filled")
    lines.append(f"claims    {twice:,} px were claimed by both images, now none; {share:.1%} of the gap is filled")
    return faults, lines


def both_show(column, row, which):
    """Pixels of the second image that lie on papyrus the first one shows as well."""
    cells = [np.unique(np.stack([np.rint(column[which == k]), np.rint(row[which == k])], -1), axis=0) for k in (0, 1)]
    return sum(map(len, cells)) - len(np.unique(np.concatenate(cells), axis=0))


def find_library():
    names = ("closeup_ownership.dll",) if os.name == "nt" else ("libcloseup_ownership.so", "libcloseup_ownership.dylib")
    places = [os.environ.get("CLOSEUP_OWNERSHIP")] + [ROOT / f / n for f in ("build/Release", "build") for n in names]
    return next((Path(p) for p in places if p and Path(p).is_file()), None)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--library", type=Path, help="default: $CLOSEUP_OWNERSHIP, then build/")
    path = parser.parse_args().library or find_library()
    if path is None or not path.is_file():
        print("the closeup_ownership library was not found: build it (docs/CLOSEUP_OWNERSHIP.md) or pass --library", file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory() as folder:
        faults, lines = run(path.resolve(), Path(folder))
    print(*lines, sep="\n")
    for fault in faults:
        print("WRONG", fault)
    print("FAILED" if faults else "PASS")
    return 1 if faults else 0


if __name__ == "__main__":
    sys.exit(main())
