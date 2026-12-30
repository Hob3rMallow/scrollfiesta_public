"""A made-up roll with known answers, laid out by strip_unroll and checked.

    python demo.py [--tool PATH/TO/strip_unroll] [--out FOLDER] [--seed N]

Rolls up a sheet of four turns, breaks it into pieces, packs the pieces at random on a page, writes down what a scan
would show of them, and lets strip_unroll put them back.  Then it compares the turn numbers, the contacts and every
pixel with the truth.  Exit 0 when all of it is right, 1 when anything is wrong, 2 when strip_unroll is not found.

Needs numpy and tifffile.  docs/PLACEMENT.md explains the tables.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import tifffile

import roll_tables as tables

ROOT = Path(__file__).resolve().parents[2]

# The roll.  One voxel is one pixel here.
TURNS, ALONG, DOWN = 4, 4, 2                # turns of sheet; pieces along one turn; pieces from top to bottom
HEIGHT = 768                                # voxels
RADIUS, PITCH = 330.0, 17.0                 # of the outer rim; what one turn takes off it
MARGIN = 40                                 # sheet x of the outer rim
CRACK = 3                                   # px lost at every broken rim, so two neighbours are 6 px apart
FRINGE = 10                                 # px a piece was grown at its left rim: over the crack and 4 px onto its neighbour

# The page.  Tiles of 512 px and two black lines between the rows are what strip_unroll expects.
TILE, PAGE_W, ROW_H, ROW_STEP = 512, 10 * 512, 3 * 512 - 2, 3 * 512
OLD_ROW = 3020                              # strip columns in one row of the old page
REST = 70                                   # lines of other things under the rows: they must come through unchanged
MEASURED, ATTACHED, GROWN = 0, 1, 2         # classes of the owner page

# Pieces with something wrong, by (turn, place along the turn, upper or lower half).
MISSING = 1, 2, 0                           # not in the mesh: the layers around it face each other two turns apart
SLIPPED = 2, 1, 1                           # the mesh joined it to the layer outside it instead of to its neighbours
SIDEWAYS = 1, 0, 1                          # shown turned by a quarter
COPIED = 2, 3, 0                            # its middle is in the mesh a second time, as a small piece of its own

# Limits.  Contacts in the median and at most; one pixel.  strip_unroll begins and ends the strip on cells of 8 px, so half
# a cell of the first and of the last piece may fall off.
CONTACT_PX, WORST_PX, PIXEL_PX, EDGE_PX = 2.0, 8.0, 8.0, 4


def along(turn):
    """Length of the sheet from the outer rim to so many turns further in."""
    return MARGIN + 2 * np.pi * (RADIUS * turn - PITCH * turn ** 2 / 2)


class Piece:
    def __init__(self, name, t0, t1, y0, y1, number, trim=True):
        self.name, self.t0, self.t1, self.number = name, t0, t1, number
        self.x0, self.x1 = (int(along(t)) + s * CRACK * trim for t, s in ((t0, 1), (t1, -1)))
        self.y0, self.y1 = y0 + CRACK * (trim and y0 > 0), y1 - CRACK * (trim and y1 < HEIGHT)
        self.w, self.h, self.sideways = self.x1 - self.x0, self.y1 - self.y0, name == SIDEWAYS
        self.shown = (self.h, self.w) if self.sideways else (self.w, self.h)

    def psi(self, turn):
        """The angle followed along the piece: right up to one whole number, which is what strip_unroll has to find."""
        return turn - self.number

    def uv(self, x, y):
        """A point of the sheet on the piece as the page shows it."""
        return (self.h - (y - self.y0), x - self.x0) if self.sideways else (x - self.x0, y - self.y0)

    def uv_step(self, dx, dy):
        return (-dy, dx) if self.sideways else (dx, dy)


def make_pieces(rng):
    pieces = []
    for t in range(TURNS):
        for k in range(ALONG):
            for d in range(DOWN):
                if (t, k, d) != MISSING:
                    pieces.append(Piece((t, k, d), t + k / ALONG, t + (k + 1) / ALONG, d * HEIGHT // DOWN,
                                        (d + 1) * HEIGHT // DOWN, int(rng.integers(-4, 5))))
    t, k, d = COPIED
    for name in "copy", "lost":             # nothing is known about where the second one belongs
        pieces.append(Piece(name, t + (k + .25) / ALONG, t + (k + .75) / ALONG, 100, 280, int(rng.integers(-4, 5)), trim=False))
    return pieces


# ---------------------------------------------------------------- what the scan tells


class Rows:
    """Records of one section, collected one by one."""

    def __init__(self, name):
        self.dtype, self.rows = tables.INPUT[name], []

    def add(self, *values):
        self.rows.append(values)

    def done(self):
        return np.array(self.rows, self.dtype)


def make_tables(pieces, rng):
    at = {p.name: i for i, p in enumerate(pieces)}
    patch, join, layer, sample, contact = (Rows(n) for n in ("patch", "join", "layer", "sample", "contact"))
    cols, bands = 4, 2                      # patches of a piece
    first = {}                              # piece -> its first patch
    turn_of = []                            # true turn of every patch

    largest = max(range(len(pieces)), key=lambda i: pieces[i].w * pieces[i].h)
    for i, p in enumerate(pieces):
        # The largest piece brings its right number and keeps it.  The others bring a wrong one or none.
        own = p.number if i == largest else tables.NO_TURN if rng.random() < .4 else p.number + int(rng.integers(1, 4))
        first[i] = len(patch.rows)
        for a in range(cols):
            for b in range(bands):
                turn = p.t0 + (a + .5) / cols * (p.t1 - p.t0)
                patch.add(i, own, p.psi(turn), p.y0 + (b + .5) / bands * p.h, p.w * p.h / (cols * bands))
                turn_of.append(turn)

    def cell(i, a, b):
        return first[i] + a * bands + b

    def link(i, j, a, b, weight, length, closed=0, same_place=True):
        """A join: patch a of piece i goes on as patch b of piece j, so number[j] - number[i] = m.  same_place=False: a wrong
        one, which takes two layers for one."""
        psi_a, psi_b = patch.rows[a][2], patch.rows[b][2]
        step_in = turn_of[b] - turn_of[a] if same_place else 0.0
        join.add(a, b, round(psi_a - psi_b + step_in), closed, weight, length)

    def touch(i, j, spots, same_place=True):
        """A contact: points of piece i's rim and, across the crack, of piece j's."""
        for (x, y), (x2, y2), t_i, t_j in spots:
            p, q = pieces[i], pieces[j]
            gap = np.array(p.uv_step(x2 - x, y2 - y) if same_place else (0, 0)) + rng.normal(0, .7, 2)
            contact.add(i, j, round(p.psi(t_i) - q.psi(t_j)), *p.uv(x, y), *q.uv(x2, y2), *gap)

    for i, p in enumerate(pieces):
        for a in range(cols):               # joins inside the piece: the mesh made them
            for b in range(bands):
                if a + 1 < cols:
                    link(i, i, cell(i, a, b), cell(i, a + 1, b), 4., p.h / bands, closed=1)
                if b + 1 < bands:
                    link(i, i, cell(i, a, b), cell(i, a, b + 1), 4., p.w / cols, closed=1)
        for _ in range(150):                # measured points, 1 px off
            t, y = p.t0 + rng.random() * (p.t1 - p.t0), p.y0 + rng.random() * p.h
            u, v = p.uv(along(t), y)
            sample.add(i, p.psi(t), y, RADIUS - PITCH * t, u + rng.normal(), v + rng.normal())
        if not isinstance(p.name, tuple):
            continue
        t, k, d = p.name

        beside, below = at.get((t + (k + 1) // ALONG, (k + 1) % ALONG, d)), at.get((t, k, d + 1))
        if beside is not None:              # the sheet goes on along the roll
            q = pieces[beside]
            if SLIPPED not in (p.name, q.name):
                for b in range(bands):
                    link(i, beside, cell(i, cols - 1, b), cell(beside, 0, b), 3., p.h / bands)
            ys = p.y0 + (np.arange(40) + .5) / 40 * p.h
            touch(i, beside, [((p.x1, y), (q.x0, y), p.t1, q.t0) for y in ys])
        if below is not None:               # and down the roll
            q = pieces[below]
            if SLIPPED not in (p.name, q.name):
                for a in range(cols):
                    link(i, below, cell(i, a, bands - 1), cell(below, a, 0), 3., p.w / cols)
            s = (np.arange(40) + .5) / 40
            touch(i, below, [((p.x0 + c * p.w, p.y1), (q.x0 + c * q.w, q.y0), t0, t0) for c, t0 in zip(s, p.t0 + s * (p.t1 - p.t0))])

        inner = [at[t2, k, d] for t2 in range(t + 1, TURNS) if (t2, k, d) in at]
        for hit, j in enumerate(inner[:2], 1):      # rays inwards: the next layer of the mesh, the next but one
            apart = pieces[j].name[0] - t           # turns; the scan shows them as sheets, with some doubt
            chance = np.zeros(tables.LAYER_TURNS)
            chance[[apart - 1, apart, apart + 1]] = (0., .95, .05) if hit == apart else (.15, .8, .05)
            for a in range(cols):
                for b in range(bands):
                    c, e = cell(i, a, b), cell(j, a, b)
                    layer.add(c, e, round(patch.rows[e][2] - patch.rows[c][2]), hit, 450., chance)

    slipped, outside = at[SLIPPED], at[SLIPPED[0] - 1, SLIPPED[1], SLIPPED[2]]
    for a in range(cols):                   # the wrong joins: as if the two layers were one
        link(outside, slipped, cell(outside, a, 0), cell(slipped, a, 0), 6., 200., same_place=False)
    p, q = pieces[outside], pieces[slipped]
    s = (np.arange(40) + .5) / 40
    touch(outside, slipped, [((p.x0 + c * p.w, p.y0 + 50), (q.x0 + c * q.w, q.y0 + 50), p.t0 + c * (p.t1 - p.t0), q.t0 + c * (q.t1 - q.t0))
                             for c in s], same_place=False)
    copied, copy = at[COPIED], at["copy"]
    link(copied, copy, cell(copied, 1, 0), cell(copy, 0, 0), 3., 100.)

    out = {r: v.done() for r, v in (("patch", patch), ("join", join), ("layer", layer), ("sample", sample), ("contact", contact))}
    out["box"] = np.array([HEIGHT], tables.INPUT["box"])
    left = (PAGE_W - OLD_ROW) // 2
    out["row"] = np.array([(0, OLD_ROW, left, 0), (OLD_ROW, 2 * OLD_ROW, left, ROW_STEP)], tables.INPUT["row"])
    return out


# ---------------------------------------------------------------- the old page


def colour(x, y):
    """The colour of a pixel says where on the sheet it belongs (x below 8192, y below 1024); never black."""
    return np.stack([x & 255, 128 | x >> 8 | y >> 8 << 5, y & 255], -1).astype("u1")


def place_of_colour(c):
    c = c.astype(int)
    return c[..., 0] | (c[..., 1] & 31) << 8, c[..., 2] | (c[..., 1] >> 5 & 3) << 8


def make_page(pieces, rng):
    """Pack the pieces three deep in random order; the sixth column of them crosses the break between the two rows."""
    strip = np.zeros((ROW_H, 2 * OLD_ROW, 3), "u1")
    owner = np.zeros((ROW_H, 2 * OLD_ROW), "u2")
    record = np.zeros(len(pieces), tables.INPUT["piece"])
    for n, i in enumerate(rng.permutation(len(pieces))):
        p = pieces[i]
        x, y = np.meshgrid(np.arange(p.x0 - FRINGE, p.x1), np.arange(p.y0, p.y1))
        kind = np.where(x < p.x0, GROWN, MEASURED)
        if isinstance(p.name, tuple):       # a hole that was filled with papyrus of another piece
            kind[(x - p.x0) // 60 + 100 * ((y - p.y0) // 60) == 101] = ATTACHED
        code = (1 + 3 * i + kind | kind << 14).astype("u2")
        px = colour(x, y)
        ox, oy = 20 + n // 3 * 545, 20 + n % 3 * 505
        x0, y0 = ox - FRINGE * (not p.sideways), oy - FRINGE * p.sideways
        if p.sideways:
            code, px = code.T[:, ::-1], px.transpose(1, 0, 2)[:, ::-1]
        area = slice(y0, y0 + code.shape[0]), slice(x0, x0 + code.shape[1])
        assert not owner[area].any()
        owner[area], strip[area] = code, px
        w, h = p.shown
        record[i] = 100 + i, w / 2, h / 2, ox + w / 2, oy + h / 2, 0, w * h
    left = (PAGE_W - OLD_ROW) // 2
    page = np.zeros((2 * ROW_STEP + REST, PAGE_W, 3), "u1")
    codes = np.zeros((2 * ROW_STEP, PAGE_W), "u2")
    for r in range(2):
        part = slice(r * OLD_ROW, (r + 1) * OLD_ROW)
        page[r * ROW_STEP:r * ROW_STEP + ROW_H, left:left + OLD_ROW] = strip[:, part]
        codes[r * ROW_STEP:r * ROW_STEP + ROW_H, left:left + OLD_ROW] = owner[:, part]
    page[2 * ROW_STEP:] = rng.integers(0, 256, page[2 * ROW_STEP:].shape)
    owners = np.array([(0, -1)] + [(1000 * k + i, i) for i in range(len(pieces)) for k in range(3)], tables.INPUT["owner"])
    return page, codes, record, owners


# ---------------------------------------------------------------- run and compare


def make(folder, seed=1):
    """Write roll.tab, owner.tif and old.tif.  Returns the truth."""
    rng = np.random.default_rng(seed)
    pieces = make_pieces(rng)
    table = make_tables(pieces, rng)
    page, codes, table["piece"], table["owner"] = make_page(pieces, rng)
    tables.save(folder / "roll.tab", {name: table[name] for name in tables.INPUT})
    tifffile.imwrite(folder / "owner.tif", codes, tile=(TILE, TILE), photometric="minisblack")
    tifffile.imwrite(folder / "old.tif", page, tile=(TILE, TILE), photometric="rgb")
    return pieces


def run(tool, folder):
    """The three commands.  Their messages go to run.log."""
    f = {n: str(folder / n) for n in ("roll.tab", "turns.tab", "owner.tif", "old.tif", "new.tif", "covered.tif", "plan", "plan.tab")}
    with open(folder / "run.log", "w") as log:
        for args in (["--turns", f["roll.tab"], f["turns.tab"]],
                     ["--plan", f["roll.tab"], f["owner.tif"], f["plan"]],
                     ["--page", f["roll.tab"], f["plan.tab"], f["owner.tif"], f["old.tif"], f["new.tif"], f["covered.tif"]]):
            code = subprocess.run([str(tool), *args], stdout=log, stderr=log).returncode
            if code:
                raise RuntimeError(f"strip_unroll {args[0]} failed with exit code {code}, see {folder / 'run.log'}")


def positions(place, piece, i, u, v):
    """Where points (u, v) of pieces i lie on the strip, for places (x, y, angle) of their centres."""
    c, s = np.cos(place["angle"][i]), np.sin(place["angle"][i])
    du, dv = u - piece["u"][i], v - piece["v"][i]
    return place["x"][i] + c * du - s * dv, place["y"][i] + s * du + c * dv


def contact_distance(place, table, meets):
    c = table["contact"][meets]
    x, y = positions(place, table["piece"], c["p"], c["pu"] + c["gap_u"], c["pv"] + c["gap_v"])
    x2, y2 = positions(place, table["piece"], c["q"], c["qu"], c["qv"])
    return np.hypot(x2 - x, y2 - y)


def check_turns(pieces, turn, what):
    """One fault for every piece on a wrong turn.  Nothing tells the turn of the lost piece."""
    return [f"{what}: piece {i} at {p.name} got number {turn[i]}, not {p.number}"
            for i, p in enumerate(pieces) if p.name != "lost" and turn[i] != p.number]


def check_plan(pieces, table, plan):
    faults, place = check_turns(pieces, plan["place"]["turn"], "plan"), plan["place"]
    for i, p in enumerate(pieces):
        want = {"copy": 1, "lost": 2}.get(p.name, 0)
        if place["parked"][i] != want:
            faults.append(f"plan: piece {i} at {p.name} is parked {place['parked'][i]}, not {want}")
        turned = np.degrees(place["angle"][i]) - (-90 if p.sideways else 0)
        if want == 0 and abs((turned + 180) % 360 - 180) > 1:
            faults.append(f"plan: piece {i} at {p.name} is turned {turned:.1f} degrees too far")
    # The contacts of the slipped piece with the layer outside it are real, but the two do not meet on the sheet.
    c, number = table["contact"], np.array([p.number for p in pieces])
    meets = number[c["q"]] - number[c["p"]] == c["step"]
    far = contact_distance(place, table, meets)
    if np.median(far) > CONTACT_PX or far.max() > WORST_PX:
        faults.append(f"plan: the two sides of the contacts lie {np.median(far):.1f} px apart in the median, {far.max():.1f} px at most")
    return faults, far, contact_distance(table["piece"], table, meets)


def check_page(pieces, plan, folder):
    """Every pixel of the new page is at its place on the sheet (one shift for all of them), and all are accounted for."""
    faults, cut = [], plan["cut"]
    old, new, covered = (tifffile.imread(folder / f) for f in ("old.tif", "new.tif", "covered.tif"))
    report = json.loads((folder / "new.tif.json").read_text())
    offset = json.loads((folder / "plan.json").read_text())["box_top_line"]
    found = []
    parked = 0
    for r in range(len(cut) - 1):
        left = (PAGE_W - (cut[r + 1] - cut[r])) // 2
        row = new[r * ROW_STEP:r * ROW_STEP + ROW_H]
        y, x = np.nonzero(row.any(-1))
        band = y > offset + HEIGHT + 100                    # the parked pieces lie under the roll
        parked += int(band.sum())
        y, x = y[~band], x[~band]
        sx, sy = place_of_colour(row[y, x])
        found.append(np.stack([x - left + cut[r] - sx, y - sy]))
    off = np.concatenate(found, 1).astype(float)
    off = np.hypot(*(off - np.median(off, 1, keepdims=True)))
    if off.max() > PIXEL_PX:
        faults.append(f"page: a pixel lies {off.max():.1f} px from its place; {np.mean(off > PIXEL_PX):.2%} are more than {PIXEL_PX:.0f} px off")
    small = sum((p.w + FRINGE) * p.h for p in pieces if not isinstance(p.name, tuple))
    if parked != small:
        faults.append(f"page: {parked} px of parked pieces, not {small}")
    total = {k: sum(report[k].values()) for k in ("pixels", "shown", "directly_covered", "deeper", "outside")}
    lost = total["pixels"] + report["drawn_more_by_turning"] - sum(total[k] for k in ("shown", "directly_covered", "deeper", "outside"))
    if total["pixels"] != int(old[:2 * ROW_STEP].any(-1).sum()) or total["shown"] != int(new[:2 * ROW_STEP].any(-1).sum()) or \
            total["directly_covered"] != int(covered.any(-1).sum()) or lost or report["coloured_without_owner"]:
        faults.append(f"page: the counts do not add up: {total}, {lost} unaccounted")
    if total["outside"] > 2 * EDGE_PX * HEIGHT:
        faults.append(f"page: {total['outside']} px fell off the ends of the strip")
    if not np.array_equal(old[2 * ROW_STEP:], new[2 * ROW_STEP:]):
        faults.append("page: the lines under the rows changed")
    return faults, off, total


def check(pieces, folder):
    """All faults, and a few lines to print."""
    table = tables.load(folder / "roll.tab", tables.INPUT)
    turn = tables.load(folder / "turns.tab", tables.TURNS)["piece"]
    plan = tables.load(folder / "plan.tab", tables.PLAN)
    wrong = check_turns(pieces, turn, "turns")
    faults, now, before = check_plan(pieces, table, plan)
    bad, off, total = check_page(pieces, plan, folder)
    whole = len(pieces) - 1
    lines = [f"turns     {whole - len(wrong)} of {whole} pieces on their turn; one has nothing that tells it",
             f"contacts  the two sides lie {np.median(now):.1f} px apart in the median, {now.max():.1f} px at most "
             f"(on the old page {np.median(before):,.0f} px)",
             f"page      every pixel within {off.max():.1f} px of its place: {total['shown']:,} shown, "
             f"{total['directly_covered']:,} under other papyrus on the second page, {total['deeper'] + total['outside']:,} on neither"]
    return wrong + faults + bad, lines


def find_tool():
    name = "strip_unroll" + (".exe" if os.name == "nt" else "")
    places = [os.environ.get("STRIP_UNROLL"), ROOT / "build/Release" / name, ROOT / "build" / name, shutil.which("strip_unroll")]
    return next((Path(p) for p in places if p and Path(p).is_file()), None)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tool", type=Path, help="strip_unroll; default: $STRIP_UNROLL, then build/, then the PATH")
    parser.add_argument("--out", type=Path, help="keep the files here; default: a temporary folder")
    parser.add_argument("--seed", type=int, default=1, help="another roll")
    args = parser.parse_args()
    tool = args.tool or find_tool()
    if tool is None or not tool.is_file():
        print("strip_unroll not found: build it (docs/PLACEMENT.md) or pass --tool", file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory() as scratch:
        folder = args.out or Path(scratch)
        folder.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()
        pieces = make(folder, args.seed)
        print(f"roll      {len(pieces)} pieces of a sheet of {TURNS} turns, {along(TURNS) - MARGIN:,.0f} px long")
        run(tool.resolve(), folder)
        faults, lines = check(pieces, folder)
        print(*lines, sep="\n")
        for fault in faults:
            print("WRONG", fault)
        print(f"{'FAILED' if faults else 'PASS'} in {time.perf_counter() - start:.1f} s" + (f", files in {folder}" if args.out else ""))
    return 1 if faults else 0


if __name__ == "__main__":
    sys.exit(main())
