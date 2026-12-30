# Competing close-ups

A [close-up](CLOSEUPS.md) rebuilds one region of a sheet. On a page with
hundreds of pieces, growing each of them into the blank space beside it raises
a new question: two pieces can reach the same papyrus, and only one of them may
show it.

This library (December 2026) grows many pieces at once, carries growth across
narrow cracks, and then decides in the scan, not on the page, who shows what.
It is an offline step. It changes no mesh, reads no ink and leaves the
annotator and the reader alone. What it returns are proposed positions. A
position is inferred from the surface prediction and the CT. Two regions that
meet on the page are not proven to be joined.

## Build and try it

```sh
cmake --build build --config Release --target closeup_ownership
python examples/closeup_ownership/demo.py
```

The [example](../examples/closeup_ownership/demo.py) needs numpy and takes a
second. It makes a small scan of a wavy sheet with a crack and a second layer
below it, runs every step from Python and compares each position with the truth.
Copy its declarations to call the library from your own code.

The library is one source file and needs nothing else, so it also builds without
CMake:

```sh
g++ -std=c++17 -O2 -fopenmp -ffp-contract=off -shared -fPIC \
    scripts/first_letters/closeup_crack_front.cpp -o libcloseup_ownership.so
```

```bat
cl /O2 /EHsc /std:c++17 /openmp /LD scripts\first_letters\closeup_crack_front.cpp /Fe:closeup_ownership.dll
```

The tests are `closeup_owned_test`, `closeup_crack_front_test` and
`closeup_ownership_example` in ctest, and
`python scripts/first_letters/closeup_ownership_test.py` for the scores.

## The steps

1. **Grow.** `propose_frame` grows every piece from its rim into the blank
   pixels of its image, one ring at a time. A new pixel is placed one step
   further along the sheet and then moved onto the middle of the predicted
   papyrus there. Growth stops where the prediction ends, is too thick or
   fits two layers equally well, where the surface bends too fast, and at the
   edge of the blank area.
2. **Cross cracks.** `crack_wave` does the same and tries to cross gaps in the
   prediction of up to eight pixels, if the CT shows the sheet going on
   ([below](#crack-repair)).
3. **Find the neighbours.** Each position names the nearest known piece within
   3.25 voxels (`support`). Where growth runs over a piece that has no place
   yet, the difference between the two coordinates says where that piece
   belongs.
4. **Rank.** If a piece could go to several places, compare the candidates with
   evidence that was not used to find them. `closeup_ownership.py` has the
   scores we used. Their weights were chosen by hand on one scroll. They are
   not probabilities.
5. **Decide.** `resolve` in the same file gives every place in the scan to one
   claim: positions within 1.75 voxels of each other cannot both stay unless
   they are neighbouring pixels of one surface. It then runs again to show that
   no overlap is left.
6. **Check and put together.** Test the survivors against the triangles of all
   placed meshes (`check_faces`), against earlier close-ups (`exclude_prior`)
   and once more by rounded voxel (`audit_voxels`). Drop regions that lost
   their connection. If a whole piece moves, `validate_transfer` checks that no
   pixel is lost, doubled or put on top of another.

## Data

Scan positions are `float32` in voxels, in the order z, y, x. Pieces are
numbered from 0.

**The scan and the pieces: `ownership_open`**

| Argument | Meaning |
|---|---|
| `bits` | The surface prediction, one bit per voxel, in whole blocks of 128³ (262,144 bytes each) in z, y, x order. Within a block x runs fastest and the lowest bit of a byte comes first: `np.packbits(block, bitorder="little")`. Every block must be there. Keep this array until `ownership_free`. |
| `box` | Six `int32`: the voxel where the first block starts, then the number of blocks, each as z, y, x. A box of more than about 490,000 blocks (79 a side) is refused. |
| `points`, `uv`, `n` | All mesh vertices: scan position and `float64` atlas position. |
| `mid`, `count` | Where the pieces lie in the atlas: piece k has the vertices with `mid[k-1]` < x ≤ `mid[k]`. `count` pieces have `count - 1` such borders. |
| `used` | One byte a piece: 1 if it has a place on the page, 0 if not. |
| `fixes`, `extra` | Points of earlier close-ups: z, y, x and the piece number, all `float32`. May be null and 0. |
| `stats` | Four zeroed `int64`: points outside the box, of pieces without a place, of pieces with one, and of earlier close-ups. |

**One image: `propose_frame` and `sweep_frame`**

| Argument | Meaning |
|---|---|
| `mask`, `width`, `height` | For each column x two bit rows over y, of `(height + 7) / 8` bytes each: first the blank pixels to grow into, then the pixels that are taken. Lowest bit first. |
| `seeds`, `count` | Where and how the sheet goes on at the rim, 14 `float32` each: x, y on the image; scan position; scan step for one pixel along x; the same along y; piece number + 1, negative if the image shows the other side of the sheet; x, y on the piece (for your own use). A rim pixel takes the nearest seed within five pixels. |
| `left`, `right` | The columns to write. Wide images can be worked in bands: growth from 392 columns further out (776 for `propose_frame`) is taken into account, so pass the seeds there too. |
| `file` | Gets the positions, as `closeup_ownership.SITE` records of 44 bytes. |
| `conflicts` | Gets up to 4,096 places where another piece stopped `sweep_frame`, four `int32` each: x, y, the growing piece and the other one. `propose_frame` leaves it empty. |
| `stats` | 24 zeroed `int64` with counts per outcome (`CF_*` in `src/flatten/closeup_f0_profile.inc`). |

A `SITE` holds x, y and the piece, the scan position and unit normal, the number
of steps from the rim (`d`), a cost (`quality`, lower is better) and `support`,
the nearest known piece + 1 or 0.

`sweep_frame` stops at papyrus that a placed piece already shows, and after 384
steps. `propose_frame` grows on, notes it in `support`, and stops after 768
steps. Both stop after 64 steps without a known piece beside them.

The seeds must lie on the predicted papyrus. In the example growth still works
with a mesh a quarter voxel off its middle, gets unreliable at half a voxel and
fails at one.

The functions return 0, or a negative number for bad arguments and files that
cannot be written. `ownership_open` returns null.

A call grows one image on one thread. For many images, run several calls at the
same time on one context, each with its own files and `stats`.

## Crack repair

`crack_wave` takes the arguments of `propose_frame` up to `right`, and
between them the CT:

- `cubes` holds one pointer for each 128³ block of 8-bit CT, in z, y, x order,
  and `shape` the number of blocks along z, y and x. Both start at the origin
  of the **scan**, not of the box. A null pointer means that the block is
  missing.
- `limit` is the largest number of steps from the rim (1 to 4,096). For bands,
  pass seeds from `limit` + 10 columns further out.
- `maximum` is the widest gap to cross, 0 to 8 pixels. 0 switches the repair
  off, for a comparison.
- `file` gets records of 48 bytes: a `SITE` and an `int32` that is 0 for
  ordinary growth, 1 for a repaired pixel and 2 for growth behind a crossing.
- `stats` are 56 zeroed `int64`. Number 31 counts repaired pixels.

A gap is crossed only if all of this holds:

- Both sides lie on predicted papyrus. Where nothing is known on the far side
  yet, two pixels in a row have to land on it, straight ahead.
- The CT along the normal changes little from pixel to pixel across the whole
  gap, and clearly less than against a profile six voxels off, where the next
  layer would be. Values are read in the scan, never interpolated over the gap.
- Length, slope and the orientation of the new triangles are those of one
  smooth surface.
- No pixel in between is outside the blank area, and neither side is itself a
  repair.

A crossing that fails is taken back completely. At the end, positions on papyrus
that a placed piece already shows are removed, and then regions of fewer than 24
pixels or with fewer than two pixel edges along a piece.

## Results on PHerc0139

On the four outer rows of a page of the whole roll, these steps added 114.9 cm²
to 1,537.3 cm² (+7.5%):

| Step | Added |
|---|---:|
| Growth that stops at papyrus already shown | 31.8 cm² |
| Competing growth | 50.0 cm² |
| Growth with crack repair | 33.1 cm² |

Of the last step, 3.6 cm² are the repaired gaps, 20.0 cm² lie behind them and
9.5 cm² are ordinary growth. In these rows the number of separate fragments on
the page fell from 11,989 to 5,970.

We ran the crack repair on and off on the same 19 bands with the same rules:

| | Pixels |
|---|---:|
| Without repair | 2,010,216 |
| With repair | 3,245,129 (+61%) |
| Only with repair | 1,580,549 |
| Only without | 345,636 |

These are areas of inferred positions. Fewer fragments on a page do not prove
that the regions join in the papyrus: we have no independent check of that, and
no test on another scroll.

## Notes for developers

- `ink_closeup` and this library share one profile test,
  `src/flatten/closeup_f0_profile.inc`. The bridge in `closeup_f0bridge.h` got
  an optional `accept` callback that can refuse a position before it is used.
  `ink_closeup` does not set it, and its results are unchanged.
- The pinned engines keep the bridge they were recorded with. For that,
  `engines/base` now has its own copy of the old header.
- Each `.cpp` includes the parts it needs. Compile one per target and never link
  two of them together.
