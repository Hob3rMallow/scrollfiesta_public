"""Split a solved Global atlas into connected review charts before projecting columns.

Keep all original triangles, world coordinates, joins and sample phases. A chart
owns one vertex-connected surface. Small surfaces share compact tray frames
whose total coverage is strictly below the reader's kibble threshold.
"""
import csv
import hashlib
from pathlib import Path
import json
import struct

import numpy as np

LIMIT = 250_000
STEP = 2_000_000
MESH = "global_surface.vmesh"
FRAME = "global_surface_frame.i32"
SIDECARS = {"global_surface_chart.i32": 4, "global_surface_support.u8": 1}
COLUMNS = "frame,x0,width,height,depth,islands,retained_pixels,bridge_pixels"
SPEC = "global-connected-review-v1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def chunks(length):
    for i in range(0, length, STEP):
        yield slice(i, min(i+STEP, length))


def groups(tr, comp, nv):
    # Solver components use edge connectivity. Unite point contacts too, so a
    # shared vertex is never duplicated or moved two different ways.
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    require(len(comp) == len(tr) and 0 <= comp.min() <= comp.max() < len(comp), "Face component ids")
    n = int(comp.max())+1
    index = np.full(nv, -1, np.int32)
    for s in chunks(len(tr)):
        require(tr[s].min() >= 0 and tr[s].max() < nv, "Face indices")
        index[tr[s]] = comp[s, None]
    require(index.min() >= 0, "Unused atlas vertices")
    left, right = [], []
    for s in chunks(len(tr)):
        assigned = index[tr[s]]
        i, j = np.nonzero(assigned != comp[s, None])
        left.append(assigned[i, j])
        right.append(comp[s][i])
    a, b = np.concatenate(left), np.concatenate(right)
    graph = coo_matrix((np.ones(len(a), dtype=bool), (a, b)), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    index = labels[index]
    for s in chunks(len(tr)):
        require(np.all(index[tr[s]] == labels[comp[s], None]), "Split triangle")
    return labels, index



def raster_contacts(src, tr, uv, frame, labels, index, library, threads):
    """Preserve even a shared pixel centre with no shared mesh vertex."""
    import ctypes as ct
    with (src/"frames.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    names = np.array([int(r["frame"]) for r in rows])
    require(np.all(np.diff(names) > 0) and frame.min() >= 0 and frame.max() <= names[-1] < len(tr),
            "Invalid frame ids")
    lookup = np.full(names[-1]+1, -1, np.int32)
    lookup[names] = np.arange(len(names))
    pages = lookup[frame]
    table = np.array([[int(r[k]) for k in ("x0", "width", "height")] for r in rows], np.int32)
    want = np.array([int(r["retained_pixels"])+int(r["bridge_pixels"]) for r in rows], np.int64)
    require(pages.min() >= 0 and (table[:, 1:] > 0).all() and len(tr) < 2**31, "Frame bounds")
    merge = np.arange(len(labels), dtype=np.int32)
    coverage = np.zeros_like(want)
    contacts = np.zeros_like(want)
    dll = ct.CDLL(str(library.resolve(strict=True)))
    scan = dll.gc_pixel_contacts
    scan.argtypes = [ct.c_int]+[ct.c_void_p]*4+[ct.c_int]+[ct.c_void_p]*4+[ct.c_int]
    scan.restype = ct.c_int
    args = [tr, uv, pages, index, table, merge, coverage, contacts]
    require(all(x.flags.c_contiguous for x in args) and index.dtype == np.int32 and
            tr.dtype == np.int32 and uv.dtype == np.float64, "Unexpected raster ABI")
    peak = int(np.max(table[:, 1].astype(np.int64)*table[:, 2]))*4
    workers = max(1, min(threads, 16, (10 << 30)//peak))
    rc = scan(len(tr), *[x.ctypes.data for x in args[:4]], len(rows),
              *[x.ctypes.data for x in args[4:]], workers)
    require(rc == 0 and np.array_equal(want, coverage), f"Source coverage differs from ledger ({rc})")
    while not np.array_equal(merge[merge], merge):
        merge = merge[merge]
    count = int(contacts.sum())
    print("Shared raster samples", count, flush=True)
    if count:
        return merge[labels], merge[index], count
    return labels, index, 0

def check_centres(points):
    """Match gc_pixel_contacts at pixel centres, including the edge tolerance."""
    import math
    def edge(a, b, p):
        return (b[0]-a[0])*(p[1]-a[1]) - (b[1]-a[1])*(p[0]-a[0])

    tol = 1.e-7
    for a, b, c in points:
        require(edge(a,b,c) > 1.e-8, "Invalid zero-coverage face")
        x, y = zip(a,b,c)
        # A small or narrow triangle can be entirely between sample centres.
        for j in range(math.ceil(min(y)-.5-tol), math.floor(max(y)-.5+tol)+1):
            for i in range(math.ceil(min(x)-.5-tol), math.floor(max(x)-.5+tol)+1):
                p = i+.5, j+.5
                require(min(edge(a,b,p), edge(b,c,p), edge(c,a,p)) < -tol,
                        "Missing surface coverage at a real pixel centre")


def unsampled_faces(tr, comp, labels, parent, counts, uv):
    """Return only faces of groups explicitly present in the ledger with zero samples."""
    empty = (parent >= 0) & (counts[:, 1:].sum(axis=1) == 0)
    if not np.any(empty):
        return None
    by_id = empty[labels]
    ids = np.concatenate([s.start + np.flatnonzero(by_id[comp[s]]) for s in chunks(len(comp))])
    require(np.array_equal(np.unique(labels[comp[ids]]), np.flatnonzero(empty)),
            "Unaccounted zero-coverage group")
    faces = tr[ids]
    check_centres(uv[faces])
    print("Verified groups between pixel centres", int(empty.sum()), "faces", len(faces), flush=True)
    return faces


def measure(src, uv, frame, index, labels):
    n = len(labels)
    parent = np.full(n, -1, np.int32)
    lo = np.full((n, 2), np.inf)
    hi = np.full((n, 2), -np.inf)
    for s in chunks(len(index)):
        require(np.isfinite(uv[s]).all(), "Nonfinite UVs")
        parent[index[s]] = frame[s]
        np.minimum.at(lo, index[s], uv[s])
        np.maximum.at(hi, index[s], uv[s])
    for s in chunks(len(index)):
        require(np.array_equal(parent[index[s]], frame[s]), "Cross-frame component")
    lo[parent < 0] = hi[parent < 0] = 0
    low = np.floor(lo).astype(np.int64)
    wh = np.ceil(hi).astype(np.int64)-low+1
    counts = np.zeros((n, 3), np.int64)
    seen = np.zeros(n, bool)
    with (src/"components.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            c = int(row["component"])
            require(0 <= c < n and not seen[c], "Duplicate or invalid component")
            seen[c] = True
            i = labels[c]
            require(parent[i] == int(row["frame"]), "Stale component map")
            retained, bridge = int(row["rerasterized_pixels"]), int(row["bridge_pixels"])
            require(min(retained, bridge) >= 0, "Negative surface coverage")
            counts[i] += [1, retained, bridge]
    require(np.array_equal(counts[:, 0] > 0, parent >= 0), "Missing surface coverage record")
    return parent, low, wh, counts


def sampled_pages(parent, wh, counts, depth):
    mass = counts[:, 1:].sum(axis=1)
    for i in np.flatnonzero(mass >= LIMIT):
        yield [(i, 0, 0)]
    # Shelves of similar height with four pixels of clearance. No tray page,
    # even when projected to one X interval, can qualify as a main piece.
    tiny = np.flatnonzero((mass > 0) & (mass < LIMIT))
    shelf = []
    x = y = h = used = 0
    for i in sorted(tiny, key=lambda j: (depth[parent[j]], -wh[j, 1], -wh[j, 0], j)):
        w, t = wh[i]
        if x and x+w > 1024:
            x, y, h = 0, y+h+4, 0
        if shelf and (used+mass[i] >= LIMIT or y+t > 1024 or
                      depth[parent[i]] != depth[parent[shelf[0][0]]]):
            yield shelf
            shelf = []
            x = y = h = used = 0
        shelf.append((i, x, y))
        x += w+4
        h = max(h, t)
        used += mass[i]
    if shelf:
        yield shelf


def pages(parent, wh, counts, depth):
    # Geometry between pixel centres still needs a UV translation. Reserve a
    # separate row on a nonempty tray of the same depth. Never create an empty
    # reader page, inflate the pixel count or add a fragment to a main chart.
    mass = counts[:, 1:].sum(axis=1)
    pending = {}
    for i in np.flatnonzero((parent >= 0) & (mass == 0))[::-1]:
        pending.setdefault(depth[parent[i]], []).append(i)
    for page in sampled_pages(parent, wh, counts, depth):
        first = page[0][0]
        waiting = pending.get(depth[parent[first]])
        if waiting and mass[first] < LIMIT:
            x, y = 0, max(y+wh[i, 1] for i, _, y in page)+4
            while waiting:
                i = waiting[-1]
                w, h = wh[i]
                if x+w > 1024 or y+h > 1024:
                    break
                page.append((waiting.pop(), x, y))
                x += w+4
        yield page
    require(not any(pending.values()), "No compatible populated tray for zero-coverage geometry")


def arrange(src, dest, parent, low, wh, counts):
    with (src/"frames.csv").open(newline="") as stream:
        original = {int(r["frame"]): r for r in csv.DictReader(stream)}
    depth = {k: int(r["depth"]) for k, r in original.items()}
    totals = {k: np.zeros(2, np.int64) for k in original}
    shift = np.zeros_like(low)
    target = np.full(len(parent), -1, np.int32)
    start = main = tray = 0
    with (dest/"frames.csv").open("x", newline="") as frames, (dest/"translations.csv").open("x", newline="") as out:
        writer = csv.writer(frames, lineterminator="\n")
        writer.writerow(COLUMNS.split(","))
        changes = csv.writer(out)
        changes.writerow("group,original_frame,frame,x0,y0,width,height,du,dv,retained,bridge".split(","))
        for page, pieces in enumerate(pages(parent, wh, counts, depth)):
            width = height = 0
            islands = retained = bridge = 0
            for i, x, y in pieces:
                require(target[i] == -1, "Duplicate placement")
                target[i] = page
                shift[i] = (start+x, y)-low[i]
                width = max(width, x+wh[i, 0])
                height = max(height, y+wh[i, 1])
                islands += counts[i, 0]
                retained += counts[i, 1]
                bridge += counts[i, 2]
                totals[parent[i]] += counts[i, 1:]
                changes.writerow([i, parent[i], page, *low[i], *wh[i], *shift[i], *counts[i, 1:]])
            writer.writerow([page, start, width, height, depth[parent[i]], islands, retained, bridge])
            if retained+bridge >= LIMIT:
                require(len(pieces) == 1, "Disconnected main chart")
                main += 1
            else:
                tray += retained+bridge
            start += width+32
    for k, row in original.items():
        require(list(totals[k]) == [int(row["retained_pixels"]), int(row["bridge_pixels"])],
                f"Frame {k} pixel ledger")
    require(start < 2**31 and np.array_equal(parent >= 0, target >= 0), "Invalid placement")
    return shift, target, dict(frames=page+1, main=main, tray=int(tray),
                               groups=int((target >= 0).sum()), total=int(counts[:, 1:].sum()),
                               bridge=int(counts[:, 2].sum()))


def encoded(src, out, stats, index, target, shift, uv, foff):
    # Copy the XYZ and triangle byte ranges exactly. Replace only the UV block.
    sha = hashlib.sha256()
    def copy_block(count):
        while count:
            data = original.read(min(count, 16 << 20))
            require(data, "Short mesh")
            sha.update(data)
            output.write(data)
            count -= len(data)
    with (src/MESH).open("rb") as original, (out/MESH).open("xb") as output, (out/FRAME).open("xb") as ids:
        copy_block(64+12*len(index))
        original.seek(foff)
        for s in chunks(len(index)):
            delta = shift[index[s]]
            moved = uv[s]+delta
            require(np.max(np.abs(moved-delta-uv[s])) < 1e-8, "UV translation lost precision")
            output.write(moved.tobytes())
            ids.write(target[index[s]].tobytes())
        copy_block(stats["faces"]*12)
    require((out/MESH).stat().st_size == (src/MESH).stat().st_size, "Short derivative")
    moved = np.memmap(out/MESH, "<f8", "r", 64+12*len(index), uv.shape)
    for s in chunks(len(index)):
        require(np.array_equal(moved[s], uv[s]+shift[index[s]]), "UV readback failed")
    check = hashlib.sha256()
    with (out/MESH).open("rb") as stream:
        for offset, length in ((0, 64+12*len(index)), (foff, stats["faces"]*12)):
            stream.seek(offset)
            while length:
                data = stream.read(min(16 << 20, length))
                require(data, "Truncated mesh")
                check.update(data)
                length -= len(data)
    require(check.digest() == sha.digest(), "Mesh topology or coordinates changed")
    stats["xyz_and_faces"] = sha.hexdigest()


def build(src, out, library, threads):
    path = src/MESH
    with path.open("rb") as stream:
        header = stream.read(64)
    magic, ver, order, flags, size, nv, nf, xyz, uvoff, foff = struct.unpack("<8s4I5Q", header)
    require((magic, ver, order, flags, size, xyz) == (b"VESMESH1", 1, 0x01020304, 3, 64, 64)
            and uvoff == 64+nv*12 and foff == uvoff+nv*16 and path.stat().st_size == foff+nf*12,
            "Unknown atlas mesh format")
    tr = np.memmap(path, "<i4", "r", foff, (nf, 3))
    uv = np.memmap(path, "<f8", "r", uvoff, (nv, 2))
    comp = np.memmap(src/"global_surface_component.i32", "<i4", "r")
    frame = np.memmap(src/FRAME, "<i4", "r")
    require(len(frame) == nv, "Wrong frame count")
    print("Computing connected review charts", nv, nf, flush=True)
    labels, index = groups(tr, comp, nv)
    # Validate frame confinement before passing disjoint groups to native workers.
    parent = np.full(len(labels), -1, np.int32)
    for s in chunks(nv):
        parent[index[s]] = frame[s]
    for s in chunks(nv):
        require(np.array_equal(parent[index[s]], frame[s]), "Cross-frame component")
    labels, index, shared = raster_contacts(src, tr, uv, frame, labels, index, library, threads)
    labels.tofile(out/"component_group.i32")
    parent, low, wh, counts = measure(src, uv, frame, index, labels)
    unsampled = unsampled_faces(tr, comp, labels, parent, counts, uv)
    shift, target, stats = arrange(src, out, parent, low, wh, counts)
    if unsampled is not None:
        check_centres(uv[unsampled]+shift[index[unsampled]])
        stats["unsampled_faces"] = len(unsampled)
    stats.update(vertices=nv, faces=nf, shared_samples=shared)
    print("Verifying chart translations", stats, flush=True)
    encoded(src, out, stats, index, target, shift, uv, foff)
    import shutil
    for name, size in SIDECARS.items():
        require((src/name).stat().st_size == size*nv, "Bad vertex sidecar")
        shutil.copyfile(src/name, out/name)
    return stats


def review_paths(atlas, exe):
    import sys
    filename = {"win32": "global_closeup_pixels.dll", "darwin": "libglobal_closeup_pixels.dylib"}
    return (atlas.with_name(atlas.name+"_connected"),
            exe.with_name(filename.get(sys.platform, "libglobal_closeup_pixels.so")))


def connected(atlas, dest, library, threads=8):
    """Materialize once, then require the same certified inputs and outputs on reuse."""
    src = atlas/"result"
    names = [MESH, FRAME, "frames.csv", "components.csv", "global_surface_component.i32", *SIDECARS]
    contract = dict(schema=SPEC, raster=digest(library), source=str(atlas.resolve()), limit=LIMIT,
                    inputs={name: digest(src/name) for name in names},
                    score=digest(atlas/"score.json"), audit=digest(atlas/"validation/audit.json"))
    score = json.loads((atlas/"score.json").read_bytes())
    audit = json.loads((atlas/"validation/audit.json").read_bytes())
    require(not any(audit[k] for k in ("incident", "remaining_conflicts", "out_of_band_faces")),
            "Unaudited Global surface")
    if not dest.exists():
        temp = dest.with_name(dest.name+".partial")
        out = temp/"result"
        out.mkdir(parents=True)
        stats = build(src, out, library, threads)
        require(stats["total"] == score["export"]["render_strips"]["total"] and
                all(stats[k] == score["mesh"][k] == audit[k] for k in ("vertices", "faces")),
                "Connected charts disagree with solver")
        files = {f.name: digest(f) for f in out.iterdir()}
        require(all(files[k] == contract["inputs"][k] for k in SIDECARS), "Changed vertex sidecar")
        record = dict(contract=contract, files=files, stats=stats)
        (temp/"connected.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        temp.rename(dest)
        return stats
    record = json.loads((dest/"connected.json").read_bytes())
    require(record["contract"] == contract, "Stale connected review inputs")
    require(record["files"] == {f.name: digest(f) for f in (dest/"result").iterdir()},
            "Changed connected review output")
    return record["stats"]


def check_ledger(display, ledger):
    """Every main chart must survive native strip planning as one isolated crop."""
    from bisect import bisect_right
    stats = json.loads((display/"connected.json").read_bytes())["stats"]
    with (display/"result/frames.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    starts = [int(row["x0"]) for row in rows]
    expected = [int(row["retained_pixels"])+int(row["bridge_pixels"]) for row in rows]
    tally = [0]*len(rows)
    fields = ledger["piece_fields"]
    main = []
    for record in ledger["piece_list"]:
        p = dict(zip(fields, record, strict=True))
        i = bisect_right(starts, p["x0"])-1
        require(i >= 0 and p["x0"] < p["x1"] <= starts[i]+int(rows[i]["width"]) and
                0 <= p["y0"] < p["y1"] <= int(rows[i]["height"]), "Chart crosses frame")
        px = p["covered_px"]
        tally[i] += px
        if expected[i] >= LIMIT:
            require(not p["tray"] and px == expected[i], "Split or misclassified main component")
            main.append(px/((p["x1"]-p["x0"])*(p["y1"]-p["y0"])))
        else:
            require(p["tray"], "Tray component promoted to main")
    require(tally == expected and len(main) == stats["main"] and sum(tally) == stats["total"],
            "Inconsistent chart coverage")
    return dict(main=len(main), minimum_fill=min(main, default=0),
                median_fill=float(np.median(main)) if main else 0, covered=sum(tally))


def rendered_masks(work, report, ledger):
    """Return a streaming crop reader for the complete, original frame ledger."""
    from bisect import bisect_right
    import tifffile

    root = work.resolve(strict=True)
    pieces = ledger["piece_list"]
    blocks = report["blocks"]
    require(not ledger["split_main_pieces"] and
            ledger["covered_px"] == report["complete_px"] == report["covered_px"],
            "Incomplete rendered coverage")
    ends = [b["col1"] for b in blocks]
    require(blocks and ends[-1] == ledger["source_w"] and
            all(a == b["col0"] < b["col1"] for a, b in zip([0]+ends[:-1], blocks)),
            "Noncontiguous mask windows")
    cache = {}
    def crop(j):
        nonlocal cache
        left, right, top, bottom, pixels, _, tray = pieces[j]
        require((tray or pixels >= LIMIT) and 0 <= left < right <= ends[-1] and 0 <= top < bottom,
                f"Invalid chart {j}")
        first = bisect_right(ends, left)
        cache = {k: data for k, data in cache.items() if k >= first and blocks[k]["col0"] < right}
        mask = np.zeros((bottom-top, right-left), np.uint8)
        for i in range(first, len(blocks)):
            block = blocks[i]
            x0, x1 = block["col0"], block["col1"]
            if x0 >= right:
                break
            if i not in cache:
                path = Path(block["mask"]).resolve(strict=True)
                require(path.is_relative_to(root), "Mask outside private render")
                tile = tifffile.imread(path, maxworkers=3)
                require(tile.ndim == 2 and tile.dtype == np.uint8 and tile.shape[1] == x1-x0
                        and list(tile.shape) == block["mask_shape"], f"Bad mask window {i}")
                cache[i] = tile
            tile = cache[i]
            a, b, end = max(left, x0), min(right, x1), min(bottom, len(tile))
            if end > top:
                mask[:end-top, a-left:b-left] = tile[top:end, a-x0:b-x0]
        return mask
    return crop


def check_rendered_masks(work, report, ledger):
    """Check what the reader will show, including crops spanning several CT blocks."""
    import cv2
    read_mask = rendered_masks(work, report, ledger)
    pieces, lines = ledger["piece_list"], ledger["line_list"]
    charts = {}
    for j, (left, right, top, bottom, pixels, _, tray) in enumerate(pieces):
        if tray:
            continue
        mask = read_mask(j)
        require(np.count_nonzero(mask) == pixels, f"Pixel count changed in chart {j}")
        require(mask[0].any() and mask[-1].any() and mask[:, 0].any() and mask[:, -1].any(),
                f"Padded main chart {j}")
        # A thin bridge can land between samples. Allow two pixels on either
        # side only for measuring separation. Never modify the reader mask.
        grown = cv2.dilate(mask, np.ones((5, 5), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
        count, labels = cv2.connectedComponents(grown, connectivity=8)
        remote = 0 if count == 2 else pixels-int(np.bincount(labels[mask != 0]).max())
        require(remote < LIMIT and remote*100 < pixels,
                f"Chart {j} contains {remote}/{pixels} distant pixels")
        charts[j] = dict(pixels=pixels, fill=pixels/mask.size, distant=remote)
        del labels, grown, mask
    require(charts and len(charts) == ledger["main_pieces"], "Missing main charts")
    seen = set()
    area, width = [0]*len(lines), [0]*len(lines)
    for j, k, l, r, t, b, dx in ledger["fragment_list"]:
        require(0 <= k < len(lines) and 0 <= j < len(pieces) and pieces[j][-1] == lines[k][2],
                "Mixed main and tray lines")
        if lines[k][2]:
            continue
        require(j in charts and j not in seen and pieces[j][:4] == [l, r, t, b]
                and 0 <= width[k] <= dx and b-t <= lines[k][1], f"Invalid crop on line {k+1}")
        seen.add(j)
        area[k] += charts[j]["pixels"]
        width[k] = dx+r-l
    require(seen == charts.keys(), "Missing main chart on reader lines")
    fills = []
    for i, (_, height, tray) in enumerate(lines):
        if not tray:
            require(width[i] and height > 0 and area[i]*10 >= width[i]*height,
                    f"Sparse main line {i+1}")
            fills.append(area[i]/(width[i]*height))
    return dict(main=len(charts), lines=len(fills), main_pixels=sum(area), minimum_line=min(fills),
                minimum_chart=min(x["fill"] for x in charts.values()),
                median_chart=float(np.median([x["fill"] for x in charts.values()])),
                distant=sum(x["distant"] for x in charts.values()))
