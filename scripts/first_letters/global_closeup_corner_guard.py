"""Repair an exposed folded corner without changing the registered Global engine.

An ownership pass can miss an overlap between point-neighbours. A retained
face that uses a private grid sample can be excluded before seams are cut.
Only the losing face under the native support and order rule is eligible.
The original fit and rejected audit are immutable. A complete second export
must be byte-identical after removing this one vertex and face and renumbering
indices. Other conflicts fail closed.
"""
import argparse
import csv
import mmap
import os
from pathlib import Path
import shutil
import struct

import numpy as np

from global_closeup import read, require, save, sha, storage, verify

HEADER = struct.Struct("<8s4I5Q")
GRID = struct.Struct("<i3IQ3d6I")
NODE = struct.Struct("<6fiiHH")
FROZEN = struct.Struct("<8sIIQQ")


def fetch(path, offset, fmt):
    with path.open("rb") as f:
        f.seek(offset)
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))


def surface(folder):
    path = folder/"result/global_surface.vmesh"
    head = fetch(path, 0, HEADER.format)
    nv, nf, v, t, f = head[5:]
    require(head[:5] == (b"VESMESH1", 1, 0x01020304, 3, 64) and
            (v, t, f) == (64, 64 + 12*nv, 64 + 28*nv) and path.stat().st_size == f + 12*nf,
            "Invalid corner source")
    return path, nv, nf, v, t, f


def read_face(mesh, index):
    path, nv, nf, v, _, f = mesh
    require(0 <= index < nf, "Face outside mesh")
    ids = fetch(path, f + 12*index, "<3I")
    require(len(set(ids)) == 3 and max(ids) < nv, "Invalid triangle")
    points = [fetch(path, v + 12*x, "<3f") for x in ids]
    return ids, points


def checked_pair(source, trial, exe):
    root = source.parent
    require(source.name == "balanced" and trial.parent.parent == root and
            trial.name == "assembly" and trial.parent.name.startswith("cut_"), "Unrelated source")
    info = read(trial.parent/"source.json")
    meta = read(source/"result/summary.json")
    require(Path(info["parent"]).samefile(source) and info["cut"]["keep_faces"] and
            sha(source/"inputs.json") == info["input_hash"] and
            sha(source/"result/summary.json") == info["summary_hash"] and meta["mesh_readback"]
            and not meta["remaining_conflicts"], "Different or invalid fitted source")
    for key, binding in info["bindings"].items():
        require(storage.identity(Path(info["physical"][key]).stat()) == binding, "Changed source "+key)
    val = trial/"validation"
    rc = read(val/"run.json")
    audit = read(val/"audit.json")
    score = read(trial/"score.json")
    cmd = rc["cmd"]
    require(rc["rc"] == 0 and rc["sha256"] == sha(exe) and
            rc["inputs"] == sha(trial.parent/"source.json") and Path(cmd[0]).samefile(exe) and
            cmd[1] == "audit" and Path(cmd[2]).samefile(trial) and Path(cmd[3]).samefile(val) and
            len(cmd) == 5, "Unverified native audit")
    require(score["mesh"]["mesh_readback"] and score["mesh"]["original_faces"] == meta["faces"] and
            score["cuts"]["rollback_required"] == score["cuts"]["faces_removed"] == 0 and
            audit["faces"] == score["mesh"]["faces"] and audit["vertices"] == score["mesh"]["vertices"] and
            audit["remaining_conflicts"] == audit["cross_frame"] == 1 and
            audit["incident"] == audit["within_frame"] == audit["out_of_band_faces"] == 0,
            "Only a single isolated cross-frame corner can be retried")
    with (val/"conflicts.csv").open(newline="") as f:
        hit, = csv.DictReader(f)
    require(hit["adjacent"] == "0" and hit["frame_a"] != hit["frame_b"] and
            float(hit["area"]) > 1e-5 and 0 <= float(hit["gap"]) <= 1, "Not a recorded overlap")
    ids = [int(hit[k]) for k in ("face_a", "face_b")]
    a, b = surface(source), surface(trial)
    require(a[2] == meta["faces"] and b[2] == audit["faces"] and b[1] == audit["vertices"]
            and min(ids) >= 0 and max(ids) < a[2], "Cannot repair a new bridge")
    left, right = [read_face(a, i) for i in ids], [read_face(b, i) for i in ids]
    require(len(set(left[0][0]) & set(left[1][0])) == 1 and
            not set(right[0][0]) & set(right[1][0]), "Not a separated source corner")
    for side, (old, new) in enumerate(zip(left, right)):
        require(sorted(old[1]) == sorted(new[1]), "World geometry changed before the reported cut")
        expected_frame = int(hit["frame_a" if not side else "frame_b"])
        frame = trial/"result/global_surface_frame.i32"
        require(all(fetch(frame, x*4, "<i")[0] == expected_frame for x in new[0]), "Changed frames")
    return a, ids, hit, left


def private_vertex(blob, begin, face, vertices):
    # A private vertex belongs to this face alone within its complete section.
    require(len(blob) % 12 == 0, "Truncated section")
    faces = np.frombuffer(blob, dtype="<u4").reshape(-1, 3)
    require(tuple(faces[face-begin]) == tuple(vertices), "Wrong source triangle")
    tips = [int(v) for v in vertices if np.count_nonzero(faces == v) == 1]
    require(len(tips) == 1, "No unique private corner")
    return tips[0]


def identify(source, trial, exe):
    mesh, ids, hit, old = checked_pair(source, trial, exe)
    path, nv, nf, v, t, f = mesh
    with (source/"result/sections.csv").open(newline="") as fp:
        for ordinal, row in enumerate(csv.DictReader(fp)):
            if int(row["f_begin"]) <= min(ids) < int(row["f_end"]):
                break
        else:
            raise ValueError("Source section not found")
    first, last = int(row["f_begin"]), int(row["f_end"])
    lo, hi = int(row["v_begin"]), int(row["v_end"])
    require(first <= min(ids) < max(ids) < last <= nf and 0 <= lo < hi <= nv, "Not in one fitted section")
    support = source/"result/global_surface_support.u8"
    ranks = [max(fetch(support, j, "<B")[0] for j in original[0]) for original in old]
    # Both faces are from the same section. Equal tiers keep the earlier face.
    which = max(range(2), key=lambda j: (ranks[j], ids[j]))
    bad = ids[which]
    with path.open("rb") as fp:
        fp.seek(f + first*12)
        block = fp.read((last-first)*12)
    tip = private_vertex(block, first, bad, old[which][0])
    require(lo <= tip < hi and all(lo <= j < hi for pair in old for j in pair[0]),
            "Cross-section grid node")
    pos = fetch(path, v + tip*12, "<3f")
    chart = fetch(source/"result/global_surface_chart.i32", 4*tip, "<i")[0]
    local = fetch(path, t + tip*16, "<2d")
    u = (local[0] - float(row["offset_u"]))/int(row["grid_step"])
    w = local[1]/int(row["grid_step"])
    require(u.is_integer() and w.is_integer() and chart >= 0, "Corner is not on the measured grid")
    return dict(section=ordinal, region=int(row["region"]), faces=ids, losing_face=bad, vertex=tip,
                chart=chart, point=list(pos), grid=[int(u), int(w)], tiers=ranks, conflict=hit,
                inputs=sha(source/"inputs.json"), audit=sha(trial/"validation/audit.json"),
                conflicts=sha(trial/"validation/conflicts.csv"), run=sha(trial/"validation/run.json"))


def edits(path, finding):
    # Match the exact GCSECT2 layout in snapshot.hpp. Preserve node position,
    # normal, class, component and order. An excluded sample is a halo node.
    with path.open("rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as m:
        magic, count, *_ = FROZEN.unpack_from(m)
        require(magic == b"GCSECT2\0" and 0 <= finding["section"] < count, "Unexpected section file")
        off = FROZEN.size
        for _ in range(finding["section"]+1):
            start = off
            patch = GRID.unpack_from(m, off)
            data, fill, width, height = patch[8:12]
            require(data+fill <= width*height <= 60500000, "Grid exceeds extent")
            stop = off + GRID.size + (data+fill)*NODE.size
            parts, = struct.unpack_from("<I", m, stop)
            off = stop + 4 + parts*112
            require(0 < parts <= patch[1] and off <= len(m), "Invalid section members")
        require(patch[0] == finding["region"] and data > 1, "Wrong region or empty section")
        matches = [i for i in range(start+GRID.size, stop, NODE.size)
                   if list(struct.unpack_from("<HH", m, i+32)) == finding["grid"]]
        require(len(matches) == 1, "Grid corner not unique")
        i = matches[0]
        node = NODE.unpack_from(m, i)
        require(list(node[:3]) == finding["point"] and node[6] == finding["chart"] >= 0,
                "Different grid sample")
        return [(start+48, struct.pack("<II",data,fill), struct.pack("<II",data-1,fill+1)),
                (i+24, struct.pack("<i",node[6]), struct.pack("<i",-1))]


def prepare(source, trial, exe, out):
    finding = identify(source, trial, exe)
    batch = source/"active/sections.bin"
    changes = edits(batch, finding)
    inputs = read(source/"inputs.json")
    require(not (source/"active/trace.path").exists(), "Not a full section snapshot")
    files = sorted(set(inputs["derived"]) | {"inputs.json","balance.csv","growth.csv",
                    "active/placements.csv","active/parts.i32"})
    require(all((source/name).resolve(strict=True).is_relative_to(source) and
                (source/name).is_file() and ".." not in Path(name).parts and not Path(name).is_absolute()
                for name in files), "Invalid fit copy list")
    verify({name:source/name for name in files+["active/sections.bin"]}, out)
    pending = out.with_name(out.name+".pending")
    require(not os.path.lexists(out), "Corner repair already exists")
    pending.mkdir(exist_ok=False)
    (pending/"active").mkdir()
    for name in files:
        shutil.copyfile(source/name, pending/name)
        require(sha(source/name) == sha(pending/name), "Copy failed "+name)
    before = storage.identity(batch.stat())
    dest = pending/"active/sections.bin"
    print("Excluding one private corner at the ownership stage", finding, flush=True)
    shutil.copyfile(batch, dest)
    require(storage.identity(batch.stat()) == before and batch.stat().st_size == dest.stat().st_size
            and not dest.samefile(batch), "Changed original fit")
    with dest.open("r+b") as fp:
        for off, prior, new in changes:
            fp.seek(off)
            require(fp.read(len(prior)) == prior, "Source node changed")
            fp.seek(off)
            fp.write(new)
        fp.flush()
        os.fsync(fp.fileno())
    save(pending/"corner.json",dict(source=str(source),trial=str(trial),finding=finding,engine=sha(exe),
                                   before=before, edits=[(pos,x.hex(),y.hex()) for pos,x,y in changes]))
    pending.rename(out)


def compare_streams(original, result, count, stride, skip, vertex=None):
    """Match every element except skip. Only face indices may be renumbered."""
    done = 0
    for end in (skip,count):
        while done < end:
            n = min(1 << 20, end-done)
            left = original.read(stride*n)
            right = result.read(stride*n)
            require(len(left) == len(right) == stride*n, "Truncated output")
            if vertex is None:
                require(left == right, f"Vertex or attribution changed at block {done}")
            else:
                before = np.frombuffer(left,dtype="<u4")
                after = np.frombuffer(right,dtype="<u4")
                require(not np.any(before == vertex) and np.array_equal(before-(before>vertex),after),
                        f"An unrelated face changed at block {done}")
            done += n
        if end == skip:
            require(len(original.read(stride)) == stride, "Missing excluded element")
            done += 1


def certify(source, trial, exe, out):
    finding = identify(source,trial,exe)
    record = read(out/"corner.json")
    batch = source/"active/sections.bin"
    require(record["finding"] == finding and record["engine"] == sha(exe) and
            record["source"] == str(source) and record["trial"] == str(trial) and
            sha(out/"inputs.json") == finding["inputs"] and storage.identity(batch.stat()) == record["before"],
            "Different corner input")
    # Only the two counters and one attribution may differ in the fitted snapshot.
    with batch.open("rb") as a, (out/"active/sections.bin").open("rb") as b:
        for pos, left, right in edits(batch, finding):
            while a.tell() < pos:
                size = min(pos-a.tell(), 16 << 20)
                block = a.read(size)
                require(len(block) == size and block == b.read(size), "Other section changed")
            require(a.read(len(left)) == left and b.read(len(right)) == right, "Unexpected corner edit")
        while block := a.read(16 << 20):
            require(b.read(len(block)) == block, "Unrelated section changed")
        require(not b.read(1), "Unexpected section suffix")
    original, nv, nf, *_ = surface(source)
    fixed, nv1, nf1, *_ = surface(out)
    require(nv1 == nv-1 and nf1 == nf-1, "Repair changed additional faces or vertices")
    i, j = finding["vertex"], finding["losing_face"]
    print("Confirming all remaining positions, UVs, triangles and attributes", flush=True)
    with original.open("rb") as a, fixed.open("rb") as b:
        a.seek(64)
        b.seek(64)
        for stride in (12,16):
            compare_streams(a,b,nv,stride,i)
        compare_streams(a,b,nf,12,j,i)
        require(not a.read(1) and not b.read(1), "Unexpected mesh suffix")
    for name, stride in (("attr.u8",1),("chart.i32",4),("support.u8",1),("nrm.f32",12)):
        with original.with_name("global_surface_"+name).open("rb") as a, fixed.with_name("global_surface_"+name).open("rb") as b:
            compare_streams(a,b,nv,stride,i)
            require(not a.read(1) and not b.read(1), "Unexpected attribution suffix")
    summary = read(out/"result/summary.json")
    require(summary["vertices"] == nv1 and summary["faces"] == nf1 and summary["mesh_readback"] and
            not summary["remaining_conflicts"], "Missing repaired ownership readback")
    score = read(out/"score/score.json")
    prior = read(source/"score/score.json")
    before, after = prior["export"]["pixels"], score["export"]["pixels"]
    require(score["inputs_sha256"] == prior["inputs_sha256"] == finding["inputs"] and
            score["original"] == prior["original"] and score["sheet"] == prior["sheet"] and
            0 <= before-after <= 16, "Unexpected coverage change")
    result = dict(corner=sha(out/"corner.json"), finding=finding, vertices_checked=nv1, faces_checked=nf1,
                  original_pixels=before, remaining_pixels=after, original=sha(source/"result/summary.json"),
                  result=sha(out/"result/summary.json"),score=sha(out/"score/score.json"),engine=sha(exe))
    save(out/"corner_verified.json",result)
    print("Verified ownership repair",result,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation",choices=("prepare","certify"))
    for key in ("out","source","trial","exe"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--threads",type=int,required=True)
    args = p.parse_args()
    source, trial, exe = (q.resolve(strict=True) for q in (args.source,args.trial,args.exe))
    out = args.out.resolve()
    require(args.out == out == source.parent/"corner_source" and
            sha(exe) == read(source.parent/"campaign.json")["contract"]["sha256"],"Unpinned corner stage")
    (prepare if args.operation=="prepare" else certify)(source,trial,exe,out)


if __name__ == "__main__":
    main()
