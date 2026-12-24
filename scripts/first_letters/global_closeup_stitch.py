"""Inspect and stitch physical edges of an ownership-checked global export."""
import argparse
import csv
from pathlib import Path
import shutil
import struct
import numpy as np

from global_closeup import read, require, save, sha, storage, verify
from global_closeup_benchmark import execute
from global_closeup_score import Mask


def prepare(args):
    parent=args.source.resolve(strict=True)
    inputs=read(parent/"inputs.json")
    result=parent/"result"
    stats=read(result/"summary.json")
    require(stats["mesh_readback"] and not stats["remaining_conflicts"],"Need verified mesh")
    files={k:result/k for k in ("global_surface.vmesh","global_surface_chart.i32",
                                  "global_surface_nrm.f32","global_surface_support.u8","sections.csv","owners.csv")}
    for k in ("inputs.json","regions.i32","strips.i32"):
        files[k]=parent/k
    for key,sig in inputs["bindings"].items():
        require(storage.identity(Path(inputs["physical"][key]).stat())==sig,"Changed original "+key)
    locations=verify(dict(files,**inputs["physical"]),args.out)
    args.out.mkdir(parents=True,exist_ok=False)
    save(args.out/"source.json",dict(schema="global-boundary-v1",sheet=inputs["sheet"],parent=str(parent),
        physical=locations,bindings={k:storage.identity(p.stat()) for k,p in files.items()},
        radius=args.radius,neighbours=args.neighbours,orient=args.orient,stagger=args.stagger,
        input_hash=sha(parent/"inputs.json"),summary_hash=sha(result/"summary.json")))


def masks(folder,metadata):
    """Compact the exact original tray pixels, in strip order, for repeated experiments."""
    src=read(Path(metadata["parent"])/"inputs.json")
    from global_closeup_fitted import SCHEMA, cache
    if src["schema"]==SCHEMA:
        cache(folder,src)
        return
    for k in ("strip","mask_blocks"):
        require(sha(src["physical"][k])==src["hashes"][k],"Different original mask")
    info=read(src["physical"]["strip"])
    mask=Mask(Path(src["physical"]["mask_blocks"]),[info["source_h"],info["source_w"]])
    keys=[info["piece_fields"].index(k) for k in ("x0","x1","y0","y1","covered_px","tray")]
    packed=folder/"mask.pending"
    require(not (folder/"tray.bin").exists(),"Existing original mask cache")
    total=0
    with packed.open("xb") as writer:
        for j,row in enumerate(info["piece_list"]):
            x0,x1,y0,y1,count,tray=[int(row[k]) for k in keys]
            if not tray:
                continue
            i=int(np.searchsorted(mask.ends,x0,side="right"))
            data=np.zeros((y1-y0,x1-x0),dtype=bool)
            while i<len(mask.blocks) and mask.blocks[i]["col0"]<x1:
                left=mask.blocks[i]["col0"]
                start,end=max(left,x0),min(mask.ends[i],x1)
                tile=mask.load(i)
                stop=min(tile.shape[0],y1)
                if stop>y0:
                    data[:stop-y0,start-x0:end-x0]=tile[y0:stop,start-left:end-left]!=0
                i+=1
            require(np.count_nonzero(data)==count,"Different historical strip coverage")
            total+=count
            writer.write(struct.pack("<6i",j,x0,x1,y0,y1,count))
            writer.write(np.packbits(data,axis=1,bitorder="little").tobytes())
            if j and j%25000==0:
                print(f"Read {j:,} original strips",flush=True)
    require(total==info["tray_area_vox2"],"Different original tray total")
    packed.rename(folder/"tray.bin")
    save(folder/"tray.json",dict(sha256=sha(folder/"tray.bin"),covered=total,blocks=mask.used))
    print(f"Validated {total:,} original tray pixels in {len(mask.used)} mask blocks")


def fork_profiles(args):
    """Replay a frozen, uncut full-sheet survey with a new proposal solver."""
    require(args.prior and not args.source, "Need the original boundary generation")
    prior=args.prior.resolve(strict=True)
    meta=read(prior/"source.json")
    require("cut" not in meta,"Cannot fork a trimmed boundary")
    files=("source.json","components.bin","halfedges.bin","face_component.i32","islands.csv",
           "matches.bin","profiles.bin","claims.csv","availability.csv","tray.bin","tray.json",
           "ledger.json","seams.json","evidence.json")
    if meta.get("orient"):
        files+=("orientation.i8","orientation.json","directions.csv")
    if meta.get("stagger"):
        files+=("primary.i32",)
    for k,sig in meta["bindings"].items():
        require(storage.identity(Path(meta["physical"][k]).stat())==sig,"Changed mesh "+k)
    verify({k:prior/k for k in files},args.out)
    for name in ("seams","evidence","ledger"):
        item=read(prior/(name+".json"))
        require(item["rc"]==0 and item["inputs"]==sha(prior/"source.json"),"Unverified "+name)
    require(sha(prior/"tray.bin")==read(prior/"tray.json")["sha256"],"Different original masks")
    checkpoint=prior.parent/"campaign.json"
    if checkpoint.is_file():
        for stage in read(checkpoint)["stages"].values():
            if not Path(stage["command"][5]).samefile(prior):
                continue
            for k,sig in stage["bindings"].items():
                if k in files:
                    require(storage.identity((prior/k).stat())==sig,"Changed boundary input "+k)
    args.out.mkdir(exist_ok=False,parents=True)
    identities={}
    for k in files:
        dest=args.out/k
        shutil.copyfile(prior/k,dest)
        identities[k]=sha(dest)
        require(identities[k]==sha(prior/k),"Copy did not verify "+k)
    save(args.out/"fork.json",dict(parent=str(prior),sha256=identities))


def clip(args):
    require(args.prior and args.min_links>=2 and not args.source,"Need --prior and at least two links")
    prior=args.prior.resolve(strict=True)
    meta=read(prior/"source.json")
    require("cut" not in meta,"Clip the original boundary set once")
    keys=("components.bin","halfedges.bin","face_component.i32","matches.bin","profiles.bin",
          "claims.csv","diagnostic.bin","tray.bin","tray.json")
    files={k:prior/k for k in keys}
    if meta.get("orient"):
        for name in ("orientation.i8","orientation.json","directions.csv"):
            files[name]=prior/name
        require(read(prior/"orientation.json")["sha256"]==sha(prior/"orientation.i8"),"Changed orientation")
    if args.chains:
        files["wide.csv"]=prior/"wide.csv"
        require(read(prior/"survey.json")["inputs"]==sha(prior/"source.json"),"Different path survey")
    if args.keep_faces and args.repartition:
        files["proposals.bin"]=prior/"proposals.bin"
    for k,sig in meta["bindings"].items():
        require(storage.identity(Path(meta["physical"][k]).stat())==sig,"Base changed "+k)
    for k in ("bridge","diagnose","ledger","evidence","seams"):
        job=read(prior/(k+".json"))
        require(job["rc"]==0 and job["inputs"]==sha(prior/"source.json"),"Invalid upstream stage "+k)
    if args.replay:
        trial=args.replay.resolve(strict=True)
        previous=read(trial.parent/"source.json")["cut"]
        require(Path(previous["prior"]).samefile(prior) and previous["min_links"]==args.min_links,
                "Incompatible cut generations")
        require(bool(previous.get("chains"))==args.chains,"Incompatible path generation")
        require(bool(previous.get("trim_main"))==args.trim_main,"Incompatible main protection")
        require(bool(previous.get("pack"))==args.pack,"Incompatible contour generation")
        require(bool(previous.get("repartition"))==args.repartition,"Incompatible remainder generation")
        require(bool(previous.get("keep_faces"))==args.keep_faces,"Incompatible cut ownership")
        require(bool(previous.get("exact_pack"))==args.exact_pack,"Incompatible footprint fit")
        if args.repartition:
            files["reserve.i32"]=trial.parent/"reserve.i32"
            require(previous["reserve_sha256"]==sha(files["reserve.i32"]),"Changed seed placements")
        if args.pack:
            files["pack.i32"]=trial.parent/"pack.i32"
            require(previous["pack_sha256"]==sha(files["pack.i32"]),"Changed fixed contour count")
        if args.chains:
            files["paths.i32"]=trial.parent/"paths.i32"
            require(previous["paths_sha256"]==sha(files["paths.i32"]),"Modified path candidates")
        files["approved.i32"]=trial/"approved.i32"
        history=(read(trial/"score.json")["cuts"] if (trial/"score.json").is_file()
                 else read(trial/"provisional.json"))
        require(sha(files["approved.i32"])==history["approved_sha256"],
                "Unverified replay list")
    verify(dict(files,**meta["physical"]),args.out)
    args.out.mkdir(parents=True,exist_ok=False)
    for name in ("approved.i32","tray.bin","tray.json","paths.i32","pack.i32","reserve.i32",
                 "orientation.i8","orientation.json","directions.csv"):
        if name in files:
            shutil.copyfile(files[name],args.out/name)
    if getattr(args,"intact",False):
        # An empty route list makes the native partitioner reindex every
        # island and probe without separating a single boundary corner.
        (args.out/"paths.i32").write_bytes(b"")
        save(args.out/"paths.json",dict(intact=True,counts=dict(selected=0)))
    elif args.chains and not args.replay:
        from global_closeup_chains import nominate
        keep=None
        if args.keep:
            keep=args.keep/"approved.i32"
            old=read(args.keep.parent/"source.json")["cut"]
            status=read(args.keep/"score.json")["cuts"]
            require(Path(old["prior"]).samefile(prior) and status["rollback_required"]==0 and
                    sha(keep)==status["approved_sha256"],"Existing joins are not verified on this boundary")
        if keep and old.get("pack"):
            require(args.repartition and not old.get("repartition") and args.min_links==old["min_links"] and
                    args.trim_main==old["trim_main"],"Use a verified first packing pass to seed repartition")
            for name,key in (("pack.i32","pack_sha256"),("paths.i32","paths_sha256")):
                path=args.keep.parent/name
                require(sha(path)==old[key],"Changed original contour plan")
                shutil.copyfile(path,args.out/name)
            shutil.copyfile(keep,args.out/"reserve.i32")
            counts={"prior_verified":status["promoted"]}
        else:
            selected,counts=nominate(prior,args.min_links,keep,args.trim_main,args.pack)
            if args.pack:
                np.asarray([counts.get("retained",0)],dtype="<i4").tofile(args.out/"pack.i32")
            if args.repartition:
                (args.out/"reserve.i32").write_bytes(b"")
            np.asarray(selected,dtype="<i4").tofile(args.out/"paths.i32")
        save(args.out/"paths.json",dict(accepted_source=str(args.keep) if keep else None,counts=counts))
    op="fit-contours" if args.exact_pack else "partition" if args.keep_faces else "clip"
    job=execute([args.exe.resolve(),op,meta["parent"],prior,args.out,args.min_links,args.threads],
                args.out,"clip",args.threads)
    save(args.out/"clip.json",dict(**job,sha256=sha(args.exe),inputs=sha(prior/"source.json")))
    require(job["rc"]==0,f"Failed partition in {args.out}")
    outputs=("components.bin","halfedges.bin","face_component.i32","matches.bin","profiles.bin",
             "excluded.i32","clips.csv","partition.json")
    if args.keep_faces:
        outputs+=("split_corners.u32","split_diagonals.i32")
        result=read(args.out/"partition.json")
        require(result["before"]==result["retained"] and not result["faces_removed"] and
                not result["vertices_removed"] and result["inherited_probes"]==(prior/"matches.bin").stat().st_size//24,
                "Partition dropped source material or scanner probes")
    meta["cut"]=dict(prior=str(prior),min_links=args.min_links,keep_faces=args.keep_faces,exact_pack=args.exact_pack,
                      replay=str(args.replay) if args.replay else None,
                      pack=args.pack,pack_sha256=sha(args.out/"pack.i32") if args.pack else None,
                      repartition=args.repartition,reserve_sha256=sha(args.out/"reserve.i32") if args.repartition else None,
                      chains=args.chains,trim_main=args.trim_main,paths_sha256=sha(args.out/"paths.i32") if args.chains else None,
                      bindings={k:storage.identity((args.out/k).stat()) for k in outputs})
    save(args.out/"source.json",meta)
    print(read(args.out/"partition.json"))


def audit_cuts(work,provisional=False):
    """Keep a cut only when its intended pieces are in the same qualifying physical component."""
    dtype=np.dtype([("uv","<f8",4),("frame","<i4"),("component","<i4"),("depth","<i4"),("mixed","<i4")])
    mapping=np.fromfile(work/"map.bin",dtype=dtype)
    if provisional:
        components=np.fromfile(work.parent/"components.bin",
                               dtype=[("section","<i4"),("key","<i4"),("pixels","<u8")])
        require(len(components)==len(mapping),"Mismatch between components and solution")
        counts=np.bincount(mapping["component"],weights=components["pixels"],minlength=len(mapping))
        large=set(np.flatnonzero((counts>=250000)&(mapping["mixed"]>=2)))
    else:
        with (work/"result/components.csv").open() as stream:
            large={int(r["component"]) for r in csv.DictReader(stream) if r["qualified"]=="1"}
    with (work.parent/"clips.csv").open() as stream:
        attempts=list(csv.DictReader(stream))
    eligible=[]
    mains=preserved=stranded=0
    with (work/"outcomes.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.writer(stream)
        writer.writerow(["proposal","donor","anchor_component","donor_component","faces","retained"])
        for r in attempts:
            a,b=[int(mapping[int(r[k])]["component"]) if int(r[k])>=0 else -1 for k in ("new_anchor","new_donor")]
            ok=a>=0 and a==b and a in large
            old=int(r.get("donor_pixels",0))
            if old>=250000:
                moved=int(r["new_donor_pixels"])
                ok=ok and moved>=max(250000,.97*old)
                if ok:
                    mains+=1
                    preserved+=moved
                    stranded+=old-moved
            if ok:
                eligible.append((int(r["proposal"]),int(r["donor"])))
            writer.writerow([r["proposal"],r["donor"],a,b,r["faces"],int(ok)])
    approved=work/"approved.i32"
    np.asarray(eligible,dtype="<i4").tofile(approved)
    return dict(promoted=len(eligible),rollback_required=len(attempts)-len(eligible),approved_sha256=sha(approved),
                main_cuts=mains,main_moved=preserved,main_outside_or_lost=stranded)


def check_unmapped(work, partition):
    """Reconcile the union of the missing pixel masks strip by strip."""
    raw = work/"faces"
    names = ("no_face", "crosses_strip", "stretch", "occupied", "repeated", "candidate")
    with (partition/"availability.csv").open() as f:
        expected = {int(r["strip"]):int(r["covered"])-int(r["mapped"]) for r in csv.DictReader(f)}
    totals = dict.fromkeys(names, 0)
    with (raw/"missing.csv").open() as f:
        for r in csv.DictReader(f):
            values = {k:int(r[k]) for k in names}
            require(min(values.values()) >= 0 and
                    sum(values.values()) == int(r["missing"]) == expected.pop(int(r["strip"]), None),
                    "Missing source material does not match the original ledger")
            for key in names:
                totals[key] += values[key]
    require(not expected, "Missing original strip")
    index = raw/"candidates.i32"
    ids = np.fromfile(index, dtype="<i4")
    require(index.stat().st_size == len(ids)*4 and (not len(ids) or
            (ids[0] >= 0 and (ids[1:] > ids[:-1]).all())), "Duplicate or damaged face index")
    return dict(missing=sum(totals.values()), pixels=totals, faces=len(ids), candidates_sha256=sha(index),
                counts_sha256=sha(raw/"missing.csv"), credited=0)


def run(args):
    if args.stage=="fork":
        fork_profiles(args)
        return
    if args.stage=="clip":
        clip(args)
        return
    if args.source:
        require(args.stage=="seams","Only the first boundary stage takes --source")
        prepare(args)
    metadata=read(args.out/"source.json")
    for name,sig in metadata["bindings"].items():
        require(storage.identity(Path(metadata["physical"][name]).stat())==sig,"Source changed "+name)
    stage=args.stage
    if "cut" in metadata:
        require((args.out/"split_corners.u32").exists()==bool(metadata["cut"].get("keep_faces")) and
                (args.out/"split_diagonals.i32").exists()==bool(metadata["cut"].get("keep_faces")),
                "Unexpected boundary partition")
        require(stage in ("ledger","bridge","stitch","atlas","audit","census","unmapped","diagnose","survey"),"Branch reuses exact parent probes")
        for k,sig in metadata["cut"]["bindings"].items():
            require(storage.identity((args.out/k).stat())==sig,"Cut inputs changed "+k)
    if stage=="masks":
        masks(args.out,metadata)
        return
    if stage=="orient":
        from global_closeup_orientation import orient
        orient(args.out)
        return
    if metadata.get("orient") and stage not in ("seams","evidence"):
        record=read(args.out/"orientation.json")
        origin=Path(metadata["cut"]["prior"]) if "cut" in metadata else args.out
        require(record["input_hash"]==sha(origin/"source.json") and
                record["sha256"]==sha(args.out/"orientation.i8"),"Mismatched normal signs")
    elif not metadata.get("orient"):
        require(not (args.out/"orientation.i8").exists(),"Unregistered orientation overlay")
    cmd=[args.exe.resolve(),stage,metadata["parent"],args.out]
    if stage=="diagnose" and getattr(args,"contour_poses",False):
        cmd[1]="diagnose-poses"
    work=args.out
    if stage=="seams":
        cmd.extend([metadata["radius"],args.threads,metadata.get("neighbours",1)])
        if metadata.get("stagger"):
            cmd.extend([int(metadata.get("orient",False)),1])
        elif metadata.get("orient"):
            cmd.append(1)
    elif stage=="evidence":
        roots=[Path(metadata["physical"][k]) for k in ("colours","raw")]
        dimensions=[read(r/"0/.zarray") for r in roots]
        require(dimensions[0]["shape"]==dimensions[1]["shape"], "Different raw and surface fields")
        for item in dimensions:
            require(item["chunks"]==[128]*3 and item["dtype"]=="|u1" and item["compressor"] is None
                    and item["dimension_separator"]=="/" and item["order"]=="C","Unsupported scan format")
        cmd.extend(roots)
    elif stage=="ledger":
        require(sha(args.out/"tray.bin")==read(args.out/"tray.json")["sha256"],"Changed original mask")
        from global_closeup_fitted import SCHEMA, claims
        base=Path(metadata["parent"])
        info=read(base/"inputs.json")
        if info["schema"]==SCHEMA:
            require(sha(base/"inputs.json")==metadata["input_hash"],"Changed fit")
            counts=claims(args.out,base,info)
            save(args.out/"ledger.json",dict(rc=0,inputs=sha(args.out/"source.json"),basis=SCHEMA,**counts))
            print("Fitted pixel census",counts)
            return
    elif stage in ("stitch","atlas","audit","census","unmapped"):
        require(Path(args.trial).name==args.trial and args.trial not in ("",".",".."),"Invalid trial name")
        work=args.out/args.trial
        if stage in ("census","unmapped"):
            trial=work
            base=Path(metadata["parent"])
            info=read(base/"inputs.json")
            audit=read(trial/"validation/audit.json")
            summary=read(trial/"result/summary.json")
            require(summary["mesh_readback"] and audit["faces"]==summary["faces"] and
                    audit["remaining_conflicts"]==0 and audit["incident"]==0,"Need independently checked export")
            require(sha(base/"inputs.json")==metadata["input_hash"] and
                    sha(base/"strips.i32")==info["derived"]["strips.i32"],"Changed original strip plan")
            work=trial/stage
            if stage=="unmapped":
                from global_closeup_fitted import SCHEMA
                require(info["schema"]!=SCHEMA, "Unmapped search requires the original pre-fit tray mask")
                layout=storage.layout_reads(info["physical"]["layout"],seed=True)
                original=layout/"stage6_repaired.vmesh"
                require(original.samefile(info["physical"]["mesh"]) and
                        storage.identity(original.stat())==info["bindings"]["mesh"],"Changed repaired mesh")
                require(not audit["out_of_band_faces"] and
                        sha(args.out/"tray.bin")==read(args.out/"tray.json")["sha256"],"Invalid atlas or mask")
            verify(dict(layout=info["physical"]["layout"],source=base,trial=trial),work,report_only=stage=="census")
            # A continuation is rendered by a separate driver. Record all
            # of the files the independent census is about to cross-check
            # so intake can detect changes after this stage too.
            def export_bindings():
                files=[trial/f for f in ("score.json","joints.bin","map.bin","atlas.json",
                                         "validation/audit.json","validation/run.json")]
                files.extend(sorted(p for p in (trial/"result").iterdir() if p.is_file()))
                if stage=="unmapped":
                    files.extend(args.out/k for k in ("availability.csv","tray.bin","face_component.i32"))
                return {p.relative_to(trial.parent).as_posix():storage.identity(p.stat()) for p in files}
            checked_files=export_bindings()
            work.mkdir(exist_ok=False)
            cmd=[args.exe.resolve(),stage,info["physical"]["layout"],base,trial]
        elif stage=="audit":
            trial=work
            require(read(trial/"result/summary.json")["mesh_readback"],"Incomplete export")
            work=trial/"validation"
            work.mkdir(exist_ok=False)
            cmd=[args.exe.resolve(),stage,trial]
        elif stage=="stitch":
            work.mkdir(exist_ok=False)
            if getattr(args,"promotions",False):
                cmd[1]="stitch-promotions"
        else:
            require((work/"plan.json").exists(),"Missing stitch solution")
        if stage=="unmapped":
            (work/"faces").mkdir()
            cmd.append(work/"faces")
        else:
            cmd.append(work)
        if stage=="census":
            cmd.append(summary["original_faces"])
    if stage!="seams":
        cmd.append(args.threads)
    receipt=execute(cmd,work,stage,args.threads)
    if stage in ("census","unmapped"):
        require(checked_files==export_bindings(),"Export changed during the independent check")
        receipt["export_bindings"]=checked_files
        if stage=="unmapped" and not receipt["rc"]:
            require(storage.identity(original.stat())==info["bindings"]["mesh"],"Original mesh changed during search")
            receipt["survey"]=check_unmapped(work,args.out)
            print(receipt["survey"])
    receipt_name=stage+".json" if stage not in ("audit","census","unmapped") else "run.json"
    save(work/receipt_name,dict(**receipt,sha256=sha(args.exe),inputs=sha(args.out/"source.json")))
    log=work/(stage+".log")
    with log.open("rb") as f:
        f.seek(max(0,log.stat().st_size-560))
        print(f.read().decode(errors="replace"))
    require(receipt["rc"]==0,"Native boundary stage failed")
    if stage=="stitch" and "cut" in metadata:
        save(work/"provisional.json",audit_cuts(work,True))
    if stage=="atlas":
        score(work,metadata)
    if stage=="census":
        result=read(work/"census.json")
        require(result["charts"]==info["charts"],"Missed original charts")
        print(result)
    if stage=="audit":
        result=read(work/"audit.json")
        require(result["faces"]==read(work.parent/"result/summary.json")["faces"],"Different mesh")
        require(result["remaining_conflicts"]==0,"Full readback detected physical conflicts")
        require(result["incident"]==0,"Folded adjacent triangles on readback")


def score(work,meta):
    before=read(Path(meta["parent"])/"score/score.json")
    plan=read(work/"plan.json")
    result=read(work/"result/summary.json")
    count=read(work/"result/coverage.json")
    require(before["retention"]["credited_pixels"]==plan["before"],"Previous credit not reproduced")
    losses=0
    if "cut" in meta:
        partition=read(work.parent/"partition.json")
        losses=partition["pixels_removed"]
        require(partition["retained"]==count["original_pixels"] and result["cut_faces"]==partition["faces_removed"],
                "Cut topology changed during verification")
        if meta["cut"].get("keep_faces"):
            require(not losses and not result["cut_faces"] and not partition["vertices_removed"] and
                    result["original_faces"]==read(Path(meta["parent"])/"result/summary.json")["faces"],
                    "Source material missing after boundary split")
    require(count["original_pixels"]+losses==before["export"]["pixels"],"Unexplained loss of source faces")
    source=before["original"]
    old=source["tray"]
    gain=count["credited_pixels"]
    require(0<=gain<=old and gain<=plan["connected_credit"], "Invalid unique recovery")
    remaining=(old-gain)*100/source["total"]
    report=dict(sheet=meta["sheet"],original=source,plan=plan,export=count,mesh=result,
                retention=dict(credited_pixels=gain,remaining_original_tray_pixels=old-gain,
                               percent_of_tray_recovered=100*gain/old if old else 0,tray_percent=remaining),
                criteria="A whole component needs the original pixel threshold before and after UV packing, "
                         "excluding new bridge area, and at least two cross-source triangles. "
                         "Only originally masked, retained same-source pixels receive credit.")
    if "cut" in meta:
        report["cuts"]=dict(partition,**audit_cuts(work))
    save(work/"score.json",report)
    print(f"Verified recovery {gain:,}, remaining {remaining:.6f}% of original sheet")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["fork","seams","orient","masks","ledger","evidence","bridge","stitch","diagnose","separate","survey","clip","atlas","audit","census","unmapped"])
    parser.add_argument("--orient",action="store_true",help="Collect opposite normal matches and reconcile section signs")
    parser.add_argument("--promotions",action="store_true",help="Restore unqualified groups after all stitch rounds")
    parser.add_argument("--contour-poses",action="store_true",help="Measure alternative fits on obstructed rims")
    parser.add_argument("--stagger",action="store_true",help="Scan a second locally reciprocal edge per neighbouring component")
    parser.add_argument("--prior",type=Path,help="Boundary generation with profiles, contacts and collision diagnostics")
    parser.add_argument("--min-links",type=int,default=2,help="Minimum distinct supported bridge links for a cut")
    parser.add_argument("--replay",type=Path,help="Restrict cuts to those verified in a previous trial")
    parser.add_argument("--intact",action="store_true",help="Create a verified partition without any cuts")
    parser.add_argument("--chains",action="store_true",help="Also seek indirect routes through smaller pieces")
    parser.add_argument("--trim-main",action="store_true",help="Allow small cuts on mains that retain at least 97 percent")
    parser.add_argument("--pack",action="store_true",help="Fit donors against a partially assembled frame")
    parser.add_argument("--repartition",action="store_true",help="Reserve disjoint vertex sets for separate joins")
    parser.add_argument("--keep-faces",action="store_true",help="Split vertex ownership along cuts and retain every original triangle")
    parser.add_argument("--exact-pack",action="store_true",help="Measure footprints before reserving donors")
    parser.add_argument("--keep",type=Path,help="Nominate the cuts that survived a verified direct trial first")
    parser.add_argument("--trial",default="assembly")
    parser.add_argument("--source",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--exe",type=Path,required=True)
    parser.add_argument("--threads",type=int,choices=range(1,65),default=12)
    parser.add_argument("--radius",type=float,default=16.)
    parser.add_argument("--neighbours",type=int,choices=range(1,7),default=4)
    job=parser.parse_args()
    require(not job.intact or (job.stage=="clip" and job.chains and job.keep_faces and not
            (job.pack or job.trim_main or job.keep or job.replay)), "Intact partition needs only --chains --keep-faces")
    require(not job.trim_main or job.chains,"Use --trim-main with --chains")
    require(not job.pack or job.chains,"Use --pack with --chains")
    require(not job.repartition or job.pack,"Use --repartition with --pack")
    require(not job.exact_pack or (job.repartition and job.keep_faces),"Use --exact-pack with --keep-faces and --repartition")
    job.out=job.out.resolve()
    run(job)
