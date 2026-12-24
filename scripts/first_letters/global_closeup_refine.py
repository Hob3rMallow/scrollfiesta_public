"""Re-open immutable close-up observations for a fresh search along the current rims."""
import argparse
import csv
from pathlib import Path
import shutil

import numpy as np

from global_closeup import invoke, prepare, read, require, save, sha, storage, verify
from global_closeup_score import evaluate, rows


def make_branch(args):
    old = args.source.resolve(strict=True)
    meta = read(old / "inputs.json")
    require(meta["schema"] == "global-closeup-input-v1", "Unknown close-up run")
    require((old / "result/summary.json").exists(), "Source needs verified output")
    args.sheet = meta["sheet"]
    args.job_dir = meta.get("job_dir")
    args.step, args.halo = meta["grid_step"], meta["halo"]
    for name, sig in meta["bindings"].items():
        require(storage.identity(Path(meta["physical"][name]).stat()) == sig, "Changed " + name)
    # Resolve the production SSD reads anew. Frozen request identities never change.
    paths = {name:old/name for name in ("regions.i32","strips.i32","proposals.bin","refits.bin",
                                        "growth.bin","joins.csv","growth.csv","placements.csv","search.csv")}
    physical = verify(paths,args.out)
    prepare(args)
    base = read(args.out / "inputs.json")
    require(base["original"] == meta["original"], "Request changed")
    require(base["derived"] == meta["derived"], "Different region or strip map")
    for name, expected in meta["hashes"].items():
        require(base["hashes"][name] == expected, "Different " + name)
    for name in ("regions.i32","strips.i32"):
        require(sha(paths[name]) == base["derived"][name], "Source map changed")
    for name in ("joins.csv","search.csv","refits.bin"):
        shutil.copyfile(old/name, args.out/name)
    # Immutable proposals and parent growth are inputs, all changes go to this branch.
    for name in ("proposals.bin","growth.bin","growth.csv","placements.csv"):
        key = "seed_" + name
        base["physical"][key] = physical[name]
        base["bindings"][key] = storage.identity(paths[name].stat())
    (args.out/"seed.path").write_text(str(old) + "\n",encoding="utf-8")
    review = []
    if args.review:
        # The review is a convenient way to nominate strips. Verify their area
        # and owner independently against the frozen plan and the first run.
        plan = read(base["physical"]["strip"])
        fields = plan["piece_fields"]
        owners = {int(r["region"]):int(r["section"]) for r in rows(old/"result/owners.csv")}
        seen = set()
        for r in rows(args.review):
            if int(r["covered_px"]) < args.minimum:
                continue
            if args.selection == "joined" and r["status"] != "joined below size":
                continue
            if args.selection == "conflict" and r["status"] != "overlap conflict":
                continue
            i, region = int(r["strip_index"]), int(r["dominant_region"])
            require(0 <= i < len(plan["piece_list"]) and i not in seen, "Bad strip ID")
            piece = dict(zip(fields, plan["piece_list"][i]))
            require(piece["tray"] == 1 and int(r["covered_px"]) == piece["covered_px"]
                    and all(int(r[k])==piece[k] for k in ("x0","x1","y0","y1")), "Different strip")
            require(owners[region]==int(r["section"]), "Different initial placement")
            seen.add(i)
            review.append((region,i,int(r["remaining_px"])))
    else:
        require(args.selection=="all", "Supply a strip review to focus the search")
        for r in rows(old/"result/owners.csv"):
            if args.all_parts or (r["strip_tray"]=="1" and float(r["source_area_vox2"])>=args.minimum):
                review.append((int(r["region"]),-1,round(float(r["source_area_vox2"]))))
    require(len(review)>0, "Empty target selection")
    with (args.out/"targets.csv").open("w",newline="",encoding="utf-8") as output:
        out = csv.writer(output)
        out.writerow(["region","strip","remaining"])
        out.writerows(sorted(review))
    base["refinement"] = dict(source=str(old), inputs_sha256=sha(old/"inputs.json"), selection=args.selection,
                              all_parts=args.all_parts,
                              minimum=args.minimum, nominated=len(review), max_rounds=6,
                              review_sha256=sha(args.review) if args.review else None)
    for name in ("targets.csv","seed.path","joins.csv","search.csv","refits.bin"):
        base["derived"][name] = sha(args.out/name)
    save(args.out/"inputs.json",base)
    print(f"Selected {len(review):,} targets",flush=True)


def branch_sections(args):
    source = args.source.resolve(strict=True)
    parent = read(source / "inputs.json")
    args.sheet = parent["sheet"]
    args.job_dir = parent.get("job_dir")
    args.step, args.halo = parent["grid_step"], parent["halo"]
    require((source/"result/summary.json").is_file(), "Need a checked source generation")
    seed = (source/"seed.path").read_text(encoding="utf-8").strip() if (source/"seed.path").exists() else source
    for name, sig in parent["bindings"].items():
        require(storage.identity(Path(parent["physical"][name]).stat())==sig,"Source changed " + name)
    files = {name:source/name for name in ("targets.csv","growth.csv","joins.csv","search.csv","regions.i32")}
    if args.all_parts:
        files["owners.csv"]=source/"result/owners.csv"
    if (source/"active").exists():
        for name in ("sections.bin","parts.i32","placements.csv"):
            files[name] = source/"active"/name
        if args.stage=="trace":
            require(not (source/"active/trace.path").exists(),"Cannot advance an extended halo twice")
        require(not parent["refinement"].get("context") or args.context or args.stage=="trace",
                "A restored source needs its registered observations")
    else:
        for name in ("growth.bin","refits.bin","placements.csv"):
            files[name] = source/name
        files["proposals.bin"] = Path(seed)/"proposals.bin"
    if args.context:
        extra = read(args.context/"inputs.json")
        require(extra["original"]==parent["original"] and extra["derived"]["regions.i32"]==
                parent["derived"]["regions.i32"], "Different context generation")
        for k in ("grow","fill","grow_chart","fill_chart"):
            require(storage.identity(Path(extra["physical"][k]).stat())==extra["bindings"][k],"Context changed")
        for name in ("support.idx","support.bin","inputs.json"):
            files[name] = args.context/name
    physical = verify(files,args.out)
    prepare(args)
    base = read(args.out/"inputs.json")
    require(base["original"]==parent["original"],"Sheet changed")
    for name in ("regions.i32","strips.i32"):
        require(sha(source/name)==base["derived"][name], "Original assignment differs")
    for name,path in physical.items():
        key="parent_"+name
        base["physical"][key]=path
        base["bindings"][key]=storage.identity(Path(path).stat())
    for name in ("targets.csv","joins.csv","growth.csv","search.csv"):
        shutil.copyfile(source/name,args.out/name)
    # The active root always retains its original ID. A divided part can
    # have a synthetic ID and must not be looked up in the frozen chart list.
    # Include every root, also those already over the strip threshold.
    if args.all_parts:
        area={}
        for r in rows(source/"result/owners.csv"):
            key=int(r["section"])
            area[key]=area.get(key,0)+float(r["source_area_vox2"])
        with (args.out/"targets.csv").open("w",newline="",encoding="utf-8") as output:
            writer=csv.writer(output)
            writer.writerow(["region","strip","remaining"])
            writer.writerows((key,-1,round(value)) for key,value in sorted(area.items()))
        print(f"Selected all {len(area):,} sections",flush=True)
    for name in ("targets.csv","joins.csv","search.csv"):
        base["derived"][name]=sha(args.out/name)
    if args.stage in ("mend","balance"):
        name="restore.csv" if args.stage=="mend" else "conditioning.csv"
        history=source if (source/name).exists() else Path(parent["refinement"]["source"])
        prior=read(history/"inputs.json")
        require(prior["original"]==base["original"] and prior["derived"]["regions.i32"]==base["derived"]["regions.i32"],
                "Different restoration generation")
        require(history==source or parent["refinement"]["inputs_sha256"]==sha(history/"inputs.json"),
                "Parent generation changed")
        shutil.copyfile(history/name,args.out/"prior.csv")
        base["derived"]["prior.csv"]=sha(args.out/"prior.csv")
    base["refinement"] = dict(source=str(source),inputs_sha256=sha(source/"inputs.json"),max_rounds=6,
                              all_parts=args.all_parts or parent["refinement"].get("all_parts",False),
                              context=str(args.context.resolve()) if args.context else None)
    if args.stage=="trace":
        base["refinement"]["trace_rings"]=args.rings
    save(args.out/"inputs.json",base)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("prepare","refine","publish","measure","all","cutscan","split","restore","mend","balance","trace"))
    p.add_argument("--rings",type=int,choices=range(1,5),default=1)
    p.add_argument("--source",type=Path,help="Saved first run, used only to prepare a new branch")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--exe",type=Path,required=True)
    p.add_argument("--review",type=Path)
    p.add_argument("--context",type=Path,help="Registered grow/fill cache from the same assembly")
    p.add_argument("--minimum",type=int,default=0)
    p.add_argument("--all-parts",action="store_true",help="Search every current section, including main sheets")
    p.add_argument("--selection",choices=("joined","conflict","all"),default="all")
    p.add_argument("--threads",type=int,default=12,choices=range(1,65))
    args=p.parse_args()
    if args.all_parts:
        require(args.source and not args.review and not args.minimum and args.selection=="all",
                "--all-parts needs a fresh branch without a selection filter")
    args.out=args.out.resolve()
    if args.source:
        if args.stage in ("cutscan","restore","mend","balance","trace"):
            branch_sections(args)
        else:
            require(args.stage in ("prepare","refine","all"),"Unexpected branch creation")
            make_branch(args)
    if args.stage=="prepare":
        require(args.source is not None,"Supply --source")
        return
    for stage in (("refine","publish","measure") if args.stage=="all" else (args.stage,)):
        args.stage=stage
        invoke(args)
    if args.stage=="measure":
        joint=read(args.out/"inputs.json").get("chart_joint")
        if joint:
            from global_closeup_chart_joints import connected_report, check_connected
            check_connected(connected_report(args.out,joint["section"],joint["seed"]))
        evaluate(args.out,args.out/"score")


if __name__=="__main__":
    main()
