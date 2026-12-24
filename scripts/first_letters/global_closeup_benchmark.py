"""Reproducible, offline baseline for the same frozen strip IDs as a global run."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from global_closeup import ROOT, read, require, save, sha, storage, verify
from global_closeup_score import rows

sys.path.insert(0,str(ROOT/"scripts"))


def sample(plan, seed, each, review=None, paired=()):
    fields = plan["piece_fields"]
    bands = [0,1000,5000,20000,50000,100000,200000,250000,float("inf")]
    pieces = [dict(zip(fields, row)) for row in plan["piece_list"]]
    def rank(i):
        return hashlib.sha256(f"{seed}:{i}".encode()).digest()
    def record(i, cohort):
        p=pieces[i]
        return dict(strip=i, cohort=cohort, covered_px=p["covered_px"], tray=p["tray"],
                    box=[p[k] for k in ("x0","y0","x1","y1")])
    selected={}
    # Extra demonstration pairs and near-threshold failures are never pooled
    # into the probability sample. Record the selection before inspecting results.
    for i in paired:
        require(0<=i<len(pieces), "Unknown comparison strip")
        selected[i]=record(i,"paired")
    for left,right in zip(bands,bands[1:]):
        pool=[i for i,r in enumerate(pieces) if left<=r["covered_px"]<right]
        for i in sorted(pool,key=rank)[:each]:
            selected[i]=dict(record(i,f"area_{left}"),population=len(pool))
    if review:
        near=[]
        for row in rows(review):
            if row["status"]!="joined below size" or int(row["covered_px"])<200000:
                continue
            i=int(row["strip_index"])
            require(int(row["covered_px"])==pieces[i]["covered_px"] and
                    all(int(row[k])==pieces[i][k] for k in ("x0","x1","y0","y1")), "Wrong review")
            if i not in selected:
                near.append(i)
        for i in sorted(near,key=rank)[:each*2]:
            selected[i]=record(i,"joined_below")
    return list(selected.values())


def execute(cmd,folder,log,threads):
    env=dict(os.environ,OMP_NUM_THREADS=str(threads),OPENBLAS_NUM_THREADS="1",VESUVIUS_CLOSEUP_CUDA_FIT="0")
    before=time.perf_counter()
    with (folder/(log+".log")).open("wb") as out:
        p=subprocess.run(list(map(str,cmd)),stdout=out,stderr=subprocess.STDOUT,env=env,cwd=folder,
                         creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name=="nt" else 0)
    return dict(rc=p.returncode,seconds=time.perf_counter()-before,cmd=list(map(str,cmd)),threads=threads)


def stage(args):
    source=args.source.resolve(strict=True)
    meta=read(source/"inputs.json")
    base=args.out
    cfg=meta["original"]
    for k,v in meta["bindings"].items():
        require(storage.identity(Path(meta["physical"][k]).stat())==v, f"Source changed {k}")
    layout=storage.layout_reads(cfg["layout"],seed=True)
    pool,=[storage.layout_reads(i) for i in cfg["pool"]]
    runtime=Path(meta["physical"]["runtime"])
    engine=read(runtime/"configs/engines.json")["roles"]["fiber_closeup"]["record"]
    exe=(runtime/engine["path"]).resolve(strict=True)
    if args.engine=="sheet":
        exe=Path(cfg["tools"]["ink_closeup"]).resolve(strict=True)
        engine=read(exe.parent/"manifest.json")
    manifest=exe.parent/"manifest.json"
    require(sha(exe)==engine["sha256"]==read(manifest)["sha256"],"Production engine changed")
    paths=verify(dict(meta["physical"],exe=exe,manifest=manifest),base)
    plan=Path(paths["strip"])
    require(sha(plan)==meta["hashes"]["strip"],"Strip plan changed")
    chosen=sample(read(plan),args.seed,args.each,args.review,args.paired)
    require(bool(chosen),"Empty comparison")
    print(f"Locked {len(chosen)} pieces, {exe}",flush=True)
    base.mkdir(exist_ok=False,parents=True)
    save(base/"cohorts.json",chosen)
    # The native reader can build a .chartidx alongside its mesh. Isolate
    # that index and the complete generation so no production file is written.
    cache=base/"layout"
    cache.mkdir()
    bindings={}
    for name in ("sheet_index.json","stage6_repaired_chart.i32","stage6_repaired.vmesh"):
        original=layout/name
        if name!="sheet_index.json":
            require(original.samefile(pool/name),"Different seed and completion pools")
        print("Copy and verify",name,flush=True)
        shutil.copy2(original,cache/name)
        digest=sha(original)
        require(sha(cache/name)==digest,"Staged mesh content differs")
        bindings[name]=storage.identity((cache/name).stat())
    start=execute([exe,"--build-index",cache/"stage6_repaired.vmesh",cache/"stage6_repaired_chart.i32"],
                  base,"index",args.threads)
    save(base/"index.json",start)
    require(start["rc"]==0,"Native chart index failed")
    name="stage6_repaired.vmesh.chartidx"
    bindings[name]=storage.identity((cache/name).stat())
    require(storage.layout_reads(cache,seed=True)==cache,"Unexpected SSD placement")
    save(base/"baseline.json",dict(source=str(source),sheet=meta["sheet"],strip_sha256=sha(plan),
         inputs_sha256=sha(source/"inputs.json"),cohorts_sha256=sha(base/"cohorts.json"),
         sampling_seed=args.seed,per_stratum=args.each,physical=paths,layout=str(cache),bindings=bindings,
         original=cfg,engine=args.engine,sha256=engine["sha256"],manifest_sha256=sha(manifest)))
    print("Index verified",flush=True)


def baseline(args):
    from closeup_fibers import completion_job, completion_relaxes, completion_sources
    base=args.out
    info=read(base/"baseline.json")
    cfg=info["original"].copy()
    layout=Path(info["layout"])
    exe=Path(info["physical"]["exe"])
    require(sha(exe)==info["sha256"] and sha(info["physical"]["manifest"])==info["manifest_sha256"],
            "Changed executable or manifest")
    require(sha(base/"cohorts.json")==info["cohorts_sha256"],"Changed comparison")
    for name,binding in info["bindings"].items():
        require(storage.identity((layout/name).stat())==binding,"Changed layout "+name)
    cfg.update(layout=str(storage.layout_reads(layout,seed=True)),pool=[str(storage.layout_reads(layout))])
    require(not cfg.get("layer_pairs") and not cfg.get("seed_surface"),"Unsupported seed configuration")
    frozen=dict(tools=dict(fiber_closeup=dict(path=str(exe),sha256=info["sha256"])))
    relax=completion_relaxes(frozen,cfg)
    subjects=read(base/"cohorts.json")
    for case in subjects[slice(args.start,args.stop)]:
        name="s"+str(case["strip"])
        folder=base/name
        if (folder/"times.json").is_file():
            continue
        require(not folder.exists(),f"Incomplete previous baseline at {folder}")
        folder.mkdir()
        req=dict(seed_box=case["box"],operation="align-closeup")
        seed=folder/"fiber_seed"
        seed.mkdir()
        job={k:cfg[k] for k in ("layout","raw","axis","voxel_um","z_top_to_bottom")}
        job.update(id=name,out_dir=str(seed),seed_box=req["seed_box"],grow_px=cfg["grow_px"],
                   complete_gaps=False,seed_all_pieces=True)
        save(seed/"seed.json",job)
        times=dict(case=case)
        times["seed"]=execute([exe,seed/"seed.json","--stop-after","surface"],folder,"seed",args.threads)
        if times["seed"]["rc"]==0:
            fiber=folder/"fiber"
            fiber.mkdir()
            save(fiber/"sources.json",completion_sources(cfg,ROOT,ssd=True))
            job=completion_job(folder,name,seed/name,cfg["passes"],cfg["min_gain"],cfg,req,fiber,name,relax=relax)
            save(folder/"chain.json",job)
            times["chain"]=execute([exe,folder/"chain.json","--complete-chain"],folder,"completion",args.threads)
        save(folder/"times.json",times)
        print(name,case["cohort"],case["covered_px"],[(k,r["rc"],round(r["seconds"],1))
              for k,r in times.items() if k!="case"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("stage","baseline"))
    p.add_argument("--source",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--engine",choices=("record","sheet"),default="record")
    p.add_argument("--review",type=Path)
    p.add_argument("--paired",type=int,nargs="*",default=[])
    p.add_argument("--each",type=int,default=5)
    p.add_argument("--seed",default="global-closeup-v1")
    p.add_argument("--start",type=int,default=0)
    p.add_argument("--stop",type=int)
    p.add_argument("--threads",type=int,default=4,choices=range(1,65))
    args=p.parse_args()
    args.out=args.out.resolve()
    (stage if args.stage=="stage" else baseline)(args)


if __name__=="__main__":
    main()
