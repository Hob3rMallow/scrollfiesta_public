"""Offline, immutable global close-up campaign. No requests or writes to the live annotator."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

import closeup_mesh_storage as storage

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def require(condition, why):
    if not condition:
        raise ValueError(why)


def engine_record(role, root=ROOT):
    """configs/engines.json's record for a role, as this machine runs it. A build of the record from this repository's
    recipe (engines/build.py ROLE --register) is not byte-identical to it, so the build that configs/engines.local.json
    registers for the role stands in for the record's path and digest, if it is a build of this record (its folder,
    build/engines/<engine>/, is named for it)."""
    root = Path(root)
    record = dict(read(root / "configs/engines.json")["roles"][role]["record"])
    local = root / "configs/engines.local.json"
    build = (read(local).get("roles") or {}).get(role) if local.is_file() else None
    if build and Path(build["path"]).parent.name == record["engine"]:
        record.update(path=build["path"], sha256=build["sha256"])
    record["twins"] = dict(record.get("twins") or {})
    return record


def assembly_twin(record):
    """The assembly record's second build, which a campaign pins as well where the registry lists one (twins.worker:
    a Linux worker's build, with a local copy to check). This repository's registry lists none."""
    return (record.get("twins") or {}).get("worker")


def twin_digest(record):
    twin = assembly_twin(record)
    return twin["sha256"] if twin else None


def twin_matches(record):
    """The listed second build's local copy is the pinned one (true when none is listed)."""
    twin = assembly_twin(record)
    return twin is None or sha(ROOT / twin["local_copy"]) == twin["sha256"]


def annotator_station():
    """The annotator installation that registered sheets (--sheet) and the line reader come from: configs/annotator_ssd.json
    where a workstation keeps a separate SSD installation (its runtime, workspace and caches), else this repository."""
    path = ROOT / "configs/annotator_ssd.json"
    return read(path) if path.is_file() else dict(runtime=str(ROOT))


def verify(paths, dest, *, report_only=False, terminal_parent=None):
    """Require the SSD reserve plus working space for the actual operation.

    A new search needs 64 GiB. A terminal transfer with all offers already
    measured budgets for the entire input partition plus working space.
    A readback of an existing mesh
    needs only its reports. Never re-budget another full copy on top of
    an already written atlas during the safety checks.
    """
    # The storage policy (configs/shared_closeup_mesh_storage.json: a workstation's SSD volumes and the reserve kept
    # on each) is optional. Without one, any volume serves and only the working space below is required.
    allowed = read(storage.POLICY) if storage.POLICY.is_file() else dict(ssd_volumes=None, targets=[])
    physical = {k: str(Path(v).resolve(strict=True)) for k, v in paths.items()}
    if os.name == "nt":
        for name, path in physical.items():
            require(allowed["ssd_volumes"] is None or Path(path).drive.upper() in allowed["ssd_volumes"],
                    f"Off SSD: {name} = {path}")
        vol = dest.resolve().drive.upper()
        reserve = max([t["reserve_gib"] for t in allowed["targets"]
                       if Path(t["root"]).drive.upper() == vol], default=None if allowed["ssd_volumes"] else 0)
        require(reserve is not None, f"Choose a configured SSD for {dest}")
        allowance=4 if report_only else 64
        if terminal_parent is not None:
            partition=Path(terminal_parent).resolve(strict=True)
            require(not report_only and Path(physical['prior']).parent==partition and
                    (partition/'face_component.i32').is_file() and
                    (Path(physical['prior'])/'result/global_surface.vmesh').is_file(),
                    'Expected a full terminal input partition')
            # Only the final cut and one export. The two input pose tables
            # and all of the scan/fit work already exist on another SSD.
            footprint=sum(p.stat().st_size for p in partition.rglob('*') if p.is_file())
            allowance=max(44,12+((footprint+2**30-1)//2**30))
        require(shutil.disk_usage(vol + "/").free > (reserve + allowance) * 2**30, "Insufficient campaign headroom")
    return physical


def generated_sheet(job):
    """Read an assembled job directly, before or after annotator registration."""
    job=Path(job).resolve(strict=True)
    plan=read(job/"plan.json")
    canvas=job/"ink_all/annotator_inputs"
    prep=read(job/"ink_all/annotator_prep.json")
    require(prep["status"]=="complete", "Need a finished strip plan and historical mask")
    config=Path(plan["job_config"])
    require(sha(config)==plan["job_config_sha256"], "Frozen job config changed")
    request=read(config)
    require(plan["id"]==request["id"] and Path(request["raw_zarr"]).samefile(plan["raw_zarr"]),
            "Different generation or scan")
    review=Path(plan["review_dir"]).resolve(strict=True)
    raw=Path(plan["raw_zarr"]).resolve(strict=True)
    axis=job/"axis.csv"
    if not axis.exists():
        axis=Path(plan["axis"])
    require(sha(axis)==plan["axis_sha256"],"Different scroll axis")
    mask,=canvas.glob("*_layers_mask.tif.blocks.json")
    volume,=canvas.glob("*_layers.zarr/0")
    setup=dict(name=plan["id"],job_dir=str(job),layout=str(review/"closeup_context"),
               pool=[str(review)],raw=str(raw),axis=str(axis),voxel_um=request["voxel_um"],
               volume_id=request.get("volume_id",raw.parent.name),z_top_to_bottom=request["z_top_to_bottom"],
               fiber_fields=request.get("fiber_fields",[]),grow_px=256,passes=6,min_gain=.01)
    return dict(sheet=plan["sheet"],closeup=setup,
                inputs=dict(strip_ledger=prep["plan"],mask=str(mask).removesuffix(".blocks.json"),
                            volume=str(volume)))


def prepare(args):
    station = annotator_station()
    runtime = Path(station["runtime"])
    direct = getattr(args,"job_dir",None)
    if direct:
        sheet=generated_sheet(direct)
        require(not args.sheet or args.sheet==sheet["sheet"], "Wrong generated sheet")
        args.sheet=sheet["sheet"]
    else:
        sheets = read(runtime / "configs/ink/readerv2_annotate.json")["sheets"]
        sheet, = [s for s in sheets if s["sheet"] == args.sheet]
    setup = sheet["closeup"]
    src = storage.layout_reads(setup["layout"], seed=True)
    pool, = [storage.layout_reads(path) for path in setup["pool"]]
    mesh = "stage6_repaired.vmesh"
    chart = "stage6_repaired_chart.i32"
    # This mode uses the same single-generation repaired charts for seeding and completion.
    # Do not silently import another pool with colliding IDs.
    for file in (mesh, chart):
        require((src/file).samefile(pool/file), f"Different completion pool: {file}")
    plan = Path(setup["job_dir"]) / "plan.json"
    source_plan = read(plan)
    index = src / "sheet_index.json"
    strip = Path(sheet["inputs"]["strip_ledger"])
    meta = read(pool / "ribbon_layout.json")
    require(Path(source_plan["review_dir"]).resolve() == pool, "Review mismatch")
    require(source_plan["grow_join_round_ceiling"] <= 6, "Unsupported growth history")
    record = engine_record("asm_ribbon")
    paths = dict(layout=src, pool=pool, chart=src/chart, mesh=src/mesh, index=index, strip=strip,
                 mask_blocks=Path(sheet["inputs"]["mask"] + ".blocks.json"),
                 plan=plan, axis=setup["axis"], raw=setup["raw"], volume=sheet["inputs"]["volume"])
    if direct:
        paths["job_config"]=source_plan["job_config"]
        paths["prep"]=Path(setup["job_dir"])/"ink_all/annotator_prep.json"
    else:
        paths["model"]=runtime/setup["model"]["path"]
    for k in ("runtime", "workspace", "ownership_cache", "renderer_cache", "submission_cache", "seed_cache"):
        if k in station:
            paths[k] = station[k]
    for k, item in enumerate(setup["fiber_fields"]):
        paths[f"fibre_{k}"] = item["root"]
    if source_plan.get("prob_zarr"):
        paths["colours"] = source_plan["prob_zarr"]
    registered = {}
    if args.stage == "context":
        for name in ("fill", "grow"):
            registered[name] = pool/f"stage6_{name}.vmesh"
            registered[name + "_chart"] = pool/f"stage6_{name}_chart.i32"
        paths.update(registered)
    physical = verify(paths, args.out)
    ledger = read(strip)
    require(Path(ledger["layout"]).resolve() == pool, "Strip plan layout mismatch")
    fields = ledger["piece_fields"]
    columns = [fields.index(k) for k in ("x0", "x1", "tray")]
    spans = np.asarray(ledger["piece_list"])[:, columns].astype("<i4")
    index_data = read(index)
    require(index_data["schema"] == "closeup-chart-regions-v1", "Unsupported index")
    require(Path(index_data["source"]).resolve() == pool / "region_pack.csv", "Chart generation mismatch")
    rows = index_data["charts"]
    ids = np.fromiter((r["id"] for r in rows), dtype=np.int64)
    require(ids.min() >= 0 and ids.max() < 100_000_000 and (np.diff(ids) > 0).all(), "Noncanonical index")
    require(len(ids) == meta["charts"] and all(r["placed"] for r in rows), "Incomplete input index")
    regions = np.full(int(ids.max()) + 1, -1, dtype="<i4")
    regions[ids] = [r["region"] for r in rows]
    require(regions[ids].min() >= 0 and len(np.unique(regions[ids])) == meta["regions"], "Missing regions")
    require(not args.out.exists(), "Use a new campaign folder")
    args.out.mkdir(parents=True)
    regions.tofile(args.out/"regions.i32")
    spans.tofile(args.out/"strips.i32")
    inputs = dict(schema="global-closeup-input-v1", sheet=args.sheet, scan=setup["volume_id"],
                  voxel_um=setup["voxel_um"], original=setup, physical=physical,
                  bindings={k: storage.identity(Path(v).stat()) for k,v in physical.items()
                            if k in {"mesh","chart","plan","strip","index","axis","mask_blocks"} or k in registered},
                  hashes={k:sha(paths[k]) for k in ("index","strip","axis","plan","mask_blocks")},
                  derived={name:sha(args.out/name) for name in ["regions.i32","strips.i32"]},
                  charts=len(ids), regions=meta["regions"], strip_pieces=ledger["pieces"],
                  tray_pieces=ledger["tray_pieces"], grid_step=args.step, halo=args.halo,
                  input_assembly=source_plan["engines"]["asm_ribbon"],
                  current_assembly_record={k:record[k] for k in ("engine","path","sha256","twins","chart_min_area_within10_fraction")})
    require(record["chart_min_area_within10_fraction"]>=.90 and "afgw8b" in record["engine"],
            "Expected the 42-cube afgw8b assembly with the 90% area requirement")
    pins=[("workstation",record["path"],record["sha256"])]
    if assembly_twin(record):
        pins.append(("worker",assembly_twin(record)["local_copy"],assembly_twin(record)["sha256"]))
    for role,file,expected in pins:
        require(sha(ROOT/file)==expected,"Changed asm_ribbon.record "+role+" binary")
    if direct:
        inputs["job_dir"]=str(Path(direct).resolve())
        for name in ("job_config","prep"):
            inputs["bindings"][name]=storage.identity(Path(physical[name]).stat())
            inputs["hashes"][name]=sha(physical[name])
    save(args.out/"inputs.json", inputs)
    print(f"{args.sheet} / {len(ids):,} charts / {meta['regions']:,} regions / {src}",flush=True)


def invoke(args):
    inputs = read(args.out/"inputs.json")
    if "selective_cut" in inputs:
        require(args.stage in ("publish","measure"), "Selective cut slots are for terminal export only")
    for k,b in inputs["bindings"].items():
        require(storage.identity(Path(inputs["physical"][k]).stat()) == b, f"Changed frozen input: {k}")
    for name,digest in inputs["derived"].items():
        require(sha(args.out/name) == digest, f"Changed assignment file: {name}")
    required = [args.exe.resolve(), args.stage]
    if args.stage == "fit":
        required.extend([inputs["physical"]["layout"], args.out, inputs["grid_step"], inputs["halo"]])
    elif args.stage == "context":
        required.extend([inputs["physical"]["pool"], args.out])
    elif args.stage == "cutscan":
        required.extend([inputs["refinement"]["source"], args.out])
    elif args.stage=="trace":
        roots=[Path(inputs["physical"][k]) for k in ("colours","raw")]
        dimensions=[read(r/"0/.zarray") for r in roots]
        require(dimensions[0]["shape"]==dimensions[1]["shape"],"Trace grids differ")
        require(all(v["chunks"]==[128]*3 and v["dtype"]=="|u1" and v["compressor"] is None
                    and v["dimension_separator"]=="/" and v["order"]=="C" for v in dimensions),
                "Unsupported scan format")
        required.extend([inputs["refinement"]["source"],args.out,*roots,inputs["refinement"]["trace_rings"]])
    elif args.stage in ("restore","split","mend","balance"):
        required.extend([inputs["physical"]["layout"], inputs["refinement"]["source"],
                         args.out, inputs["refinement"].get("context") or "-"])
    elif args.stage in ("resolve","grow","refine"):
        required.extend([inputs["physical"]["layout"], args.out])
    elif args.stage == "measure":
        params = read(inputs["physical"]["strip"])["params"]
        require(params["du"] == params["dv"] == 1, "Unit-pixel coverage required")
        gap = int(params["merge_gap_vox"])
        threshold = int(params["kibble_area_vox2"])
        require(gap == params["merge_gap_vox"] and threshold == params["kibble_area_vox2"],
                "Expected integral strip parameters")
        required.extend([args.out, gap, threshold])
    else:
        required.append(args.out)
    cmd = list(map(str, [*required, args.threads]))
    if args.stage == "measure" and "chart_joint" in inputs:
        cmd[1] = "measure-joint"
        cmd.append(str(inputs["chart_joint"]["section"]))
    started = time.time()
    pin = sha(args.exe)
    suffix = str(time.time_ns())
    log = args.out / (args.stage + "_" + suffix)
    with log.with_suffix(".log").open("w") as f, log.with_suffix(".err").open("w") as err:
        process = subprocess.Popen(cmd, stdout=f, stderr=err, env=dict(os.environ, VESUVIUS_CLOSEUP_CUDA_FIT="0"),
                                   creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0)
        print(f"{args.stage} pid {process.pid} log {log}.log",flush=True)
        rc = process.wait()
    save(log.with_suffix(".json"),dict(command=cmd, inputs_sha256=sha(args.out/"inputs.json"),
                                       sha256=pin, start=started, seconds=time.time()-started, exit_code=rc))
    if rc:
        path=log.with_suffix(".err")
        with path.open("rb") as f:
            f.seek(max(path.stat().st_size-1600,0))
            print(f.read().decode(errors="replace"),file=sys.stderr)
        raise SystemExit(rc)
    print(log.with_suffix(".log").read_bytes()[-650:].decode(errors="replace"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    stages = ("fit","resolve","grow","publish","measure")
    p.add_argument("stage", choices=(*stages,"all","context","prepare"))
    source=p.add_mutually_exclusive_group()
    source.add_argument("--sheet", help="Exact active 42-cube sheet for a new fit")
    source.add_argument("--job-dir",type=Path,help="Completed assembly job with ink_all strip outputs")
    p.add_argument("--exe", type=Path, help="Frozen worker executable, defaults to the current record")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, choices=range(1,65), default=12)
    p.add_argument("--step", type=int, choices=range(1,5), default=2)
    p.add_argument("--halo", type=int, default=8)
    args = p.parse_args()
    if args.stage == "all" and (args.sheet or args.job_dir):
        from global_closeup_mode import Campaign, parse_args
        Campaign(parse_args(sys.argv[1:sys.argv.index("all")]+sys.argv[sys.argv.index("all")+1:])).run()
        return
    if args.exe is None:
        from global_closeup_record import resolve
        args.exe, _ = resolve()
    args.out = args.out.resolve()
    if args.sheet or args.job_dir:
        require(args.stage in ("prepare","all","fit","context") and args.step<=args.halo<=24, "Invalid new fit")
        prepare(args)
    if args.stage=="prepare":
        require(bool(args.sheet or args.job_dir),"Supply --job-dir or --sheet")
        return
    for stage in (stages if args.stage == "all" else (args.stage,)):
        args.stage = stage
        invoke(args)
    if args.stage == "measure":
        from global_closeup_score import evaluate
        evaluate(args.out, args.out/"score")


if __name__ == "__main__":
    main()
