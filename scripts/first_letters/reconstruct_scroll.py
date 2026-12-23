"""Run the recorded First Letters reconstruction profiles with local engine builds.

Start with a local CT mirror, an existing F0 prediction, or a repaired surface grid.
Use 'plan' to inspect the job without creating outputs or running a reconstruction.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/ink"))
from workspace_lock import locked
from reference_inputs import materialize_scan, merge_repair, native_scan

PROFILES = ROOT / "configs/region_jobs/fl_c32"
CASES = {p.name.split("_")[0].upper(): p for p in PROFILES.glob("pherc*_c32_*.json")}
STAGES = ("decouple", "stitch", "mesh", "inventory", "assemble", "review", "layers")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, value):
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def check_profile(job):
    registry = read(ROOT / "configs/engines.json")["roles"]
    pins = read(PROFILES / job["engine_pins"])["roles"]
    repair = read(PROFILES / job["input_prediction"]["surface_recipe"])["repair_engine"]
    pins[repair["role"]] = repair
    chosen = {}
    for role, pin in pins.items():
        # the role's record, or the alternative a newer release keeps buildable for this reconstruction
        entries = [registry[role]["record"], *registry[role].get("alternatives", [])]
        match = next((e for e in entries if all(e[k] == pin[k] for k in ("engine", "sha256"))), None)
        if match is None:
            raise ValueError(
                f"{role} differs from the pinned reconstruction. Use its matching release revision."
            )
        chosen[role] = match
    bounds = job["box_l0_zyx"]
    if (
        len(bounds) != 6
        or any(v % 128 for v in bounds)
        or any(b - a != 32 * 128 for a, b in zip(bounds[::2], bounds[1::2]))
    ):
        raise ValueError(f"Invalid 32-cube bounds in {job['id']}")
    return chosen


def executable(base, record):
    name = Path(record["path"]).stem + (".exe" if os.name == "nt" else "")
    return base / record["engine"] / name


def axis_rows(file):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        data = csv.reader(line for line in stream if line.strip() and not line.startswith("#"))
        next(data)
        return [(int(z), float(y), float(x)) for z, y, x in data]


def fit_priors(job, work, raw, f0, carve):
    """Use the generated job's native CT axis fit and its original F0 pitch measurements."""
    import numpy as np

    bounds = job["box_l0_zyx"]
    level = raw if (raw / ".zarray").is_file() else raw / "0"
    if not (level / ".zarray").is_file() or not (f0 / "cubes_PRED").is_dir():
        raise ValueError(
            "Measuring this profile requires level-0 raw Zarr and --f0-grid with original cubes_PRED."
        )
    ctx = []
    for i, size in enumerate(job["volume_shape_l0"]):
        ctx.extend((max(0, bounds[2 * i] - 128), min((size + 127) // 128 * 128, bounds[2 * i + 1] + 128)))
    axis_job = work / "axis_job.json"
    save(
        axis_job,
        {
            "schema": "region-umbilicus-job-v1",
            "raw": str(level),
            "context_yx": ctx[2:],
            "box_z": bounds[:2],
            "seed_yx": job["axis_seed_yx"],
        },
    )
    rows_file = work / "axis_rows.json"
    subprocess.run([carve, "--umbilicus-rows", axis_job, rows_file], check=True)
    rows = read(rows_file)["rows"]
    z = np.array([r["z"] for r in rows])
    if list(z) != list(range(bounds[0] + 64, bounds[1], 128)):
        raise ValueError("Incomplete axis measurement for this box")
    fits = []
    for key in ("y", "x"):
        a = np.array([r[key] for r in rows], dtype=float)
        middle = a.copy()
        middle[1:-1] = np.median([a[:-2], a[1:-1], a[2:]], axis=0)
        fits.append(np.polyval(np.polyfit(z, middle, 2), z))
    y, x = fits
    for i, values in enumerate(fits):
        center = sum(bounds[2 + 2 * i : 4 + 2 * i]) / 2
        if abs(float(np.mean(values)) - center) > job["max_axis_offset_vox"]:
            raise ValueError("Measured axis falls outside the profile's permitted center offset")
    rows = [[int(zz), float(yy), float(xx)] for zz, yy, xx in zip(z, y, x)]
    axis = work / "axis.csv"
    padded = [[int(z[0]) - 128, y[0], x[0]], *rows, [int(z[-1]) + 128, y[-1], x[-1]]]
    with axis.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Z_l0", "y_l0", "x_l0"])
        writer.writerows((zz, f"{yy:.3f}", f"{xx:.3f}") for zz, yy, xx in padded)
    pitch_job = work / "pitch_job.json"
    save(
        pitch_job,
        {"schema": "region-pitch-job-v1", "pred": str(f0 / "cubes_PRED"), "box": bounds, "axis": rows[1::2]},
    )
    pitch_file = work / "pitch_samples.json"
    subprocess.run([carve, "--pitch", pitch_job, pitch_file], check=True)
    result = read(pitch_file)
    pitch = min(20.0, max(9.5, result["p25"])) if result["samples"] >= 50 else 9.5
    return {
        "axis": str(axis),
        "umbilicus_yx_mid": [round(v, 1) for v in rows[len(rows) // 2][1:]],
        "wrap_pitch": pitch,
    }


def commands(job, tools, raw, fixed, work, priors, threads):
    a = job["assembly"]
    res = job["resources"]

    def count(n):
        return min(n, threads) if threads else n

    axis = priors["axis"]
    y, x = priors["umbilicus_yx_mid"]
    pitch = priors["wrap_pitch"]
    # Checkpoint mode rejects literal zero. Every positive triangle area at
    # these voxel coordinates exceeds the smallest normal double.
    checkpoint_minimum = a["asm_min_area"] or sys.float_info.min
    mesh, inv, asm, review = (work / n for n in ("mesh", "inventory", "assembly", "review"))
    stages = {
        "decouple": [
            tools["decoupler"],
            fixed,
            work / "decoupled",
            "--threads",
            count(32),
            "--subgrid",
            *job["box_l0_zyx"],
            "--tiled",
        ],
        "stitch": [
            tools["decoupler"],
            "--stitch",
            work / "decoupled",
            work / "stitched",
            "--threads",
            count(32),
        ],
        "mesh": [
            tools["grid"],
            work / "stitched",
            mesh,
            "--halo",
            13,
            "--threads-per-cube",
            res["mesh_threads_per_cube"],
            "--max-concurrent",
            count(res["mesh_workers"]),
            "--exe",
            tools["mesher"],
            "--weld",
            tools["weld"],
            "--skip-weld",
            "--trim-inset",
            0,
            "--subgrid",
            *job["box_l0_zyx"],
            "--umb-y",
            y,
            "--umb-x",
            x,
            "--wrap-pitch",
            pitch,
            "--axis-table",
            axis,
            "--skip-existing",
        ],
        "inventory": [
            tools[a["inventory_tool"]],
            mesh / "dump",
            inv,
            work / "assembly.json",
            "--stop-after",
            "source",
        ],
        "assemble": [
            tools[a["asm_tool"]],
            "--bottom-up-checkpoint-case",
            inv / "stage4_inventory.asr",
            asm,
            a["asm_seconds"],
            checkpoint_minimum,
            count(res["asm_workers"]),
        ],
        "review": [
            tools[a["ribbon_tool"]],
            "--winding-ribbon-export-case",
            asm / "proposal.asr",
            axis,
            review,
            a["min_piece_area"],
            raw,
        ],
        "layers": [
            tools["sheet_layers"],
            review / "stage6_repaired.vmesh",
            raw,
            axis,
            work / "layers",
            "--id",
            job["id"],
            "--geometry",
            "--apron",
        ],
    }
    if (
        raw.name == "cubes_RAW"
        or (raw / "cubes_RAW").is_dir()
        or (raw.is_dir() and next(raw.glob("z*_y*_x*.tif"), None))
    ):
        stages["review"].pop()
    return stages


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_binary(role, path, record):
    if not path.is_file():
        raise ValueError(f"Missing {role} at {path}. Run the build stage.")
    digest = sha(path)
    if digest != record["sha256"]:
        local = ROOT / "configs/engines.local.json"
        builds = read(local) if local.is_file() else {}
        # this machine's build of the role's record ("roles"), or of a pinned alternative ("alternatives")
        entry = builds.get("roles", {}).get(role, {})
        alt = builds.get("alternatives", {}).get(record["engine"], {})
        if alt.get("sha256") == digest:
            entry = alt
        if entry.get("sha256") != digest or (ROOT / entry.get("path", "")).resolve() != path.resolve():
            raise ValueError(
                f"Unregistered build at {path}. Build this role with engines/build.py --register."
            )
    return digest


def prediction_command(job, raw, f0, recipe):
    return [
        "socratic-predict",
        "--volume",
        str(raw),
        "--bbox",
        *map(str, job["box_l0_zyx"]),
        "--umbilicus",
        *map(str, job["axis_seed_yx"]),
        "--voxel-size-um",
        str(job["voxel_um"]),
        "--threshold",
        str(recipe["inference"]["threshold"]),
        "--no-case-trim",
        "--max-cpu-threads",
        str(recipe["inference"]["max_cpu_threads"]),
        "--out",
        str(f0),
        "--run",
    ]


def execute(args, job, records, tools, work, raw, scan, fixed, f0, recipe, params):
    stage = args.stage
    receipt = work / "reference_run.json"
    previous = read(receipt) if receipt.is_file() else {}
    if previous and previous["inputs"] != params:
        raise ValueError("This directory belongs to a different run. Choose a new --work directory.")
    if not previous and any(p.name != ".run.lock" for p in work.iterdir()):
        raise ValueError("A new run needs an empty --work directory.")
    state = previous or {"inputs": params, "priors": {}, "completed": [], "binaries": {}}
    save(receipt, state)

    def finish(name):
        state["completed"].append(name)
        save(receipt, state)

    def verify(role):
        digest = checked_binary(role, tools[role], records[role])
        if state["binaries"].get(role, digest) != digest:
            raise ValueError(f"The {role} binary changed since this run started.")
        state["binaries"][role] = digest
        save(receipt, state)
        return digest

    if stage == "predict" or (stage == "all" and not args.fixed_grid and not args.f0_grid):
        if "predict" not in state["completed"]:
            if args.f0_grid:
                raise ValueError(
                    "--f0-grid supplies existing predictions. Omit it to generate F0 under --work."
                )
            subprocess.run(prediction_command(job, raw, f0, recipe), check=True)
            finish("predict")
        if stage == "predict":
            return
    if stage == "scan" or (stage == "all" and not args.render_raw and not native_scan(raw)):
        if scan != raw and "scan" not in state["completed"]:
            if args.render_raw:
                raise ValueError(
                    "--render-raw supplies an existing renderer input. Omit it to convert the source scan."
                )
            materialize_scan(raw, scan, job)
            finish("scan")
        if stage == "scan":
            return
    priors = state["priors"] or dict(job["priors"])
    if not state["priors"]:
        if "axis" in priors:
            priors["axis"] = str(PROFILES / priors["axis"])
        else:
            verify("carve")
            priors = fit_priors(job, work, raw, f0, tools["carve"])
        if len(axis_rows(Path(priors["axis"]))) != 34:
            raise ValueError("The profile must have 32 axis rows plus two guard rows")
        state["priors"] = priors
        save(receipt, state)
    config = read(PROFILES / job["assembly_template"])
    config.pop("source_template_sha256", None)
    inventory_threads = job["resources"]["inventory_threads"]
    config["compute"]["threads"] = min(inventory_threads, args.threads or inventory_threads)
    config["raw_source"]["path"] = str(scan)
    config["bake"]["exe"] = str(tools["bake"])
    cy, cx = priors["umbilicus_yx_mid"]
    config["verdict"].update(umb_y=cy, umb_x=cx, pitch=priors["wrap_pitch"], axis_table=priors["axis"])
    config["pose"] = {"axis_table": priors["axis"]}
    config["pile_bbox"] = job["box_l0_zyx"]
    save(work / "assembly.json", config)
    cmds = commands(job, tools, scan, fixed, work, priors, args.threads)
    stage_cmds = {k: [str(v) for v in cmd] for k, cmd in cmds.items()}
    save(work / "commands.json", stage_cmds)
    if stage == "prepare":
        print(work / "commands.json")
        return
    if stage == "repair" or (stage == "all" and not args.fixed_grid):
        if "repair" not in state["completed"]:
            if args.fixed_grid:
                raise ValueError(
                    "--fixed-grid supplies an existing grid. Omit it to create one under --work."
                )
            digest = verify("f0_fixer")
            workers = min(args.threads or recipe["repair_threads"], recipe["repair_threads"])
            merge_repair(
                job, f0, fixed, work / "repair_windows", priors, tools["f0_fixer"], digest, recipe, workers
            )
            finish("repair")
        if stage == "repair":
            return
    for step in STAGES if stage == "all" else (stage,):
        if step in state["completed"]:
            continue
        index = STAGES.index(step)
        if index and STAGES[index - 1] not in state["completed"]:
            raise ValueError(f"Run {STAGES[index - 1]} before {step}.")
        cmd = stage_cmds[step]
        for role, path in tools.items():
            if str(path) in cmd or (step == "inventory" and role == "bake"):
                verify(role)
        print(step, json.dumps(cmd), flush=True)
        env = dict(os.environ, OMP_NUM_THREADS=str(args.threads or job["resources"]["inventory_threads"]))
        subprocess.run(cmd, cwd=work, env=env, check=True)
        finish(step)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scroll", type=str.upper, choices=sorted(CASES))
    ap.add_argument(
        "stage",
        choices=("plan", "build", "predict", "scan", "prepare", "repair", *STAGES, "all"),
        nargs="?",
        default="plan",
    )
    ap.add_argument("--raw", type=Path, help="local raw Zarr for this volume")
    ap.add_argument("--fixed-grid", type=Path, help="repaired surface grid containing cubes_PRED")
    ap.add_argument(
        "--render-raw", type=Path, help="existing renderer-ready uncompressed Zarr or cubes_RAW directory"
    )
    ap.add_argument("--f0-grid", type=Path, help="original prediction grid for measuring missing pitch")
    ap.add_argument("--work", type=Path, help="output directory dedicated to this profile")
    ap.add_argument(
        "--bin-dir",
        type=Path,
        default=ROOT / "build/engines",
        help="parent of the record-specific build directories",
    )
    ap.add_argument("--threads", type=int, help="cap recorded worker and thread counts")
    args = ap.parse_args()
    if args.threads is not None and args.threads < 1:
        ap.error("--threads must be positive")
    job = read(CASES[args.scroll])
    records = check_profile(job)
    tools = {k: executable(args.bin_dir.resolve(), v) for k, v in records.items()}
    source = ROOT / "data" / job["scroll"]
    raw = (args.raw or source / "raw.zarr").resolve()
    work = (args.work or ROOT / "output/reference_scrolls" / job["id"]).resolve()
    fixed = (args.fixed_grid or work / "f0_fixed").resolve()
    f0 = (args.f0_grid or work / "f0_pred").resolve()
    scan = (
        args.render_raw.resolve()
        if args.render_raw
        else raw
        if native_scan(raw)
        else work / "render_raw.zarr"
    )
    recipe = read(PROFILES / job["input_prediction"]["surface_recipe"])
    if args.stage == "build":
        if args.bin_dir.resolve() != (ROOT / "build/engines").resolve():
            ap.error("build installs into build/engines. Use --bin-dir to select an existing installation.")
        built = set()
        for role, rec in records.items():
            if rec["engine"] not in built:
                subprocess.run([sys.executable, ROOT / "engines/build.py", role, "--engine", rec["engine"],
                                "--register"], check=True)
                built.add(rec["engine"])
        return
    priors = dict(job["priors"])
    if "axis" in priors:
        priors["axis"] = str(PROFILES / priors["axis"])
    params = {
        "profile": job,
        "raw": str(raw),
        "render_raw": str(scan),
        "fixed_grid": str(fixed),
        "f0_grid": str(f0),
        "configuration_sha256": {
            name: sha(PROFILES / name)
            for name in (
                job["engine_pins"],
                job["assembly_template"],
                job["input_prediction"]["surface_recipe"],
                *([job["priors"]["axis"]] if "axis" in job["priors"] else []),
            )
        },
        "bin_dir": str(args.bin_dir.resolve()),
        "threads": args.threads,
    }
    if args.stage == "plan":
        views = (
            priors
            if "axis" in priors
            else {
                "axis": str(work / "axis.csv"),
                "umbilicus_yx_mid": ["<measured y>", "<measured x>"],
                "wrap_pitch": "<measured pitch>",
            }
        )
        print(
            json.dumps(
                {
                    "profile": job["id"],
                    "scroll": job["scroll"],
                    "raw_url": job["raw_url"],
                    "bounds_zyx": job["box_l0_zyx"],
                    "priors": priors,
                    "surface_prediction": prediction_command(job, raw, f0, recipe),
                    "repair_windows": recipe["repair_windows"],
                    "render_scan": scan,
                    "commands": commands(job, tools, scan, fixed, work, views, args.threads),
                },
                default=str,
                indent=2,
            )
        )
        return
    work.mkdir(parents=True, exist_ok=True)
    with locked(work / ".run.lock", timeout=0):
        execute(args, job, records, tools, work, raw, scan, fixed, f0, recipe, params)


if __name__ == "__main__":
    main()
