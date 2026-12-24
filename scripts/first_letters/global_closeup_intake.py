"""Install one audited global atlas as an additional 42-cube annotator sheet.

Run from an SSD staging folder with the installed annotator Python. Check and
catalog are offline. Prep renders into a private take-in. Only intake publishes.
The original plan, assembly, sheet, frozen requests and labels are never edited.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from global_closeup import assembly_twin, engine_record, twin_digest


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def tally(ledger):
    fields = ledger["piece_fields"]
    px, kind = fields.index("covered_px"), fields.index("tray")
    rows = ledger["piece_list"]
    params = ledger["params"]
    require(params["kibble_area_vox2"] == 250000 and params["merge_gap_vox"] == 16 and
            params["du"] == params["dv"] == 1, "Changed strip policy")
    require(all(r[kind] == int(r[px] < 250000) for r in rows), "Inconsistent tray classification")
    area = sum(r[px] for r in rows)
    small = sum(r[px] for r in rows if r[kind])
    return dict(pieces=len(rows), tray_pieces=sum(r[kind] for r in rows), total=area, tray=small,
                tray_percent=100 * small / area, lines=len(ledger["line_list"]))


def check_parent(original, current, before, active, workspace):
    """Allow only separately accepted, append-only close-ups during long renders."""
    def identity(sheet):
        return {k: v for k, v in sheet.items() if k != "patches"}
    require(identity(original) == identity(current), "Parent identity or inputs changed")
    previous = original.get("patches", [])
    patches = current.get("patches", [])
    require(patches[:len(previous)] == previous, "Existing parent patch changed")
    appended = patches[len(previous):]
    lines = {r["name"]: r for r in before if not r.get("pipeline_preview")}
    require(lines and len({p["id"] for p in patches}) == len(patches), "Missing source or duplicate patch")
    changes = {}
    for p in appended:
        k = p["line"]
        require(k in lines and re.fullmatch(r"cu[a-zA-Z0-9_]+", p["id"]), "Unexpected parent edit")
        d = workspace/"closeups"/p["id"]
        request, state = read(d/"request.json"), read(d/"state.json")
        require(request["sheet"] == original["sheet"] and request["line"] == k and
                request["id"] == state["id"] == p["id"] and state["state"] == "accepted" and
                p["line_index"] == lines[k]["line"], "Unverified parent edit")
        changes.setdefault(k, []).append(p)
    for k, row in lines.items():
        if k not in changes:
            require(active.get(k) == row, "Unexplained parent change " + k)
            continue
        x, y, w, h = row["page_box"]
        width = max([w]+[p["page_rect"][2]-x for p in changes[k]])
        height = max([h]+[p["page_rect"][3]-y for p in changes[k]])
        expected = dict(row, width=width, height=height, page_box=[x, y, width, height])
        require(active.get(k) == expected, "Unexplained parent dimensions " + k)
        live = read(workspace/row["dir"]/"region.json")
        require(all(live[field] == expected[field] for field in ("name", "sheet", "width", "height", "page_box"))
                and {p["id"] for p in changes[k]}.issubset(live["closeups"]),
                "Accepted change is absent from live parent " + k)
    return dict(unchanged_lines=len(lines)-len(changes), accepted_edits=len(appended),
                edited_lines=sorted(changes))


def verify_result(root, production, policy):
    """Bind the decision, immutable geometry, tests and original job."""
    decision = read(root / "result.json")
    stages = read(root / "campaign.json")
    atlas = Path(decision["atlas"]).resolve(strict=True)
    require(root in atlas.parents, "Select the campaign that actually wrote the winning atlas")
    label = atlas.parent.name + ".atlas"
    original = Path(decision["source"]) / "inputs.json"
    require(sha(original) == decision["input_hash"], "Changed source")
    inputs = read(original)
    locations = {k: Path(v) for k, v in inputs["physical"].items()}
    for k, digest in inputs["hashes"].items():
        require(sha(locations[k]) == digest, "Changed original " + k)
    require(production.layout_reads(locations["layout"], seed=True).samefile(locations["layout"]),
            "Unexpected source relocation")
    require(production.surface_reads(atlas / "result/global").parent.samefile(atlas / "result"),
            "Unexpected atlas relocation")
    if "stages" in stages:
        export = stages["stages"][label]
    else:
        # A continuation keeps the original binary contract but has its
        # own renderer and cumulative corner ledger. Require the census
        # to have verified this exact export before offering it to intake.
        require(atlas.parent.parent == root and label == "partition.atlas" and
                read(atlas.parent/"source.json")["cut"].get("extended"), "Unexpected atlas driver")
        native = read(atlas/"atlas.json")
        check = read(atlas/"census/run.json")
        digest = sha(atlas.parent/"source.json")
        require(not native["rc"] and not check["rc"] and native["inputs"] == digest == check["inputs"] and
                native["sha256"] == stages["binary"] == check["sha256"], "Extension receipts differ")
        proof = read(root/"source_readback.json")
        require(decision["source_readback"] == proof and proof["score_sha256"] == sha(atlas/"score.json")
                and proof["source_faces_once"] and proof["source_world_positions_exact"] and
                proof["vertex_provenance_exact"], "Incomplete extension readback")
        bindings = check.get("export_bindings", {})
        needed = {"assembly/"+s for s in ("score.json","map.bin","joints.bin","result/global_surface.vmesh",
                  "result/summary.json","result/coverage.json","result/global_surface_frame.i32",
                  "result/global_surface_component.i32","validation/audit.json","validation/run.json")}
        require(needed <= bindings.keys(), "Need an independent census of the extended atlas")
        export = dict(command=native["cmd"], seconds=native["seconds"], sha256=stages["binary"],
                      bindings=bindings)
    for name, identity in export["bindings"].items():
        require(production.identity((atlas.parent / name).stat()) == identity, "Changed export " + name)
    for role, pin in (("workstation", policy["sha256"]), ("worker", twin_digest(policy))):
        require(stages["contract"][role] == pin, "Assembly generation differs from active record")
    score = read(atlas / "score.json")
    mesh = read(atlas / "result/summary.json")
    require(score == decision["score"] and score["mesh"] == mesh and score["export"] ==
            read(atlas / "result/coverage.json"), "Different campaign score and geometry")
    require(mesh["mesh_readback"] and not mesh["remaining_conflicts"] and
            not score.get("cuts", {}).get("rollback_required", 0), "Unresolved cuts or duplicates")
    audit_file = atlas / "validation/audit.json"
    audit = read(audit_file)
    require(audit == decision["validation"]["counts"] and sha(audit_file) == decision["validation"]["sha256"]
            and read(atlas / "validation/run.json")["rc"] == 0 and audit["faces"] == mesh["faces"]
            and audit["vertices"] == mesh["vertices"] and not audit["remaining_conflicts"]
            and not audit["incident"] and not audit["cross_frame"] and not audit["within_frame"],
            "Missing or failed readback audit")
    census = read(atlas / "census/census.json")
    require(read(atlas / "census/run.json")["rc"] == 0 and census["charts"] == inputs["charts"] and
            census["all"]["input_area"] > 0, "Missing complete source census")
    require(score["sheet"] == inputs["sheet"] == decision["sheet"] and
            score["retention"]["credited_pixels"] == score["export"]["credited_pixels"] > 0,
            "Different parent or no demonstrated recovery")
    return atlas, locations, dict(campaign=str(root), decision_sha256=sha(root / "result.json"),
        input_sha256=decision["input_hash"], atlas=str(atlas), atlas_stage=export,
        score=score, validation=decision["validation"], census=census)


class Intake:
    def __init__(self, args):
        self.args = args
        self.rt = root = args.runtime.resolve(strict=True)
        require((root / ".annotator-runtime.json").is_file(), "Use the SSD annotator installation")
        sys.path[:0] = [str(root / "scripts" / key) for key in ("", "first_letters", "ink", "assemble")]
        import annotator_storage
        import annotator_take_in
        import closeup_mesh_storage
        self.take, self.store, self.prod = annotator_take_in, annotator_storage, closeup_mesh_storage
        require(self.take.ROOT.samefile(root) and self.prod.ROOT.samefile(root), "Mixed runtime")
        self.settings, self.volumes = self.store.installation(root)
        self.cfg = root / "configs/ink/readerv2_annotate.json"
        self.ws = Path(self.settings["workspace"]) / "workspace.json"
        self.policy = engine_record("asm_ribbon", root)
        require("afgw8b" in self.policy["engine"] and self.policy["chart_min_area_within10_fraction"] >= .90,
                "Incorrect 42-cube assembly")
        self.twin = assembly_twin(self.policy)
        for file, pin in [(root/self.policy["path"], self.policy)] + ([(root/self.twin["local_copy"], self.twin)] if self.twin else []):
            require(sha(file) == pin["sha256"], "Assembly binary mismatch")
        self.atlas, source, self.proof = verify_result(args.campaign.resolve(strict=True), self.prod, self.policy)
        self.parent_path = source["plan"]
        self.parent = original = read(self.parent_path)
        require(original["sheet"] == self.proof["score"]["sheet"] and original["grow_join_round_ceiling"] == 6
                and "checkpoint_qualification_sha256" in original, "Expected qualified 42-cube parent")
        require(sha(original["job_config"]) == original["job_config_sha256"] and
                sha(original["axis"]) == original["axis_sha256"], "Parent request changed")
        job = read(original["job_config"])
        require(job["label"] == "42x42x42" and job["id"] == original["id"] and
                job["ink_all"]["annotator_first"] and job["ink_all"]["block_mask"] and
                not job["ink_all"].get("remote_split"), "Expected local annotator-first 42-cube job")
        self.job = job
        self.take.require_qualified_assembly(original)
        self.take.check_pins(original)
        require(re.fullmatch(r"c42global[a-z0-9]+", args.tag), "Choose a new c42global tag")
        self.scroll = job["scroll"]
        self.z = f"z{int(job['box_l0_zyx'][0]):05d}"
        self.box = f"{self.scroll}_{args.tag}_{self.z}"
        self.prefix = f"{self.scroll}{args.tag}_{self.z}"
        self.sheet = f"{self.box}_{job['label']}"
        self.ident = self.box.lower()
        self.target = Path(self.settings["takein_root"]) / self.ident
        self.plan = self.target / "plan.json"
        self.review = self.target / "review"
        self.prefix_cfg = root / f"configs/ink/readerv2_vcrender_{self.ident}.json"
        self.receipt = self.target / "global_closeup.json"
        self.group = dict(scroll=self.scroll, name=f"{self.scroll} Global close-ups (42^3, {self.z})",
                          boxes=[self.box], region_prefixes=[self.prefix])
        require(not os.environ.get("RV2A_CONFIG") and not os.environ.get("VESUVIUS_RUN_SPEC"),
                "Do not inherit a different annotator or campaign")
        cfg = read(self.cfg)
        self.old, = [s for s in cfg["sheets"] if s["sheet"] == original["sheet"]]
        require(self.old["scroll"] == self.scroll and (root / cfg["workspace"]).samefile(self.ws.parent)
                and (root / self.old["closeup"]["layout"]).samefile(source["layout"])
                and (root / self.old["closeup"]["raw"]).samefile(job["raw_zarr"]),
                "Live parent, scan or workspace changed")
        self.store.check_sheet(root, cfg, self.old, self.old["closeup"])
        model = cfg.get("model_by_scroll", {}).get(self.scroll) or cfg["model"]
        require(model["sha256"] == self.old["closeup"]["model"]["sha256"] == sha(root / model["checkpoint"]),
                "Different publication model")
        paths = dict(runtime=root, python=Path(sys.executable), config=self.cfg, workspace=self.ws,
                     raw=Path(job["raw_zarr"]), model=root/model["checkpoint"], job=self.parent_path,
                     atlas=self.atlas, axis=Path(original["axis"]), installation=Path(self.settings["takein_root"]))
        for k in ("ownership_cache", "renderer_cache", "seed_cache"):
            paths[k] = Path(self.settings[k])
        for i, field in enumerate(job.get("fiber_fields", [])):
            paths["fibre_" + str(i)] = Path(field["root"])
        if args.stage != "check":
            paths.update(driver=Path(__file__), binary=args.exe.resolve(strict=True))
        self.paths = {k: str(self.store.require_ssd(path, self.volumes, k)) for k, path in paths.items()}
        require(self.target.parent.samefile(Path(self.settings["takein_root"])) and
                self.target.resolve() != Path(original["exp"]).resolve(), "Cannot replace the parent")
        self.store.require_ssd(self.target, self.volumes, "new sheet")
        policy = read(root / "configs/shared_closeup_mesh_storage.json")
        reserve = max(t["reserve_gib"] for t in policy["targets"]
                      if Path(t["root"]).drive.upper() == self.target.resolve().drive.upper())
        free = shutil.disk_usage(self.target.parent).free / 2**30
        working = 240 if args.stage in ("catalog", "check") else 0
        if args.stage == "check":
            self.fresh(cfg)
        require(free > reserve + working,
                f"Insufficient SSD space for {args.stage} at {self.target.parent.resolve()}. "
                f"{free:.1f} GiB available, need more than {reserve + working:g} GiB "
                f"({working:g} GiB working space plus {reserve:g} GiB reserve)")
        print(self.sheet, "from", original["sheet"], "available GiB", round(free, 1), flush=True)

    def fresh(self, cfg):
        for row in cfg["sheets"] + cfg.get("retired_sheets", []):
            require(not any(str(row.get(k, "")).casefold() == val.casefold() for k, val in (
                ("prefix", self.prefix), ("box", self.box), ("sheet", self.sheet))), "Name already in use")
        require(not self.prefix_cfg.exists(), "A renderer config already exists for this name")
        require(not any(s["name"].lower().startswith(self.prefix.lower()) or s.get("box") == self.box
                        for s in read(self.ws)["regions"]), "Workspace collision")
        require(not any(s.name.casefold().startswith(self.prefix.casefold())
                        for s in (self.ws.parent / "regions").iterdir()), "Stale region directory")

    def make_plan(self):
        """Reuse the certified parent checkpoint, then pin current downstream tools."""
        exp = self.target
        (exp / "scratch").mkdir()
        (exp / "logs").mkdir()
        (exp / "stages").mkdir()
        axis = exp / "axis.csv"
        shutil.copy2(self.parent["axis"], axis)
        require(sha(axis) == self.parent["axis_sha256"], "Axis differs after staging")
        reg = read(self.rt / "configs/engines.json")["roles"]
        pins = {}
        for role in self.take.PINNED_ROLES:
            current = reg[role]["record"]
            path = self.store.require_ssd(self.rt / current["path"], self.volumes, role)
            require(path.is_file() and sha(path) == current["sha256"], "Missing installed " + role)
            pins[role] = dict(engine=current.get("engine") or path.parent.name, path=path.as_posix(),
                              sha256=current["sha256"])
        pins["asm_ribbon"]["twins"] = {"worker": self.twin} if self.twin else {}
        binary = pins["sheet_layers_blocks"]
        frozen = exp / "bin/sheet_layers_blocks/sheet_layers.exe"
        frozen.parent.mkdir(parents=True)
        shutil.copy2(binary["path"], frozen)
        require(sha(frozen) == binary["sha256"], "Staged renderer differs")
        self.take.save(exp / "bin/manifest.json", dict(sheet_layers_blocks=dict(
            path=frozen.relative_to(exp).as_posix(), sha256=binary["sha256"])))
        cfg = exp / (self.ident + ".json")
        job = dict(self.job, id=self.ident, exp=str(exp),
                   _doc="Global close-ups from " + self.parent["sheet"] + ". Independently packed coordinates.")
        job["ink_all"] = dict(job["ink_all"], sheet_strip_plan=dict(exe=pins["sheet_strip"]["path"],
                              sha256=pins["sheet_strip"]["sha256"]))
        job["ink_all"].pop("annotator_output", None)
        self.take.save(cfg, job)
        use = ["assembly_run", "engine", "fibre_frame", "min_piece_area", "raw_zarr", "source_sweep_box",
               "checkpoint_qualification_sha256", "grow_join_round_ceiling"]
        plan = {k: self.parent[k] for k in use}
        plan.update(created_utc=now(), schema=self.take.SCHEMA, rev=1, revisions=[], id=self.ident,
                    box=self.box, sheet=self.sheet, prefix=self.prefix, exp=str(exp), job_config=str(cfg),
                    job_config_sha256=sha(cfg), review_dir=str(self.review), axis=str(axis),
                    axis_sha256=sha(axis), engines=pins, bake=pins["bake"], sheet_layers=binary,
                    owner="global-closeup", jobs=[], global_closeup=str(self.receipt),
                    job_options=dict(mem_cap=True, env=dict(TMP=str(exp/"scratch"), TEMP=str(exp/"scratch"),
                                     OMP_NUM_THREADS="8", OMP_STACKSIZE="512M", PYTHONDONTWRITEBYTECODE="1")))
        # Keep the solver's pixel centres and signed normals. Re-exporting
        # via a corner grid discards valid boundary samples on these charts.
        import toolchain_env as te
        library = self.args.exe.with_name("global_closeup_layers.dll")
        self.store.require_ssd(library, self.volumes, "native CT library")
        raw = te.local_path(plan["raw_zarr"])
        self.store.require_ssd(raw, self.volumes, "native scanner")
        plan["global_layers"] = dict(library=str(library), sha256=sha(library), raw=str(raw))
        plan.setdefault("claims", {})["prep"] = dict(mem_gb=140, threads=16, gpu="none", gpu_fallback=False)
        self.take.check_pins(plan)
        self.take.require_qualified_assembly(plan)
        self.take.save(self.plan, plan)
        return plan

    def execute(self, name, cmd):
        log = self.target / "logs" / (name + ".log")
        scratch = str(self.target / "scratch")
        env = dict(os.environ, TMP=scratch, TEMP=scratch, OMP_NUM_THREADS=str(self.args.threads))
        print("Running", name, "log", log, flush=True)
        with log.open("ab") as out:
            subprocess.run(list(map(str, cmd)), cwd=self.rt, env=env, check=True, stdout=out, stderr=subprocess.STDOUT)

    def indices(self, plan):
        from intake_closeup import seed_layout
        page = seed_layout(self.review)
        mesh = self.review / "stage6_repaired.vmesh"
        index = self.review / "stage6_repaired.vmesh.chartidx"
        if not index.is_file():
            self.execute("index", [plan["engines"]["ink_closeup"]["path"], "--build-index", mesh,
                                   self.review / "stage6_repaired_chart.i32"])
        require(index.stat().st_size > 0, "Missing production chart index")
        for original in (mesh, index, self.review / "stage6_repaired_chart.i32"):
            linked = page / original.name
            if not linked.exists():
                os.link(original, linked)
            require(linked.samefile(original), "Pool and index differ")
        require(self.prod.layout_reads(page, seed=True).samefile(page) and
                self.prod.layout_reads(self.review).samefile(self.review), "Index placement")
        return index

    def catalog(self):
        from global_closeup_components import connected, review_paths
        cfg = read(self.cfg)
        self.fresh(cfg)
        display, library = review_paths(self.atlas, self.args.exe)
        self.store.require_ssd(library, self.volumes, "sample ownership")
        self.store.require_ssd(display, self.volumes, "connected review")
        stats = connected(self.atlas, display, library, self.args.threads)
        proof = sha(display/"connected.json")
        if not self.target.exists():
            self.target.mkdir()
            plan = self.make_plan()
            self.take.save(self.target / "origin.json", dict(parent=str(self.parent_path),
                parent_sha256=sha(self.parent_path), decision_sha256=self.proof["decision_sha256"],
                driver=sha(__file__), catalog=sha(self.args.exe), plan_sha256=sha(self.plan), connected=proof))
        else:
            origin = read(self.target / "origin.json")
            require(sha(self.plan) == origin["plan_sha256"] and sha(self.parent_path) == origin["parent_sha256"]
                    and origin["decision_sha256"] == self.proof["decision_sha256"]
                    and origin["catalog"] == sha(self.args.exe) and origin.get("connected") == proof,
                    "Another sheet owns this take-in")
            plan = read(self.plan)
        require(not self.receipt.exists(), "Catalog already frozen")
        if not self.review.exists():
            self.execute("catalog", [self.args.exe, "catalog", display, self.review, self.args.threads])
        mesh = self.review / "stage6_repaired.vmesh"
        layout = read(self.review / "ribbon_layout.json")
        require(layout["schema"] == "global-closeup-catalog-v1" and layout["mesh_readback"]
                and layout["minimum_chart_fraction"] >= .90 and
                all(layout[k] == self.proof["score"]["mesh"][k] for k in ("vertices", "faces"))
                and layout["charts"] == stats["frames"], "Catalog and connected atlas disagree")
        self.take.check_pins(plan)
        index = self.indices(plan)
        coverage = self.review / "coverage_columns.json"
        if not coverage.exists():
            self.execute("coverage", [self.target / "bin/sheet_layers_blocks/sheet_layers.exe",
                         "--coverage-columns", mesh, self.review])
        columns = read(coverage)
        require(columns["vertices"] == layout["vertices"] and columns["faces"] == layout["faces"]
                and columns["skipped_vertices"] == 0 and columns["du"] == 1 and
                (self.review / columns["columns_file"]).stat().st_size == columns["W"],
                "Renderer disagrees with the catalog")
        records = (mesh.name, index.name, "stage6_repaired_chart.i32", "closeup_context/sheet_index.json",
                   "global_vertex.i32", "global_face.i32", "global_support.u8", "global_original_chart.i32",
                   "global_frames.csv", "ribbon_layout.json", "region_pack.csv", coverage.name, columns["columns_file"])
        bindings = {k: self.prod.identity((self.review / k).stat()) for k in records}
        self.take.save(self.target / "stages/review.json", dict(
            status="complete", finished_utc=now(), layout=str(self.review), ribbon_retained=True,
            minimum_piece_area_in_ribbon=0, requested_minimum_piece_area_in_ribbon=0, tiff=None,
            overview_bake="Unit pitch coverage from the audited global close-up mesh.",
            source_assembly=str(Path(plan["assembly_run"]) / "assembly"), raster_du=None, native_ribbon=layout,
            coverage=dict(file=str(coverage), **{k: columns[k] for k in ("W", "H", "covered_columns", "empty_runs")}),
            global_closeup=str(self.receipt)))
        print("Hashing final catalog", flush=True)
        self.take.save(self.receipt, dict(schema="global-closeup-intake-v1", score=self.proof,
            job_id=self.ident, paths=self.paths, frozen=bindings, mesh_sha256=sha(mesh), index_sha256=sha(index),
            review_sha256=sha(self.target / "stages/review.json"), layout=layout, timestamp=now(),
            display=str(display), connected=proof, frames_sha256=sha(display/"result/frames.csv")))
        print("Ready for private prep", layout, flush=True)

    def verified(self):
        plan = read(self.plan)
        receipt = read(self.receipt)
        require(receipt["job_id"] == self.ident == plan["id"] and plan["sheet"] == self.sheet and
                plan["box"] == self.box and plan["prefix"] == self.prefix and
                receipt["score"]["decision_sha256"] == self.proof["decision_sha256"] and
                self.review.samefile(plan["review_dir"]) and self.target.samefile(plan["exp"]) and
                sha(plan["axis"]) == plan["axis_sha256"] == self.parent["axis_sha256"] and
                sha(plan["job_config"]) == plan["job_config_sha256"] and
                sha(self.target/"stages/review.json") == receipt["review_sha256"], "Wrong generation")
        for name, identity in receipt["frozen"].items():
            path = self.review / name
            if self.prod.identity(path.stat()) == identity:
                continue
            # Production seed_layout emits the small JSON again at registration
            # using os.replace. Require every byte to agree with a fresh projection
            # of the bound chart ledger. All meshes and pagers must be the originals.
            require(name == "closeup_context/sheet_index.json", "Changed catalog " + name)
            ledger = self.review / "region_pack.csv"
            with ledger.open(newline="", encoding="utf-8-sig") as stream:
                rows = [dict(id=int(r["chart"]), region=int(r["protected_region"]), placed=True)
                        for r in csv.DictReader(stream)]
            expected = dict(schema="closeup-chart-regions-v1", source_modified=False,
                            source=str(ledger), charts=rows)
            payload = (json.dumps(expected, separators=(",", ":")) + os.linesep).encode("utf-8")
            require(len(rows) == receipt["layout"]["charts"] and len(payload) == identity[0] and
                    path.read_bytes() == payload, "Unexpected close-up chart metadata")
        self.take.check_pins(plan)
        self.take.require_qualified_assembly(plan)
        return plan

    def measured(self):
        import lead_intake as lead
        from global_closeup_review import check_selection
        prep = read(self.target / "ink_all/annotator_prep.json")
        require(prep["status"] == "complete" and Path(prep["plan"]).resolve().is_relative_to(self.target.resolve()),
                "Missing private renders")
        ledger = read(prep["plan"])
        result = tally(ledger)
        receipt = read(self.receipt)
        display = Path(receipt["display"])
        require(sha(display/"connected.json") == receipt["connected"] and
                sha(display/"result/frames.csv") == receipt["frames_sha256"], "Changed chart placement")
        result["occupancy"] = check_selection(prep, display, ledger)
        require(result["pieces"] == prep["pieces"] and result["lines"] == prep["lines"], "Incomplete plan")
        names = lead.intake_line_names(ledger, self.prefix, read(self.cfg), self.box)
        print("Rendered strip counts", result, "eligible lines", len(names), flush=True)
        return result, names

    def pack_review(self):
        """Reflow the actual rendered masks before the first publication."""
        from global_closeup_compact import compact, check_regions, verify_plan
        path = self.target / "ink_all/annotator_prep.json"
        prep = read(path)
        raw = Path(prep.get("native_plan", prep["plan"]))
        dest = path.parent / "connected_review"
        self.measured()
        require(raw.resolve(strict=True).is_relative_to(path.parent.resolve()), "Nonlocal plan")
        receipt = read(self.receipt)
        if not dest.exists():
            compact(raw, dest, width=65536, check_reader=True, include_tray=True, display=Path(receipt["display"]))
        plan = dest / "ledger.json"
        packed = read(plan)
        result, boxes, members, _ = verify_plan(read(raw), packed)
        result.update(check_regions(packed, boxes, members, dest))
        require(prep.get("renderer") == "global_closeup_layers" and
                prep.get("reader_sha256") == sha(plan) and
                prep.get("mask_audit", {}).get("main") == packed["main_pieces"] and
                prep["layers_sha256"] == sha(Path(prep["layers_report"])),
                "Reader layout does not match the measured Global masks")
        require(packed.get("connected_charts") == receipt["connected"] and not result["split_main_pieces"] and
                read(dest / "summary.json") == dict(result, source=sha(raw), plan=sha(plan),
                                                     map=sha(dest / "lines.csv")),
                "Incomplete or changed review lines")
        from global_closeup_review import publish_selection
        selected = publish_selection(path.parent, Path(receipt["display"]), plan, dict(prep, native_plan=str(raw)))
        self.take.save(path, selected)

    def publish_group(self):
        import lead_intake as lead
        from workspace_lock import write_text_durable
        require(lead.ANNOTATE.samefile(self.cfg), "Unexpected annotator config")
        with lead.WsLock():
            cfg = read(self.cfg)
            self.fresh(cfg)
            require(self.old in cfg["sheets"], "Source was replaced during check")
            baseline = self.target / "before_publication"
            if not baseline.exists():
                baseline.mkdir()
                shutil.copy2(self.cfg, baseline / "config.json")
                shutil.copy2(self.ws, baseline / "workspace.json")
            groups = cfg.setdefault("scroll_groups", [])
            if self.group not in groups:
                require(not any(self.box in g.get("boxes", []) or self.prefix in g.get("region_prefixes", [])
                                for g in groups), "Conflicting group")
                groups.append(self.group)
                write_text_durable(self.cfg, json.dumps(cfg, indent=1, ensure_ascii=False) + "\n", keep_prev=True)

    def submit(self, stage):
        plan = self.verified()
        previous = [j for j in plan["jobs"] if j["stage"] == stage]
        if previous and self.args.attempt == 1:
            print("Already submitted", previous[-1])
            return
        if stage == "prep":
            self.fresh(read(self.cfg))
        if stage == "intake":
            if self.args.attempt == 1:
                self.pack_review()
            result, names = self.measured()
            self.take.save(self.target / "published_plan.json", dict(eligible=names, measured=result))
            if self.args.attempt == 1:
                self.publish_group()
            else:
                require((self.target / "before_publication/config.json").exists(), "Missing first publication")
                for sheet in read(self.cfg)["sheets"]:
                    if sheet["prefix"] == self.prefix:
                        require(sheet["sheet"] == self.sheet and sheet["box"] == self.box and
                                self.target.samefile(sheet["closeup"]["job_dir"]), "Refuse replacement")
        prior = {"intake": "prep", "audit": "intake"}.get(stage)
        after = [next(j["id"] for j in reversed(plan["jobs"]) if j["stage"] == prior)] if prior else []
        attempt = self.args.attempt
        if attempt > 1:
            require(previous and attempt > max(j.get("attempt", 1) for j in previous), "Bad attempt number")
        job = self.take.post_stage(plan, self.plan, stage, plan["owner"], after, attempt if attempt > 1 else None)
        plan["jobs"].append(dict(stage=stage, id=job, after=after, submitted_utc=now(), attempt=attempt))
        self.take.save(self.plan, plan)
        print("Queued", stage, job, "after", after, flush=True)

    def inspect(self):
        import lead_intake as lead
        self.verified()
        stats, names = self.measured()
        cfg, workspace = read(self.cfg), read(self.ws)
        base = self.target / "before_publication"
        old_cfg, old_ws = read(base / "config.json"), read(base / "workspace.json")
        original, = [s for s in old_cfg["sheets"] if s["sheet"] == self.old["sheet"]]
        before = [row for row in old_ws["regions"] if row.get("sheet") == original["sheet"]]
        active = {row["name"]: row for row in workspace["regions"]}
        current, = [s for s in cfg["sheets"] if s["sheet"] == original["sheet"]]
        parent = check_parent(original, current, before, active, self.ws.parent)
        sheet, = [s for s in cfg["sheets"] if s["sheet"] == self.sheet]
        require(sheet["prefix"] == self.prefix and sheet["box"] == self.box and
                self.group in cfg["scroll_groups"] and self.group in workspace["scroll_groups"],
                "Missing separate sheet group")
        require(len(set(names)) == len(names) and all(active[n]["sheet"] == self.sheet for n in names)
                and lead.lines_built(names, self.ws.parent), "Missing new lines")
        self.store.check_sheet(self.rt, cfg, sheet, sheet["closeup"])
        require(self.prod.layout_reads(self.review / "closeup_context", seed=True).samefile(sheet["closeup"]["layout"])
                and self.prod.layout_reads(self.review).samefile(sheet["closeup"]["pool"][0])
                and sheet["closeup"]["model"]["sha256"] == original["closeup"]["model"]["sha256"],
                "Incorrect installed geometry or model")
        out = dict(original=original["sheet"], **parent, sheet=self.sheet,
                   new_lines=len(names), group=self.group, strip_plan=stats, model=sheet["closeup"]["model"],
                   chart_metadata_sha256=sha(self.review / "closeup_context/sheet_index.json"),
                   first=names[0], last=names[-1], verified_utc=now())
        self.take.save(self.target / "publication_check.json", out)
        print(json.dumps(out, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "catalog", "prep", "measure", "intake", "audit", "inspect"))
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--exe", type=Path, help="Defaults to the global_closeup record")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--threads", type=int, choices=range(1, 65), default=12)
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args()
    from global_closeup_record import publication_campaign, resolve
    args.exe, profile = resolve(args.exe)
    args.campaign = publication_campaign(args.campaign, profile)
    run = Intake(args)
    if args.stage == "check":
        print("Resolved paths", run.paths, flush=True)
    elif args.stage == "catalog":
        run.catalog()
    elif args.stage == "measure":
        run.verified()
        run.measured()
    elif args.stage == "inspect":
        run.inspect()
    else:
        run.submit(args.stage)


if __name__ == "__main__":
    main()
