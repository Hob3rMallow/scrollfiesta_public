"""Run the global close-up engine on one frozen generated sheet, including ownership and scoring."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

from global_closeup import ROOT, engine_record, read, require, save, sha, storage, twin_digest, twin_matches, verify

TOOLS=Path(__file__).resolve().parent
BASE=TOOLS/"global_closeup.py"
SEARCH=TOOLS/"global_closeup_refine.py"
BOUNDARY=TOOLS/"global_closeup_stitch.py"
CORNER=TOOLS/"global_closeup_corner_guard.py"
CHART_JOINT=TOOLS/"global_closeup_chart_joints.py"


def retains_source(score,source_faces,source_pixels):
    cuts=score.get("cuts",{})
    return (score["mesh"]["original_faces"]==source_faces and score["export"]["original_pixels"]==source_pixels
            and not cuts.get("faces_removed",0) and not cuts.get("pixels_removed",0))


def recovery_scan(parent, branch, survey, digest, radius, small_pieces=False):
    """Revalidate saved measurements and the exact scan mode used to make them."""
    from global_closeup_extend import checked_supplement
    receipt=read(survey/"rescan.json")
    cmd=receipt["cmd"]
    operation="rescan-small" if small_pieces else "rescan-island-corners"
    require(bool(receipt.get("small_pieces"))==small_pieces and len(cmd)==9 and receipt["binary"]==digest and
            receipt["corners"] and receipt["islands"] and
            receipt["radius"]==radius==float(cmd[8]) and 4<=radius<=32 and cmd[1]==operation and
            Path(cmd[4]).samefile(survey),"Different recovery scan mode, executable or search radius")
    inputs=read(survey/"inputs.json")
    require(all(Path(cmd[i]).samefile(inputs[k]) for i,k in
                ((2,"source"),(3,"prior"),(5,"colours"),(6,"raw"))),"Different recovery scan inputs")
    return checked_supplement(parent,branch,survey)


def select_recovery(parent, branch, digest, survey=None, scan_radius=None, trim_seams=False, reroute=False, fit_joints=False,
                    isolate_main=False, refit_whole=False, small_pieces=False, pair_edges=False, groups_first=False, portion_support=False, receiver_fits=False, direct_limit=0, group_minimum=0, rim_proof=None):
    """Check both generations before selecting the campaign for a census."""
    from global_closeup_compare_extensions import credits, validate
    from global_closeup_extend import verify_history
    origin=read(parent/"result.json")
    control=validate(parent)
    job=read(branch/"campaign.json")
    require((survey is None)==(scan_radius is None),"Incomplete recovery scan options")
    supplement=recovery_scan(parent,branch,survey,digest,scan_radius,small_pieces) if survey is not None else None
    require(type(direct_limit) is int and direct_limit>=0 and job.get("direct_limit",0)==direct_limit,
            "Different direct donor limit")
    require(type(group_minimum) is int and 0<=group_minimum<=250000 and
            (not group_minimum or direct_limit) and job.get("group_minimum",0)==group_minimum,
            "Different small-piece search")
    if direct_limit:
        from global_closeup_direct_rims import check_direct
        check_direct(branch/"partition",digest,control,direct_limit,group_minimum)
    require(job.get("terminal_rims")==rim_proof,"Changed terminal search")
    refit_whole=refit_whole or (small_pieces and rim_proof is None) or pair_edges or portion_support or receiver_fits or bool(direct_limit)
    fit_joints=fit_joints or refit_whole
    reroute=reroute or groups_first
    require(bool(job.get("receiver_fits"))==receiver_fits and bool(job.get("portion_support"))==portion_support and
            bool(job.get("groups_first"))==groups_first and bool(job.get("pair_edges"))==pair_edges and
            bool(job.get("small_pieces"))==small_pieces and bool(job.get("refit_whole"))==refit_whole and
            job["islands"] and bool(job.get("trim_seams"))==(trim_seams or fit_joints) and
            bool(job.get("fit_joints"))==fit_joints and bool(job.get("isolate_main"))==isolate_main and
            bool(job.get("reroute"))==reroute==bool(job.get("explore")) and
            job["count_groups"] and job["supplement"]==supplement and
            job["binary"]==digest and Path(job["control"]).samefile(parent) and
            job["old_score"]==sha(control/"score.json") and job["old_result"]==sha(parent/"result.json") and
            job["placement"]==sha(control/"map.bin") and job["seams"]==sha(control/"joints.bin"),
            "Recovery belongs to another generation")
    if (branch/"unchanged.json").exists():
        status=read(branch/"unchanged.json")
        require(not (branch/"result.json").exists() and status["parent"]==job["old_result"] and
                status["evidence"] in ("partition/no_landings.json","partition/assembly/score.json") and
                sha(branch/status["evidence"])==status["sha256"],"Incomplete search fallback")
        evidence=read(branch/status["evidence"])
        if status["evidence"]=="partition/no_landings.json":
            require(evidence["attachments"]==0 and not (branch/"partition/landings.bin").exists(),
                    "Conflicting selection after empty search")
        else:
            require(not evidence["cuts"]["rollback_required"] and
                    evidence["retention"]["credited_pixels"]==origin["score"]["retention"]["credited_pixels"],
                    "Unverified unchanged credit")
        return parent,status["reason"]
    candidate=read(branch/"result.json")
    trial=validate(branch)
    if rim_proof is not None:
        from global_closeup_final_rims import check_install
        check_install(control,branch,rim_proof)
    require(trial.samefile(branch/"partition/assembly") and origin["sheet"]==candidate["sheet"] and
            origin["input_hash"]==candidate["input_hash"] and candidate["score"]==read(trial/"score.json") and
            read(branch/"history_check.json")==verify_history(control,trial,survey,True),
            "Recovery changed its source, score or placement history")
    if reroute:
        from global_closeup_branches import branch_history
        from global_closeup_metrics import MAP
        import numpy as np
        ledger=read(branch/"history_check.json")["counted_groups"]
        branch_history(trial.parent,np.fromfile(trial/"map.bin",MAP),ledger)
    if trim_seams or fit_joints:
        from global_closeup_seam_cuts import verify_campaign_trims
        verified=verify_campaign_trims(control,trial)
        require(bool(verified.get("portions"))==portion_support,"Inconsistent portion support ledger")
        if (branch/"seam_cuts.json").exists():
            require(read(branch/"seam_cuts.json")==verified,"Changed seam obstruction history")
    before,after=credits(control),credits(trial)
    require(not (before-after) and sum(after.values())>sum(before.values()),"Unverified recovery gain")
    return branch,"verified increase"


def recovery_sequence(parent,passes,advance,small_last=False,replay_last=False,all_joins=False,schedule_each=False):
    """Continue only on audited gains. Every pass inherits its actual input depths."""
    require(1<=passes<=6,"Choose one to six recovery passes")
    require(sum(map(bool,(replay_last,all_joins,schedule_each)))<=1,"Choose one scheduling method")
    require(not replay_last or passes>=2,"Replaying a recovery needs at least two passes")
    current=parent
    steps=[]
    result=read(current/"result.json")
    reason="no eligible cut partition"
    stalled=False
    for number in range(1,passes+1):
        original=result["score"]["retention"]
        if not original["remaining_original_tray_pixels"]:
            reason="complete recovery"
            break
        if not result.get("source_readback"):
            break
        before=sha(current/"result.json")
        # Spend at most one remaining search on tiny donors, even on
        # early convergence. They may use the receiver's last round.
        finish=(small_last or replay_last or all_joins) and (stalled or number==passes)
        replay=schedule_each or (finish and (all_joins or (replay_last and current!=parent)))
        if replay:
            options=dict(rebuild=True)
            if small_last:
                options["include_small"]=finish
            branch,selected,reason,scan=advance(number,current,**options)
        elif small_last:
            branch,selected,reason,scan=advance(number,current,include_small=finish)
        else:
            branch,selected,reason,scan=advance(number,current)
        require(sha(current/"result.json")==before and selected in (current,branch) and branch!=current,
                "Changed prior assembly or unexpected recovery destination")
        result=read(selected/"result.json")
        score=result["score"]["retention"]
        gain=score["credited_pixels"]-original["credited_pixels"]
        require(gain==original["remaining_original_tray_pixels"]-score["remaining_original_tray_pixels"] and
                score["remaining_original_tray_pixels"]>=0 and (gain>0 if selected==branch else gain==0),
                "Inconsistent original-pixel ledger")
        steps.append(dict(number=number,branch=str(branch),prior=before,result=sha(selected/"result.json"),
                          additional_credit=gain,scan_sha256=scan,reason=reason))
        if small_last:
            steps[-1]["small_pieces"]=finish
        if replay_last or all_joins or schedule_each:
            steps[-1]["reordered"]=replay
        if selected==current:
            if not finish and (small_last or all_joins or (replay_last and current!=parent)):
                stalled=True
                continue
            break
        current=selected
        if not score["remaining_original_tray_pixels"]:
            reason="complete recovery"
            break
        if finish:
            break
    return current,reason,steps


def combine_mains(current, root, advance, repeat):
    """Each new pass uses the audited union, including its real depth and occupied edges."""
    passes=[]
    for step in range(1,7 if repeat else 2):
        folder=root/("large_joins" if step==1 else f"large_joins_{step}")
        before=sha(current/"result.json")
        selected,note=advance(current,folder)
        require(sha(current/"result.json")==before and type(note["joined"]) is int and note["joined"]>=0
                and selected==(folder if note["joined"] else current),"Invalid whole-sheet transition")
        passes.append(dict(note,number=step,parent=before,result=sha(selected/"result.json")))
        if not note["joined"]:
            break
        current=selected
    if not repeat:
        return current,note
    return current,dict(joined=sum(p["joined"] for p in passes),passes=passes,
                        stop="no eligible joins" if not passes[-1]["joined"] else "six passes")


def finish_recovery(parent,exe,threads,scan_radius=None,trim_seams=False,reroute=False,fit_joints=False,
                    passes=1,prepare=None,isolate_main=False,refit_whole=False,small_pieces=False,small_last=False,
                    replay_last=False,all_joins=False,pair_edges=False,groups_first=False,portion_support=False,
                    receiver_fits=False,schedule_each=False,direct_limit=0,group_minimum=0,two_sided_limit=0,join_large=False,
                    converge=False,preserve_joins=False):
    """Check each generation before trying another fit. Census only the final winner."""
    from global_closeup_extend import extend
    require(not preserve_joins or (join_large and converge),
            "Preserved joins need the complete large-sheet search")
    decision=read(parent/"result.json")
    digest=sha(exe)

    refit_whole=refit_whole or pair_edges or portion_support or receiver_fits or bool(direct_limit)
    reroute=reroute or groups_first
    require(not small_last or (refit_whole and not small_pieces), "Choose only one small piece schedule")
    prepared=parent
    replays={}
    def advance(number,current,include_small=small_pieces,rebuild=False):
        nonlocal prepared
        require(sha(exe)==digest,"Changed recovery binary")
        suffix="" if number==1 else "_"+str(number)
        branch=parent/("recovery"+suffix)
        if current!=prepared:
            prepare(number,Path(read(current/"result.json")["atlas"]).parent)
            prepared=current
        nominated=current
        if rebuild:
            from global_closeup_reschedule import run as schedule, validate_schedule
            replay=parent/("recovery_schedule"+suffix)
            full=all_joins or schedule_each
            seed=nominated if full else parent
            options=dict(all_joins=True) if full else {}
            if not replay.exists() and not branch.exists():
                schedule(seed,nominated,replay,exe,threads,**options)
            else:
                validate_schedule(seed,nominated,replay,exe,**options)
            replays[number]=dict(campaign=str(replay),result=sha(replay/"result.json"),
                                 ledger=sha(replay/"rounds.csv"))
            current=replay
        survey=None
        if scan_radius is not None:
            from global_closeup_rescan import run
            survey=parent/("recovery_scan"+suffix)
            if not survey.exists() and not branch.exists():
                run(current,survey,exe,threads,scan_radius,corners=True,islands=True,small_pieces=include_small)
        if not branch.exists():
            if survey is not None:
                recovery_scan(current,branch,survey,digest,scan_radius,include_small)
            extend(current,branch,exe,threads,survey=survey,islands=True,allow_empty=True,
                   trim_seams=trim_seams,reroute=reroute,fit_joints=fit_joints,isolate_main=isolate_main,
                   refit_whole=refit_whole,small_pieces=include_small,pair_edges=pair_edges,
                   groups_first=groups_first,portion_support=portion_support,receiver_fits=receiver_fits,
                   direct_limit=direct_limit,group_minimum=group_minimum)
        selected,reason=select_recovery(current,branch,digest,survey,scan_radius,trim_seams,reroute,
                                        fit_joints=fit_joints,isolate_main=isolate_main,refit_whole=refit_whole,
                                        small_pieces=include_small,pair_edges=pair_edges,groups_first=groups_first,
                                        portion_support=portion_support,receiver_fits=receiver_fits,
                                        direct_limit=direct_limit,group_minimum=group_minimum)
        # An identical replay cannot win on its own. On a miss keep the
        # previously verified campaign, including its original depth ledger.
        if selected==current:
            selected=nominated
        return branch,selected,reason,sha(survey/"rescan.json") if survey is not None else None

    require(passes==1 or callable(prepare),"Missing continuation stage runner")
    selected,reason,steps=recovery_sequence(parent,passes,advance,small_last,replay_last,all_joins,schedule_each)
    for step in steps:
        if step.get("reordered"):
            step["schedule"]=replays[step["number"]]
    finish_info={}
    picked=read(selected/"result.json")
    if two_sided_limit and picked.get("source_readback") and picked["score"]["retention"]["remaining_original_tray_pixels"]:
        from global_closeup_final_rims import finish
        if selected!=prepared:
            require(callable(prepare),"Need boundary preparation for the terminal stage")
            prepare("terminal",Path(picked["atlas"]).parent)
        require(sha(exe)==digest,"Changed terminal binary")
        work=parent/"rim_search"
        earlier=selected
        selected,reason=finish(earlier,work,parent/"rim_finish",exe,threads,two_sided_limit)
        finish_info["terminal_search"]=dict(parent=str(earlier),search=sha(work/"search.json"),
                                             limit=two_sided_limit,installed=selected!=earlier,reason=reason)
    if join_large:
        from global_closeup_main_join import finish_larger
        def combine(current,folder):
            require(sha(exe)==digest,"Changed large-sheet join binary")
            return finish_larger(current,folder,exe,threads,all_mains=converge)
        selected,note=combine_mains(selected,parent,combine,converge)
        finish_info["large_joins"]=note
        if note["joined"]:
            reason+=f", merged {note['joined']} pairs of qualifying sheets"
        if preserve_joins:
            # Work from the audited winner. Only disjoint contacts below
            # depth six can advance. Never reopen a previously used edge.
            require(sha(exe)==digest,"Changed preservation binary")
            selected,note=finish_larger(selected,parent/"preserved_joins",exe,threads,preserved=True)
            finish_info["preserved_joins"]=note
            if note["joined"]:
                reason+=f", attached {note['joined']} intact groups"
    winner,atlas,census=verify_winner(selected,exe,digest,threads)
    score=winner["score"]["retention"]
    gain=score["credited_pixels"]-decision["score"]["retention"]["credited_pixels"]
    if converge:
        from global_closeup_compact import plan_atlas
        from global_closeup_readback import check_campaign
        finish_info["readback"]=check_campaign(selected)
        finish_info["review"]=plan_atlas(atlas,parent/"review",exe,threads)
    save(parent/"recovery.json",dict(selected_campaign=str(selected),atlas=str(atlas),reason=reason,
            result_sha256=sha(selected/"result.json"),census_sha256=sha(census/"census.json"),
            additional_credit=gain,retention=score,
            scan_sha256=steps[-1]["scan_sha256"] if steps else None,passes=steps,**finish_info))
    print(f"Selected {selected} with {score['tray_percent']:.6f}% remaining ({gain:,} additional pixels)")


def verify_winner(selected,exe,digest,threads):
    """Independently census the selected geometry for fresh runs and offline replays."""
    winner=read(selected/"result.json")
    atlas=Path(winner["atlas"])
    require(selected in atlas.parents and winner["retains_source"] and winner["validation"] and
            not winner["validation"]["counts"]["out_of_band_faces"] and
            sha(atlas/"validation/audit.json")==winner["validation"]["sha256"] and
            winner["score"]==read(atlas/"score.json"),"Unchecked final atlas")
    require(sha(exe)==digest,"Changed recovery binary")
    census=atlas/"census"
    if not census.exists():
        subprocess.run([sys.executable,"-B",str(BOUNDARY),"census","--out",str(atlas.parent),
                        "--trial",atlas.name,"--exe",str(exe),"--threads",str(threads)],cwd=ROOT,check=True)
    receipt=read(census/"run.json")
    require(not receipt["rc"] and receipt["sha256"]==digest==sha(exe) and
            receipt["inputs"]==sha(atlas.parent/"source.json") and
            read(census/"census.json")["charts"]==read(Path(winner["source"])/"inputs.json")["charts"],
            "Wrong census generation")
    bindings=receipt["export_bindings"]
    required={"score.json","joints.bin","map.bin","result/global_surface.vmesh","validation/audit.json"}
    require(all(atlas.name+"/"+name in bindings for name in required) and
            all(storage.identity((atlas.parent/path).stat())==sig for path,sig in bindings.items()),
            "Changed atlas after census")
    return winner,atlas,census


class Campaign:
    def __init__(self,options):
        self.args=options
        self.root=options.out.resolve()
        self.exe=options.exe.resolve(strict=True)
        self.checkpoint=self.root/"campaign.json"
        self.digest=sha(self.exe)
        self.started=time.time()
        source=options.source or options.job_dir or options.rims
        if source:
            source=source.resolve(strict=True)
        verify(dict(source=source) if source else {},self.root)
        registry=engine_record("asm_ribbon")
        require("afgw8b" in registry["engine"] and registry["chart_min_area_within10_fraction"]>=.90 and
                sha(ROOT/registry["path"])==registry["sha256"] and twin_matches(registry),
                "Check the assembly pins")
        contract=dict(schema="global-closeup-mode-v1",binary=str(self.exe),sha256=self.digest,
                      job_dir=str(source) if options.job_dir else None,sheet=options.sheet,
                      source=str(source) if options.source else None,step=options.step,halo=options.halo,
                      neighbours=options.neighbours,radius=options.radius,min_links=options.min_links,
                      chains=options.chains,rims=str(source) if options.rims else None,
                      control=str(options.control.resolve(strict=True)) if options.control else None,
                      workstation=registry["sha256"],worker=twin_digest(registry),max_rounds=6)
        if getattr(options,"joint_piece",None) is not None:
            contract["joint_piece"]=options.joint_piece
            contract["joint_fit_sha256"]=sha(CHART_JOINT)
            contract["joint_transfer_sha256"]=sha(TOOLS/"global_closeup_chart_partition.py")
            if getattr(options,"joint_solver",None):
                contract["joint_solver"]=dict(binary=sha(options.joint_solver),
                    planner=sha(TOOLS/"global_closeup_joint_reserve.py"),
                    graph=sha(TOOLS/"global_closeup_joint_graph.py"))
            if options.joint_proposal:
                proposal=options.joint_proposal.resolve(strict=True)
                contract["joint_proposal"]=dict(path=str(proposal),source=sha(proposal/"source.json"),
                                                ledger=sha(proposal/"ledger.json"))
            if options.joint_evidence:
                folder=options.joint_evidence.resolve(strict=True)
                contract["joint_evidence"]=dict(path=str(folder),receipt=sha(folder/"evidence.json"))
        if getattr(options,"recover",False):
            contract["recover"]=True
            if getattr(options,"join_large",False):
                contract["join_large"]=True
            if getattr(options,"preserve_joins",False):
                contract["preserve_joins"]=True
            if getattr(options,"converge",False):
                contract["converge"]=True
            if getattr(options,"recovery_passes",1)>1:
                contract["recovery_passes"]=options.recovery_passes
            if getattr(options,"recover_scan",False):
                contract["recover_scan"]=True
            if getattr(options,"trim_seams",False):
                contract["trim_seams"]=True
            if getattr(options,"isolate_main",False):
                contract["isolate_main"]=True
            if getattr(options,"replay_last",False):
                contract["replay_last"]=True
            if getattr(options,"schedule_each",False):
                contract["schedule_each"]=True
            if getattr(options,"all_joins",False):
                contract["all_joins"]=True
            if getattr(options,"small_last",False):
                contract["small_last"]=True
            if getattr(options,"small_pieces",False):
                contract["small_pieces"]=True
            if getattr(options,"groups_first",False):
                contract["groups_first"]=True
            if getattr(options,"two_sided_limit",0):
                contract["two_sided_limit"]=options.two_sided_limit
            if getattr(options,"group_minimum",0):
                contract["group_minimum"]=options.group_minimum
            if getattr(options,"direct_limit",0):
                contract["direct_limit"]=options.direct_limit
            if getattr(options,"receiver_fits",False):
                contract["receiver_fits"]=True
            if getattr(options,"portion_support",False):
                contract["portion_support"]=True
            if getattr(options,"pair_edges",False):
                contract["pair_edges"]=True
            if getattr(options,"refit_whole",False):
                contract["refit_whole"]=True
            if getattr(options,"fit_joints",False):
                contract["fit_joints"]=True
            if getattr(options,"reroute",False):
                contract["reroute"]=True
        if options.source:
            contract["checkpoint_sha256"]=sha(source/"inputs.json")
        if options.trim_main:
            contract["trim_main"]=True
        if options.rescore:
            contract["rescore"]=True
        if options.pack:
            contract["pack"]=True
        if options.repartition:
            contract["repartition"]=True
        if options.keep_faces:
            contract["keep_faces"]=True
        if getattr(options,"contour_poses",False):
            contract["contour_poses"]=True
        if options.exact_pack:
            contract["exact_pack"]=True
        if options.orient:
            contract["orient"]=True
        if options.stagger:
            contract["stagger"]=True
        if options.trace:
            contract["trace"]=options.trace
        if options.balance:
            contract["balance"]=True
        if options.rims:
            contract["checkpoint_sha256"]=sha(source/"source.json")
            contract["control_sha256"]=sha(options.control/"score.json")
        if options.replay_trial:
            trial=options.replay_trial.resolve(strict=True)
            receipt=read(trial/"stitch.json")
            branch=read(trial.parent/"source.json")
            require(receipt["rc"]==0 and receipt["sha256"]==self.digest and
                    receipt["inputs"]==sha(trial.parent/"source.json") and
                    Path(branch["cut"]["prior"]).samefile(source),"Incompatible trial or contact set")
            stage=trial/("score.json" if (trial/"score.json").exists() else "provisional.json")
            report=read(stage)
            approved=report["cuts"] if "cuts" in report else report
            require(approved["promoted"]>0 and approved["rollback_required"]>0 and
                    sha(trial/"approved.i32")==approved["approved_sha256"],"Need a measured subset pending replay")
            contract["replay_trial"]=dict(folder=str(trial),receipt=sha(trial/"stitch.json"),score=sha(stage),
                                          approved=approved["approved_sha256"],count=approved["promoted"])
        if self.checkpoint.is_file():
            self.plan=read(self.checkpoint)
            require(self.plan["contract"]==contract,"Use identical options and pinned binary to resume")
        else:
            self.root.mkdir(parents=True,exist_ok=False)
            self.plan=dict(contract=contract,stages={},started=self.started)
            self.record()

    def record(self):
        save(self.checkpoint,self.plan)

    def step(self,label,script,stage,where,products,*extra,threads=None):
        cmd=[sys.executable,"-B",str(script),stage,"--out",str(where),"--exe",str(self.exe),
             "--threads",str(threads or self.args.threads),*map(str,extra)]
        prior=self.plan["stages"].get(label)
        if prior:
            require(prior["command"]==cmd,"Stage changed "+label)
            for name,sig in prior["bindings"].items():
                require(storage.identity((where/name).stat())==sig,"Changed checkpoint "+name)
            return
        require(sha(self.exe)==self.digest,"Changed binary")
        verify({},where)
        print(f"[{label}] {where}",flush=True)
        start=time.time()
        result=subprocess.run(cmd,cwd=ROOT)
        require(result.returncode==0,f"Incomplete stage {label}, see {where}")
        record=dict(command=cmd,start=start,seconds=time.time()-start,script_sha256=sha(script),
                    bindings={k:storage.identity((where/k).stat()) for k in products})
        self.plan["stages"][label]=record
        self.record()

    def finish_section(self,where,tool):
        prefix=where.name+"."
        self.step(prefix+"publish",tool,"publish",where,["result/summary.json","result/global_surface.vmesh"])
        products=["score/score.json","qualifying_faces.u8"]
        if where==self.root/"joint_sections":
            products+=["joint_connectivity.json","joint_components.i32"]
        self.step(prefix+"measure",tool,"measure",where,products)

    def joint_evidence(self,source):
        if self.args.joint_evidence:
            return self.args.joint_evidence.resolve(strict=True)
        where=self.root/"joint_evidence"
        self.step("joint.evidence",CHART_JOINT,"evidence",where,
                  ["evidence.json","contacts.bin","start/origin.json","start/seed_surface.vmesh",
                   "start/seed_surface_chart.i32","start/seed_surface_attr.u8"],
                  "--source",source,"--piece",self.args.joint_piece,threads=min(16,self.args.threads))
        return where

    def joint_sections(self,source):
        evidence=self.joint_evidence(source)
        flags=["--source",source,"--piece",self.args.joint_piece]
        threads=min(16,self.args.threads)
        if self.args.joint_proposal:
            proposal=self.args.joint_proposal.resolve(strict=True)
        else:
            proposal=self.root/"joint_proposal"
            self.step("joint.propose",CHART_JOINT,"propose",proposal,
                      ["source.json","complete.json","ledger.json","summary.json"],
                      *flags,"--evidence",evidence,threads=threads)
        joint=self.root/"joint"
        products=["active/sections.bin","active/placements.csv","active/parts.i32"]
        audit_args=[]
        audit_products=[]
        if self.args.joint_solver:
            audit_args=["--solver",self.args.joint_solver.resolve(strict=True)]
            audit_products=["intersections.json","intersections.bin"]
        self.step("joint.refit",CHART_JOINT,"refit",joint,
                  products+["verified.json","plan.json","joint_connectivity.json","result/global_surface.vmesh"]+audit_products,
                  *flags,"--evidence",evidence,"--proposal",proposal,*audit_args,threads=threads)
        if self.args.through=="joint":
            return None
        dest=self.root/"joint_sections"
        self.step("joint.transfer",CHART_JOINT,"transfer",dest,products+["inputs.json"],
                  *flags,"--joint",joint,threads=threads)
        self.finish_section(dest,SEARCH)
        from global_closeup_score import joint_impact
        impact=joint_impact(source,dest)
        save(dest/"score/joint_impact.json",impact)
        print(f"Change in undersized connected area {impact['change']:+,} px across the sheet, "
              f"{impact['donor_change']:+,} px in donor sections",flush=True)
        return dest

    def assemble(self):
        args=self.args
        if args.source:
            return args.source.resolve(strict=True)
        flags=(["--job-dir",args.job_dir.resolve(strict=True)] if args.job_dir else ["--sheet",args.sheet])
        flags+=["--step",args.step,"--halo",args.halo]
        seed,context,rim,restored,mended,parts=(self.root/name for name in
                                               ("fit","context","refit","restore","condition","transfer"))
        self.step("fit",BASE,"fit",seed,["inputs.json","proposals.bin"],*flags)
        self.step("resolve",BASE,"resolve",seed,["refits.bin","joins.csv"])
        self.step("grow",BASE,"grow",seed,["growth.bin","placements.csv"])
        self.finish_section(seed,BASE)
        self.step("registered",BASE,"context",context,["support.bin","support.idx"],*flags)
        self.step("refit",SEARCH,"refine",rim,["inputs.json","growth.bin","placements.csv"],
                  "--source",seed,"--all-parts")
        self.finish_section(rim,SEARCH)
        for stage,source,out in (("restore",rim,restored),("mend",restored,mended)):
            self.step(stage,SEARCH,stage,out,["active/sections.bin","active/placements.csv","active/parts.i32"],
                      "--source",source,"--context",context)
            self.finish_section(out,SEARCH)
        self.step("cutscan",SEARCH,"cutscan",parts,["cuts.i32","cuts.csv"],"--source",mended,
                  "--context",context,"--all-parts")
        self.step("transfer",SEARCH,"split",parts,["active/sections.bin","active/placements.csv","active/parts.i32"])
        self.finish_section(parts,SEARCH)
        return parts

    def check_source(self,source):
        from global_closeup_fitted import SCHEMA
        info=read(source/"inputs.json")
        require(info["schema"] in ("global-closeup-input-v1",SCHEMA),"Incompatible input")
        fitted=info["schema"]==SCHEMA
        if fitted:
            require(self.args.keep_faces and not self.args.balance and not self.args.trace and
                    info["pins"]==[self.plan["contract"][k] for k in ("workstation","worker")],
                    "Fit needs the pinned engines, unchanged grid and --keep-faces")
        summary=read(source/"result/summary.json")
        require(summary["remaining_conflicts"]==0 and summary["mesh_readback"],"Unchecked input")
        active="placements.csv" if fitted else "sections.bin"
        verify(dict(info["physical"],active=source/"active"/active,score=source/"score/score.json"),self.root)
        for name,sig in info["bindings"].items():
            require(storage.identity(Path(info["physical"][name]).stat())==sig,"Changed source "+name)
        for name in (info["hashes"] if fitted else ("strip","mask_blocks","index","axis","plan")):
            require(sha(info["physical"][name])==info["hashes"][name],"Changed "+name)
        for name in ("regions.i32","strips.i32"):
            require(sha(source/name)==info["derived"][name],"Changed "+name)
        params=read(info["physical"]["strip"])["params"]
        require(params["kibble_area_vox2"]==250000 and params["merge_gap_vox"]==16 and
                params["du"]==params["dv"]==1,"This engine requires the 250k unit-pixel policy")
        print(f"Using {info['sheet']} with {info['charts']:,} charts",flush=True)
        return info

    def boundary(self,stage,folder,products,*flags,threads=None):
        self.step(folder.name+"."+stage,BOUNDARY,stage,folder,products,*flags,threads=threads)

    def prepare_recovery(self,number,folder):
        # Each extension writes a folder called partition. Use the pass
        # number to keep stage receipts distinct across retries and resumes.
        for stage,files in (("bridge",["proposals.bin","proposals.csv"]),
                            ("diagnose",["diagnostic.bin","collision.csv"]),
                            ("survey",["wide.csv"])):
            self.step(f"recovery.{number}.{stage}",BOUNDARY,stage,folder,[*files,stage+".json"])

    def trial(self,folder):
        self.boundary("ledger",folder,["claims.csv","availability.csv"])
        self.boundary("bridge",folder,["proposals.bin","proposals.csv"])
        checks=["assembly/map.bin","assembly/joints.bin","assembly/plan.json"]
        if getattr(self.args,"converge",False):
            self.boundary("stitch",folder,checks+["assembly/promotions.csv"],"--promotions")
        else:
            self.boundary("stitch",folder,checks)
        return folder/"assembly"

    def export(self,folder):
        self.boundary("atlas",folder,["assembly/score.json","assembly/result/global_surface.vmesh",
                                       "assembly/result/summary.json","assembly/result/coverage.json",
                                       "assembly/result/global_surface_frame.i32",
                                       "assembly/result/global_surface_component.i32"])
        return read(folder/"assembly/score.json")

    def uncut_fallback(self,rims):
        # Never append products to a user's read-only control. A comparison
        # may have supplied a clipped atlas even in keep-faces mode.
        folder=self.root/"uncut"
        self.boundary("fork",folder,["fork.json","source.json","components.bin","halfedges.bin",
                      "face_component.i32","matches.bin","profiles.bin","claims.csv","tray.bin"],
                      "--prior",rims)
        self.boundary("bridge",folder,["proposals.bin","proposals.csv"])
        self.boundary("stitch",folder,["assembly/map.bin","assembly/joints.bin","assembly/plan.json"])
        return folder/"assembly",self.export(folder)

    def intact_partition(self,rims,control):
        # A sheet can have no useful cuts and still have free contacts
        # between whole islands. Give it the same ownership and readback
        # guarantees as a split winner so it can enter the next search.
        folder=self.root/"intact"
        self.boundary("clip",folder,["source.json","excluded.i32","partition.json","clips.csv",
                      "matches.bin","profiles.bin","face_component.i32","split_corners.u32","split_diagonals.i32"],
                      "--prior",rims,"--chains","--keep-faces","--intact")
        require(not read(folder/"partition.json")["cuts"] and not (folder/"split_corners.u32").stat().st_size,
                "Unexpected cuts on the intact partition")
        trial=self.trial(folder)
        score=self.export(folder)
        require(score["retention"]==control["retention"] and score["export"]==control["export"],
                "Intact replay changed coverage")
        from global_closeup_readback import verify_intact
        verify_intact(rims/"assembly",trial)
        return trial,score

    def final_audit(self,winner,score):
        folder=winner/"validation"
        label="independent."+winner.parent.name+"."+winner.name
        if self.root in winner.parents:
            self.step(label,BOUNDARY,"audit",winner.parent,
                      [winner.name+"/validation/"+k for k in ("run.json","audit.json","conflicts.csv")],
                      "--trial",winner.name)
        else:
            # A comparison that made no improvement must not add any files
            # to the read-only control campaign.
            if not (folder/"audit.json").exists():
                return None
        status=read(folder/"audit.json")
        receipt=read(folder/"run.json")
        require(receipt["rc"]==0 and status["faces"]==score["mesh"]["faces"] and
                status["vertices"]==score["mesh"]["vertices"] and status["remaining_conflicts"]==0 and
                status["incident"]==0,"Rejected independent physical audit")
        return dict(path=str(folder/"audit.json"),sha256=sha(folder/"audit.json"),counts=status,
                    auditor=receipt["sha256"])

    def run(self):
        if self.args.rims:
            rims=self.args.rims.resolve(strict=True)
            source=Path(read(rims/"source.json")["parent"])
        else:
            source=self.assemble()
        meta=self.check_source(source)
        if self.args.balance:
            extra=meta["refinement"].get("context")
            require(extra,"Supply a sheet with a registered context for --balance")
            adjusted=self.root/"balanced"
            self.step("balance",SEARCH,"balance",adjusted,["active/sections.bin","active/parts.i32",
                      "active/placements.csv","balance.csv"],"--source",source,"--context",extra,
                      threads=min(self.args.threads,16))
            self.finish_section(adjusted,SEARCH)
            source=adjusted
            meta=self.check_source(source)
        if getattr(self.args,"joint_piece",None) is not None:
            source=self.joint_sections(source)
            if source is None:
                return
            meta=self.check_source(source)
        if self.args.trace:
            growth=self.root/"trace"
            self.step("trace",SEARCH,"trace",growth,["trace.json","extensions.csv","active/sections.bin",
                      "active/trace.path","active/placements.csv","active/parts.i32"],"--source",source,
                      "--rings",self.args.trace,threads=min(12,self.args.threads))
            if self.args.through=="trace":
                return
            self.finish_section(growth,SEARCH)
            source=growth
            meta=self.check_source(source)
        if self.args.through=="sections":
            return
        return self.solve_boundaries(source,meta)

    def solve_boundaries(self,source,meta,prefix=""):
        if self.args.rims:
            reference=self.args.control.resolve(strict=True)
            control=read(reference/"score.json")
            generation=read(reference.parent/"source.json")
            previous=Path(generation["cut"]["prior"]) if generation.get("cut") else reference.parent
            require(previous.samefile(rims) and generation["input_hash"]==sha(source/"inputs.json") and
                    control["mesh"]["mesh_readback"] and not control["mesh"]["remaining_conflicts"] and
                    control.get("cuts",{}).get("rollback_required",0)==0,"Incompatible or unchecked control")
            if self.args.rescore:
                prior=rims
                rims=self.root/"rims"
                self.boundary("fork",rims,["fork.json","source.json","components.bin","halfedges.bin",
                              "face_component.i32","matches.bin","profiles.bin","claims.csv","tray.bin"],
                              "--prior",prior)
                self.boundary("bridge",rims,["proposals.bin","proposals.csv"])
        else:
            rims=self.root/(prefix+"rims")
            products=["source.json","components.bin","halfedges.bin","face_component.i32","matches.bin"]
            if self.args.stagger:
                products.append("primary.i32")
            self.boundary("seams",rims,products,"--source",source,"--radius",self.args.radius,
                          "--neighbours",self.args.neighbours,*(["--orient"] if self.args.orient else []),
                          *(["--stagger"] if self.args.stagger else []))
            self.boundary("masks",rims,["tray.bin","tray.json"])
            self.boundary("evidence",rims,["profiles.bin"],threads=min(self.args.threads,6))
            if self.args.orient:
                self.boundary("orient",rims,["orientation.i8","orientation.json","directions.csv"])
            reference=self.trial(rims)
            control=self.export(rims)
        faces=read(source/"result/summary.json")["faces"]
        pixels=read(source/"score/score.json")["export"]["pixels"]
        # A higher credit obtained by deleting faces is a useful comparator
        # but must never displace a complete partition in keep-faces mode.
        eligible=not self.args.keep_faces or retains_source(control,faces,pixels)
        best=control if eligible else None
        winner=reference if eligible else None
        if self.args.through=="rigid":
            if winner is None:
                winner,best=self.uncut_fallback(rims)
            self.final_audit(winner,best)
            return
        if not self.args.rims or self.args.rescore:
            flags=["--contour-poses"] if getattr(self.args,"contour_poses",False) else []
            self.boundary("diagnose",rims,["diagnostic.bin","collision.csv"],*flags)
        if self.args.chains:
            if not self.args.rims or not (rims/"survey.json").exists():
                self.boundary("survey",rims,["wide.csv","survey.json"])
            require(read(rims/"survey.json")["rc"]==0,"Incomplete path survey")
        previous=None
        accepted=None
        if self.args.replay_trial:
            initial=self.plan["contract"]["replay_trial"]
            previous=Path(initial["folder"])
            accepted=initial["count"]
        i=0
        while True:
            i+=1
            branch=self.root/(prefix+"cut_"+str(i))
            flags=["--prior",rims,"--min-links",self.args.min_links]
            if self.args.keep_faces:
                flags.append("--keep-faces")
            if self.args.exact_pack:
                flags.append("--exact-pack")
            if self.args.chains:
                flags.append("--chains")
                if self.args.trim_main:
                    flags.append("--trim-main")
                if self.args.pack:
                    flags.append("--pack")
                if self.args.repartition:
                    flags.append("--repartition")
                if not previous and control.get("cuts") and not self.args.rescore and not self.args.keep_faces:
                    flags.extend(["--keep",reference])
            if previous:
                flags.extend(["--replay",previous])
            products=["source.json","excluded.i32","partition.json","clips.csv",
                      "matches.bin","profiles.bin","face_component.i32"]
            if self.args.keep_faces:
                products.extend(["split_corners.u32","split_diagonals.i32"])
            self.boundary("clip",branch,products,*flags)
            cuts=read(branch/"partition.json")["cuts"]
            if not cuts:
                break
            require(accepted is None or cuts==accepted,"Did not replay the verified subset")
            previous=self.trial(branch)
            # A deleted seam must pay for itself with a real joined component.
            # Shrinking the set of proposed cuts is a rollback, never a seventh grow round.
            proposal=read(previous/"plan.json")
            draft=read(previous/"provisional.json")
            if self.args.through=="candidates":
                save(self.root/"candidates.json",dict(path=str(previous),provisional=True,
                      connected=proposal["connected_credit"],cuts=cuts,promoted=draft["promoted"],
                      rollback_required=draft["rollback_required"]))
                print("Candidate estimate only. Resume through all for an audited atlas.")
                return
            if not draft["promoted"]:
                break
            if draft["rollback_required"]==0:
                if best is not None and proposal["connected_credit"]<=best["retention"]["credited_pixels"]:
                    break
                actual=self.export(branch)
                draft=actual["cuts"]
                if not draft["rollback_required"]:
                    if best is None or actual["retention"]["credited_pixels"]>best["retention"]["credited_pixels"]:
                        best=actual
                        winner=previous
                    break
            accepted=draft["promoted"]
            require(accepted<cuts,"Rollback needs to reduce the cut count")
            if accepted==0:
                break
            print(f"Rolling back {cuts-accepted:,} unrealized cuts",flush=True)
        if winner is None:
            winner,best=self.uncut_fallback(rims)
        if getattr(self.args,"converge",False) and winner==reference and "cuts" not in best:
            winner,best=self.intact_partition(rims,best)
        complete=retains_source(best,faces,pixels)
        require(not self.args.keep_faces or complete,"Incomplete source geometry in keep-faces mode")
        # A split can expose two overlapping faces previously sharing one
        # vertex. Keep the rejected readback and repeat ownership and every
        # later check on a distinct source. Never accept a failed mesh.
        audit=winner/"validation/audit.json"
        retriable=(not prefix and self.args.balance and not self.args.rims and
                   self.args.keep_faces and source==self.root/"balanced" and
                   winner.parent.parent==self.root and winner.parent.name.startswith("cut_")
                   and winner.name=="assembly" and self.args.through=="all")
        label="independent."+winner.parent.name+"."+winner.name
        def failed_corner():
            return (retriable and label not in self.plan["stages"] and
                    audit.is_file() and (audit.parent/"run.json").is_file() and
                    read(audit).get("cross_frame")==1)
        retry=failed_corner()
        if not retry:
            try:
                validation=self.final_audit(winner,best)
            except ValueError as error:
                if not str(error).startswith("Incomplete stage "+label+",") or not failed_corner():
                    raise
                retry=True
        if retry:
            filtered=self.root/"corner_source"
            flags=["--source",source,"--trial",winner]
            self.step("corner_source.prepare",CORNER,"prepare",filtered,
                      ["corner.json","inputs.json","active/sections.bin","active/parts.i32",
                       "active/placements.csv"],*flags,threads=1)
            self.finish_section(filtered,SEARCH)
            self.step("corner_source.certify",CORNER,"certify",filtered,
                      ["corner_verified.json"],*flags,threads=1)
            return self.solve_boundaries(filtered,self.check_source(filtered),"corner_")
        preservation=None
        if self.args.keep_faces and read(winner.parent/"source.json").get("cut",{}).get("keep_faces"):
            from global_closeup_preservation import verify_trial
            preservation=verify_trial(winner)
            save(self.root/"source_readback.json",preservation)
        if self.args.recover and preservation and best["retention"]["remaining_original_tray_pixels"]:
            self.boundary("diagnose",winner.parent,["diagnostic.bin","collision.csv"])
            self.boundary("survey",winner.parent,["wide.csv","survey.json"])
        decision=dict(sheet=meta["sheet"],source=str(source),atlas=str(winner),validation=validation,
                      input_hash=sha(source/"inputs.json"),control=control["retention"],score=best,
                      # Later searches append stages to the same checkpoint. Keep the seed
                      # receipt identical on restart because child campaigns hash it.
                      stage_seconds=sum(x["seconds"] for k,x in self.plan["stages"].items()
                                        if not k.startswith("recovery.")),
                      control_eligible=eligible,retains_source=complete,source_readback=preservation,
                      geometry_only=True)
        save(self.root/"result.json",decision)
        print(f'Checked atlas at {winner} with {best["retention"]["tray_percent"]:.6f}% remaining')
        if self.args.recover:
            require(sha(self.exe)==self.digest,"Changed recovery binary")
            finish_recovery(self.root,self.exe,self.args.threads,
                            self.args.radius if self.args.recover_scan else None,self.args.trim_seams,self.args.reroute,
                            self.args.fit_joints,self.args.recovery_passes,self.prepare_recovery,
                            isolate_main=self.args.isolate_main,refit_whole=self.args.refit_whole,
                            small_pieces=self.args.small_pieces,small_last=self.args.small_last,
                            replay_last=self.args.replay_last,all_joins=self.args.all_joins,pair_edges=self.args.pair_edges,
                            groups_first=self.args.groups_first,portion_support=self.args.portion_support,
                            receiver_fits=self.args.receiver_fits,schedule_each=self.args.schedule_each,
                            direct_limit=self.args.direct_limit,group_minimum=self.args.group_minimum,
                            two_sided_limit=self.args.two_sided_limit,join_large=getattr(self.args,"join_large",False),
                            converge=getattr(self.args,"converge",False),
                            preserve_joins=getattr(self.args,"preserve_joins",False))


def parse_args(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    g=parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--job-dir",type=Path,help="Completed generated output with strip plan and masks")
    g.add_argument("--sheet",help="Registered sheet ID instead of the original job directory")
    g.add_argument("--source",type=Path,help="Resume from a verified depth-tracked section fit")
    g.add_argument("--rims",type=Path,help="Boundary generation with accepted scanner profiles and diagnostics")
    parser.add_argument("--control",type=Path,help="Existing verified trial for --rims")
    parser.add_argument("--replay-trial",type=Path,help="Start with the validated subset of a provisional order search")
    parser.add_argument("--rescore",action="store_true",help="Reuse the uncut profile measurements with a new solver")
    parser.add_argument("--recover",action="store_true",
                        help="Keep every face, refit the winning contours with independent islands, and census the result")
    parser.add_argument("--join-large",action="store_true",
                        help="After recovery, test rigid joins of qualifying sheets and census the verified winner")
    parser.add_argument("--preserve-joins",action="store_true",
                        help="After convergence, attach whole groups while preserving each incoming surface")
    parser.add_argument("--converge",action="store_true",
                        help="Repeat recovery and large joins with inherited depth, then verify the annotator line plan")
    parser.add_argument("--contour-poses",action="store_true",
                        help="Try additional measured orientations before cutting obstructed sheets")
    timing=parser.add_mutually_exclusive_group()
    timing.add_argument("--replay-last",action="store_true",
                        help="Rebuild independent joins from the certified seed before the last recovery pass")
    timing.add_argument("--schedule-each",action="store_true",
                        help="Rebuild all installed seams from their source depths before every recovery pass")
    timing.add_argument("--all-joins",action="store_true",
                        help="Schedule all seams from the source section depths before the final recovery pass")
    parser.add_argument("--recovery-passes",type=int,choices=range(1,7),
                        help="Repeat recovery up to this many times, stopping at zero or the first unchanged score")
    parser.add_argument("--isolate-main",action="store_true",
                        help="Run --recover with separate pages for qualifying anchors sharing space with loose pieces")
    schedule=parser.add_mutually_exclusive_group()
    schedule.add_argument("--small-pieces",action="store_true",
                          help="Measure islands and cuts below 256 pixels. Includes --refit-whole")
    schedule.add_argument("--small-last",action="store_true",
                          help="Try small pieces only at the last pass or after whole refits stall. Includes --refit-whole")
    parser.add_argument("--groups-first",action="store_true",
                        help="Try building qualifying groups before adding to existing sheets. Includes --reroute")
    parser.add_argument("--group-minimum",type=int,default=0,
                        help="With --direct-limit, fit small pairs with this much possible combined area")
    parser.add_argument("--two-sided-limit",type=int,default=0,
                        help="Finish recovery by competing rigid fits with local two-sided adjustments for up to N donors")
    parser.add_argument("--direct-limit",type=int,default=0,
                        help="Retry up to N of the largest uncredited direct donors on physically clear rims per pass")
    parser.add_argument("--receiver-fits",action="store_true",
                        help="Refit blocked pairs against the installed surface. Includes --refit-whole")
    parser.add_argument("--portion-support",action="store_true",
                        help="Test the size limits for short seams on the measured transfer. Includes --refit-whole")
    parser.add_argument("--pair-edges",action="store_true",
                        help="Also try disjoint matches on contested rims. Includes --refit-whole")
    parser.add_argument("--refit-whole",action="store_true",
                        help="Retry whole-piece fits on unused edges. Includes --fit-joints")
    parser.add_argument("--fit-joints",action="store_true",
                        help="Run --trim-seams and fit two measured links simultaneously on missed pairs")
    parser.add_argument("--reroute",action="store_true",
                        help="Run --recover and revisit earlier placements in undersized groups")
    parser.add_argument("--trim-seams",action="store_true",
                        help="Run --recover and keep faces obstructing a proposed seam on the donor page")
    parser.add_argument("--recover-scan",action="store_true",
                        help="Run --recover with fresh CT and probability profiles between disconnected islands")
    parser.add_argument("--chains",action="store_true",help="Include indirect routes through other small pieces")
    parser.add_argument("--trim-main",action="store_true",help="Consider conservative edge cuts on uncredited mains")
    parser.add_argument("--pack",action="store_true",help="Fit donors against whole receiver frames and test longer chains")
    parser.add_argument("--repartition",action="store_true",help="Try independent destinations for disjoint remainders")
    parser.add_argument("--keep-faces",action="store_true",help="Keep every measured triangle when separating placements")
    parser.add_argument("--exact-pack",action="store_true",help="Measure footprints before reserving donors")
    parser.add_argument("--exe",type=Path,help="Defaults to the verified global_closeup record")
    parser.add_argument("--experimental",action="store_true",help="Use an isolated profile for research")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--threads",type=int,choices=range(1,65),default=12)
    parser.add_argument("--step",type=int,choices=range(1,5),default=4)
    parser.add_argument("--halo",type=int,default=8)
    parser.add_argument("--radius",type=float)
    parser.add_argument("--neighbours",type=int,choices=range(1,7))
    parser.add_argument("--min-links",type=int,default=2)
    parser.add_argument("--trace",type=int,choices=range(1,5),help="One scan-checked expansion over N fitted halo rings")
    parser.add_argument("--balance",action="store_true",help="Repair local stretch defects before scanning the rims")
    parser.add_argument("--joint-piece",type=int,help="Jointly refit charts reached from this zero-based source strip piece")
    parser.add_argument("--joint-proposal",type=Path,help="Reuse a verified independent local fit for --joint-piece")
    parser.add_argument("--joint-evidence",type=Path,help="Reuse the same pinned seed and scanner contacts for --joint-piece")
    parser.add_argument("--joint-solver",type=Path,help="Retry torn or disconnected chart fits with global_closeup_reserve")
    parser.add_argument("--orient",action="store_true",help="Reconcile inconsistent section normal conventions")
    parser.add_argument("--stagger",action="store_true",help="Scan alternate contacts along staggered boundaries")
    parser.add_argument("--through",choices=("joint","trace","sections","rigid","candidates","all"),default="all")
    args=parser.parse_args(argv)
    if args.joint_piece is not None:
        require(args.experimental and args.exe and args.joint_piece>=0 and not args.rims and not args.trace,
                "Use --experimental --exe with a nonnegative source piece before tracing or cutting rims")
    else:
        require(not args.joint_proposal and not args.joint_evidence and not args.joint_solver and args.through!="joint",
                "Supply --joint-piece for a chart fit")
    from global_closeup_record import configure
    configure(args)
    require(not args.preserve_joins or (args.converge and args.through=="all" and
            not args.rims and args.joint_piece is None),
            "Use preserved joins only with a full converged campaign without chart transfers")
    if args.radius is None:
        args.radius=24.
    if args.neighbours is None:
        args.neighbours=4
    if args.converge:
        args.join_large=args.receiver_fits=args.reroute=True
        if not args.small_last:
            args.small_pieces=True
        if args.recovery_passes is None:
            args.recovery_passes=6
    require(not args.contour_poses or (not args.rims or args.rescore),
            "Use a fresh survey or --rescore for additional orientations")
    if args.groups_first:
        args.reroute=True
    require(args.direct_limit>=0 and args.two_sided_limit>=0,"Use nonnegative donor limits")
    if args.two_sided_limit or args.join_large:
        args.recover=True
    require(0<=args.group_minimum<=250000 and (not args.group_minimum or args.direct_limit),
            "Choose a direct donor limit and use a group minimum between 1 and 250000, or 0 to disable it")
    if args.small_pieces or args.small_last or args.pair_edges or args.portion_support or args.receiver_fits or args.direct_limit:
        args.refit_whole=True
    if args.refit_whole:
        args.fit_joints=True
    if args.fit_joints:
        args.trim_seams=True
    if args.replay_last:
        require((args.recovery_passes or 0)>=2,"Use --replay-last with at least two recovery passes")
    if args.all_joins or args.schedule_each or args.recover_scan or args.trim_seams or args.reroute or args.isolate_main or args.recovery_passes is not None:
        args.recover=True
    if args.recovery_passes is None:
        args.recovery_passes=1
    if args.recover:
        require(args.through=="all" and not args.rims,"Start recovery from a sheet, job or verified section fit")
        args.chains=args.trim_main=args.pack=args.repartition=args.keep_faces=args.exact_pack=True
        args.orient=args.stagger=True
    require(not args.trim_main or args.chains,"Use --trim-main with --chains")
    require(not args.pack or args.chains,"Use --pack with --chains")
    require(not args.repartition or args.pack,"Use --repartition with --pack")
    require(not args.exact_pack or (args.repartition and args.keep_faces),"Use --exact-pack with --keep-faces and --repartition")
    require(bool(args.rims)==bool(args.control),"Supply --rims and --control together")
    require(not args.replay_trial or (args.rims and not args.rescore and args.through=="all"),
            "Replay a trial on the same frozen boundaries without rescoring")
    require(not args.rescore or args.rims,"Rescoring requires a previous boundary generation")
    require(not args.orient or not args.rims,"Orientation needs a two-sided boundary search from --source")
    require(not args.stagger or not args.rims,"Staggered sampling needs a new boundary search")
    require(not ((args.balance or args.trace) and args.rims) and (args.through!="trace" or args.trace),
            "Trace before starting the boundary search")
    require(args.step<=args.halo<=24 and 4<=args.radius<=32 and args.min_links>=2,"Invalid fit or boundary limits")
    return args


if __name__=="__main__":
    Campaign(parse_args()).run()
