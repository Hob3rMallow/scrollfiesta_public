"""Resolve the whole Global production profile, including its two native libraries."""
from pathlib import Path
import hashlib
import json
import sys


def digest(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def resolve(explicit=None):
    scripts = Path(__file__).resolve().parents[1]
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    import engine_audit

    pin = engine_audit.resolve("global_closeup")
    exe = Path(pin["path"]).resolve(strict=True)
    if explicit is not None and digest(Path(explicit)) != pin["sha256"]:
        raise ValueError("Global campaign requires the recorded engine. Use --experimental for isolated trials.")
    # A run spec can pin an older installation, so use its own manifest.
    manifest = exe.with_name("global_closeup.json")
    if not pin.get("run_spec") and not pin.get("local"):
        record = engine_audit.load_registry().roles["global_closeup"]["record"]
        if digest(manifest) != record["manifest_sha256"]:
            raise ValueError("Global profile manifest changed")
    profile = json.loads(manifest.read_bytes())
    # This machine's build (a local pin) is named for its commit; its folder is named for the record.
    engine = exe.parent.name if pin.get("local") else pin["engine"]
    if profile["sha256"] != pin["sha256"] or profile["engine"] != engine:
        raise ValueError("Wrong Global engine profile")
    for name in ("global_closeup_layers.dll", "global_closeup_pixels.dll"):
        if digest(exe.with_name(name)) != profile["libraries"][name]:
            raise ValueError(f"Global native library changed: {name}")
    return exe, profile


def check_preserved_release(root,selected,receipt,profile):
    """Bind the completed no-op or both preservation checks to the winning run."""
    note=receipt.get("preserved_joins") or {}
    folder=root/"preserved_joins"
    if (not note.get("campaign") or Path(note["campaign"]).resolve()!=folder
            or digest(folder/"joins.json")!=note.get("receipt")):
        raise ValueError("Missing terminal join decision")
    job=json.loads((folder/"campaign.json").read_bytes())
    details=json.loads((folder/"joins.json").read_bytes())
    atlas=folder/"partition/assembly"
    if (not job.get("preserved") or not job.get("replay_from_source") or
            job["contract"]!=json.loads((root/"campaign.json").read_bytes())["contract"] or
            job["binary"]!=profile["sha256"] or note["prior"]!=job["old_result"] or
            note["joined"]!=details["joined"] or note["links"]!=details["new_joints"] or
            details["max_depth"]>6 or details["replay"]!=digest(atlas/"replay.json") or
            details["events"]!=digest(atlas/"replay_events.i32") or
            details["map"]!=digest(atlas/"map.bin") or details["seams"]!=digest(atlas/"joints.bin")):
        raise ValueError("Changed terminal join inputs or replay")
    if not note["joined"]:
        if (Path(job["control"]).resolve()!=selected or note["prior"]!=receipt["result_sha256"]
                or (folder/"result.json").exists() or
                json.loads((folder/"unchanged.json").read_bytes())["parent"]!=note["prior"]):
            raise ValueError("Invalid unchanged join result")
        return
    if (selected!=folder or (folder/"unchanged.json").exists()
            or Path(receipt["atlas"]).resolve()!=atlas or
            digest(folder/"preservation.json")!=note.get("preservation") or
            digest(folder/"final_replay.json")!=note.get("final_replay")):
        raise ValueError("Changed preservation proofs")
    proof=json.loads((folder/"final_replay.json").read_bytes())
    area=json.loads((folder/"preservation.json").read_bytes())
    if (area["receipt"]!=note["receipt"] or proof["binary"]!=job["binary"] or
            proof["score"]!=digest(atlas/"score.json") or proof["map"]!=details["map"] or
            proof["seams"]!=details["seams"] or proof["sides"]["groups"]!=2*note["joined"] or
            proof["sides"]["raster"]!=profile["libraries"]["global_closeup_pixels.dll"] or
            any(area[k] for k in ("retained_losses","split_groups","demoted_groups","strip_losses"))):
        raise ValueError("Terminal join lost material or changed after verification")


def publication_campaign(requested, profile):
    """Follow the completed production run, even when the first cut had a valid atlas.

    A recovery or large-join winner has its own result.json. The parent
    recovery receipt binds that decision, its census and the reader plan.
    """
    requested = Path(requested).resolve(strict=True)
    root = requested if (requested/"recovery.json").is_file() else requested.parent
    receipt = root/"recovery.json"
    if not receipt.is_file():
        raise ValueError("Global publication needs the completed recovery and reader plan")
    result = json.loads(receipt.read_bytes())
    selected = Path(result["selected_campaign"]).resolve(strict=True)
    if (not selected.is_relative_to(root) or requested not in (root, selected)
            or not result.get("review") or not result.get("readback")):
        raise ValueError("Unverified Global recovery selection")
    original = json.loads((root/"campaign.json").read_bytes())["contract"]
    final = json.loads((selected/"campaign.json").read_bytes())["contract"]
    if (original != final or final["sha256"] != profile["sha256"]
            or any(final.get(k) != v for k, v in profile["campaign"].items())
            or not final.get("source") and not final.get("balance")):
        raise ValueError("Recovered chart set does not match the recorded Global profile")
    decision = selected/"result.json"
    atlas = Path(result["atlas"]).resolve(strict=True)
    if (digest(decision) != result["result_sha256"] or selected not in atlas.parents
            or Path(json.loads(decision.read_bytes())["atlas"]).resolve(strict=True) != atlas
            or digest(atlas/"census/census.json") != result["census_sha256"]):
        raise ValueError("Changed recovery decision or census")
    if profile["campaign"].get("preserve_joins"):
        try:
            check_preserved_release(root,selected,result,profile)
        except (OSError,KeyError,TypeError) as error:
            raise ValueError("Incomplete terminal join record") from error
    return selected


def configure(args):
    if args.experimental:
        if not args.exe:
            args.exe, _ = resolve()
        return
    args.exe, profile = resolve(args.exe)
    if getattr(args,"preserve_joins",False) and not profile["campaign"].get("preserve_joins"):
        raise ValueError("Preserved joins are outside the recorded profile. Use --experimental with the candidate.")
    if args.rims or args.through != "all":
        # An offline replay/partial stage never produces a production release.
        return
    for name, value in profile["campaign"].items():
        given = getattr(args, name)
        if given is not None and given != value and given is not False:
            raise ValueError(f"{name} differs from {profile['engine']}. Use --experimental for a trial.")
        setattr(args, name, value)
    # A frozen --source is already a fitted surface.
    if args.sheet or args.job_dir:
        args.balance = True
    if args.recovery_passes > 6:
        raise ValueError("Exceeded the six-round Global limit")
