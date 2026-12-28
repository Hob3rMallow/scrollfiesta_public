"""Pin the local tools for a completed, audited grow/join job in a new take-in plan."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import engine_audit
from joined_audit import check_pins, require_qualified_assembly

ROLES = ("joined_sheet_trailfill", "closeup_trailfill", "closeup_trailfill_export",
         "ink_closeup", "vc_render")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def freeze(source, dest):
    plan = json.loads(source.read_bytes())
    job = Path(plan["job_config"]).resolve(strict=True)
    config = json.loads(job.read_bytes())
    if digest(job) != plan["job_config_sha256"] or any(plan[k] != config[k] for k in ("id", "exp")):
        raise ValueError("Source job does not match its plan")
    if int(plan.get("grow_join_round_ceiling", 6)) > 6:
        raise ValueError("Grow/join exceeded six rounds")
    require_qualified_assembly(plan)
    pins = plan["assembly_pins"]
    if (pins["local"] != plan["engines"]["asm_ribbon"]["sha256"]
            or len(bytes.fromhex(pins["dgx"])) != 32):
        raise ValueError("Expected the original local and worker assembly hashes")
    for role in ROLES:
        # The renderer and chart indexer may be pinned to an earlier build.
        if role in ("ink_closeup", "vc_render") and role in plan["engines"]:
            continue
        rec = engine_audit.resolve(role, run_spec=False)
        plan["engines"][role] = {k: rec[k] for k in ("path", "sha256", "engine")}
    check_pins(plan)
    with dest.open("x", encoding="utf8") as stream:
        json.dump(plan, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="completed assembly plan, including original engine pins")
    parser.add_argument("out", type=Path, help="new path for the derived plan")
    args = parser.parse_args()
    freeze(args.source, args.out)
    print(args.out.resolve())
