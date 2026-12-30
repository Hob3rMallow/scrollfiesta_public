"""Make small, reviewable papyrus segments using the public geometry engines."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts/first_letters"))
from reconstruct_scroll import CASES, check_profile, read, executable, checked_binary

ROLES = ("decoupler", "grid", "mesher", "weld", "bake", "asm_inventory_bottom_up", "asm_ribbon", "tifxyz")


def engines(build=False):
    records = check_profile(read(CASES["PHERC0343"]))
    tools = {k: executable(ROOT / "build/engines", rec) for k, rec in records.items()}
    missing, digests = [], {}
    for role in ROLES:
        try:
            digests[role] = checked_binary(role, tools[role], records[role])
        except ValueError:
            missing.append(role)
    if missing:
        if not (ROOT/'engines/build.py').is_file():
            raise ValueError('Missing or changed release executables. Check SHA256SUMS and extract a fresh copy.')
        if not build:
            raise ValueError("Missing or unregistered engines (" + ", ".join(missing) +
                             "). Run python fiesta.py setup in this checkout.")
        if not shutil.which("cmake"):
            raise ValueError("Install CMake 3.24+ and the C++ build tools in docs/FIRST_MESH.md")
        print(f"Preparing {len(missing)} geometry tools. Full log in build/geometry.log", flush=True)
        (ROOT / "build").mkdir(exist_ok=True)
        log = ROOT / "build/geometry.log"
        env = dict(os.environ)
        env.setdefault("CMAKE_BUILD_PARALLEL_LEVEL", "4")
        with log.open("a", encoding="utf-8") as stream:
            def run(argv):
                print(*argv, file=stream, flush=True)
                subprocess.run(argv, cwd=ROOT, env=env, check=True, stdout=stream, stderr=subprocess.STDOUT)
            try:
                if os.name == "nt":
                    libs = ROOT / "deps/lib/win64/Release"
                    if not all((libs / name).is_file() for name in
                               ("tiff.lib", "zs.lib", "BLAS_nowrap.lib", "clapack_nowrap.lib", "libf2c.lib")):
                        run([shutil.which("pwsh") or "powershell", "-NoProfile", "-File", "build-deps.ps1"])
                for role in missing:
                    print("Building", role, flush=True)
                    run([sys.executable, "engines/build.py", role, "--engine", records[role]["engine"], "--register"])
            except subprocess.CalledProcessError:
                raise ValueError(f"Geometry build failed. See {log} and docs/FIRST_MESH.md.") from None
        return engines()
    return tools, digests


def main():
    for stream in (sys.stdout,sys.stderr):
        if hasattr(stream,'reconfigure'):
            stream.reconfigure(errors='backslashreplace')
    if sys.version_info < (3, 11):
        raise SystemExit("Use Python 3.11 or later.")
    from small_region import configure, execute, publish, validate
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    sub.add_parser("setup", help="build missing geometry engines and verify them")
    sub.add_parser("doctor", help="check the local build without changing it")
    for action, title in [("demo", "rebuild the two-cube example"),
                          ("region", "reconstruct a local prediction grid or Zarr region")]:
        configure(sub.add_parser(action, help=title), action == "demo")
    export = sub.add_parser("vc3d", help="copy a completed run to a new directory of unverified tifxyz segments")
    export.add_argument("run", type=Path)
    export.add_argument("destination", type=Path)
    export.add_argument("--prefix", required=True, help="unique group name, e.g. sf_trial01")
    demo = sub.add_parser("guard-demo", help="test CT sampling where two surfaces overlap (NumPy and tifffile)")
    demo.add_argument("destination", type=Path, help="new directory for demo inputs and screened CT")
    demo = sub.add_parser("mlp-demo", help="fit the neural scroll to a made-up roll and compare it with the truth (PyTorch)")
    demo.add_argument("destination", type=Path, help="new directory for the made-up data and the fit")
    demo.add_argument("--device", choices=["cpu", "cuda"], help="default: the GPU if PyTorch finds one")
    args = ap.parse_args()
    try:
        if args.action in ("setup", "doctor"):
            _, digests = engines(args.action == "setup")
            print(f"Verified {len(digests)} local geometry engines.")
        elif args.action == "guard-demo":
            subprocess.run([sys.executable, "-B", str(ROOT / "scripts/reader_guard/demo.py"),
                            str(args.destination)], check=True)
        elif args.action == "mlp-demo":
            subprocess.run([sys.executable, "-B", str(ROOT / "scripts/flatten/neural_scroll/demo.py"),
                            str(args.destination), *(["--device", args.device] if args.device else [])], check=True)
        elif args.action == "vc3d":
            publish(args.run, args.destination, args.prefix)
        else:
            cfg = validate(args)
            if args.plan:
                print(cfg["summary"])
                return
            tools, digests = engines(build=not args.no_build)
            execute(args, cfg, tools, digests)
    except (ValueError, OSError, KeyError, RuntimeError, subprocess.CalledProcessError, StopIteration) as exc:
        ap.exit(1, f"ScrollFiesta could not finish. {exc}\n")


if __name__ == "__main__":
    main()
