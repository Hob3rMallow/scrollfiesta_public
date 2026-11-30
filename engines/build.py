"""Build one engine role from its recorded translation units and matching headers."""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ROLES = json.loads((ROOT / "configs/engines.json").read_text())["roles"]
SOURCES = json.loads((HERE / "sources.json").read_text())


def link_directory(source, dest):
    if dest.exists():
        if not dest.samefile(source):
            raise ValueError(f"{dest} already exists and points elsewhere")
    elif os.name == "nt":
        subprocess.run(["cmd", "/d", "/c", "mklink", "/J", str(dest), str(source)], check=True)
    else:
        dest.symlink_to(source, target_is_directory=True)


def prepare(spec, dest):
    variant = HERE / spec["directory"]
    arch = platform.machine().lower()
    platform_key = f"{sys.platform}-{'aarch64' if arch == 'arm64' else arch}"
    overlay = spec.get("platform_overlays", {}).get(platform_key)
    roots = [variant, HERE / "base", ROOT]
    if overlay:
        roots.insert(0, variant / overlay)
    dest.mkdir(parents=True, exist_ok=True)
    for path in (variant / "sources.txt").read_text().splitlines():
        src = next(base / path for base in roots if (base / path).is_file())
        out = dest / path
        out.parent.mkdir(parents=True, exist_ok=True)
        if not out.exists() or out.read_bytes() != src.read_bytes():
            shutil.copyfile(src, out)
    shutil.copyfile(variant / spec["project"], dest / spec["project"])
    link_directory(ROOT / "deps", dest / "deps")
    link_directory(ROOT / "docs", dest / "docs")
    shutil.copyfile(HERE / "cmake/Record.cmake", dest / "CMakeLists.txt")


def msbuild():
    exe = shutil.which("MSBuild")
    if exe:
        return exe
    vswhere = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    return subprocess.check_output([vswhere, "-latest", "-products", "*", "-requires",
                                    "Microsoft.Component.MSBuild", "-find", "MSBuild/Current/Bin/MSBuild.exe"],
                                   text=True).strip()


def villa_renderer(spec, prepare_only, cmake_args):
    archive = ROOT / spec["archive"]
    stage = ROOT / "build/engine-src/vc_render"
    stamp = stage / "source.sha256"
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != spec["archive_sha256"]:
        raise ValueError(f"Renderer source checksum mismatch in {archive}")
    if not stamp.is_file() or stamp.read_text() != digest:
        stage.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive) as packed:
            packed.extractall(stage, filter="data")
        stamp.write_text(digest)
    source = stage / "volume-cartographer"
    if prepare_only:
        print(source)
        return None
    build_dir = ROOT / "build/villa-renderer"
    flags = ["-DVC_TESTING=OFF", "-DVC_BUILD_FLATBOI=OFF", "-DVC_BUILD_PYTHON=OFF"]
    if os.name == "nt":
        flags.append("-DCMAKE_C_STANDARD=17")
    if os.name == "nt" and os.environ.get("VCPKG_ROOT"):
        flags += [f"-DCMAKE_TOOLCHAIN_FILE={Path(os.environ['VCPKG_ROOT']) / 'scripts/buildsystems/vcpkg.cmake'}",
                  f"-DVCPKG_OVERLAY_TRIPLETS={source / 'triplets'}", "-DVCPKG_TARGET_TRIPLET=x64-windows-rel",
                  "-DVCPKG_HOST_TRIPLET=x64-windows-rel"]
    subprocess.run(["cmake", "-S", source, "-B", build_dir, "-DCMAKE_BUILD_TYPE=Release", *flags, *cmake_args], check=True)
    subprocess.run(["cmake", "--build", build_dir, "--config", "Release", "--target", spec["target"]], check=True)
    name = spec["target"] + (".exe" if os.name == "nt" else "")
    return next(build_dir.rglob(name))


def build(role, prepare_only=False, register=False, cmake_args=()):
    record = ROLES[role]["record"]
    engine = record["engine"]
    spec = SOURCES[engine]
    if role == "vc_render":
        exe = villa_renderer(spec, prepare_only, cmake_args)
        if prepare_only:
            return
    elif role == "ink_model":
        exe = ROOT / record["path"]
        with exe.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != record["sha256"]:
                raise ValueError(f"Model checksum mismatch in {exe}. Run git lfs pull.")
    elif "directory" not in spec:
        build_dir = ROOT / "build/workstation"
        subprocess.run(["cmake", "-S", ROOT, "-B", build_dir], check=True)
        if prepare_only:
            return
        subprocess.run(["cmake", "--build", build_dir, "--config", "Release", "--target", role], check=True)
        name = role + (".exe" if os.name == "nt" else "")
        output = build_dir / spec.get("cmake_output", "src/workstation")
        exe = next(p for p in (output / "Release" / name, output / name) if p.is_file())
        if "cmake_output" in spec:
            installed = ROOT / "build/engines" / engine / name
            installed.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(exe, installed)
            exe = installed
    else:
        stage = ROOT / "build/engine-src" / spec["directory"]
        prepare(spec, stage)
        if prepare_only:
            print(stage)
            return
        out = ROOT / "build/engines" / engine
        out.mkdir(parents=True, exist_ok=True)
        target = spec["target"]
        if os.name == "nt":
            env = os.environ.copy()
            libdir = None
            if spec["directory"] == "asm_ribbon":
                libdir = ROOT / "build/record-metis"
                subprocess.run(["cmake", "-S", HERE / "metis", "-B", libdir, "-A", "x64"], check=True)
                subprocess.run(["cmake", "--build", libdir, "--config", "Release"], check=True)
            cmd = [msbuild(), str(stage / spec["project"]), "/m:1", "/v:minimal",
                   "/p:Configuration=Release", "/p:Platform=x64", "/p:CL_MPCount=4",
                   f"/p:SolutionDir={stage.as_posix()}/", f"/p:OutDir={out.as_posix()}/",
                   f"/p:IntDir={stage.as_posix()}/obj/", f"/p:TargetName={target}"]
            if libdir:
                cmd.append(f"/p:RecordLibraryDir={libdir / 'Release'}")
            if os.environ.get("BLOSC2_ROOT"):
                cmd.append("/p:BloscRoot=" + os.environ["BLOSC2_ROOT"])
            subprocess.run(cmd, cwd=stage, check=True, env=env)
            exe = out / (target + ".exe")
        else:
            cfg = stage / "build"
            subprocess.run(["cmake", "-S", stage, "-B", cfg, f"-DRECORD_MODULES={HERE / 'cmake'}",
                            f"-DRECORD_PROJECT={spec['project']}", f"-DRECORD_TARGET={target}",
                            f"-DCMAKE_RUNTIME_OUTPUT_DIRECTORY={out}", "-DCMAKE_BUILD_TYPE=Release"], check=True)
            subprocess.run(["cmake", "--build", cfg, "--parallel", "--target", target], check=True)
            exe = out / target
    if not exe.is_file():
        raise FileNotFoundError(exe)
    print(exe, flush=True)
    if register:
        audit = ROOT / "scripts/engine_audit.py"
        for key, entry in ROLES.items():
            if entry["record"]["engine"] == engine:
                subprocess.run([sys.executable, audit, "register-local", exe, key], cwd=ROOT, check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("role", nargs="?", choices=sorted(ROLES))
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--register", action="store_true", help="use this build for the role on this machine")
    ap.add_argument("--cmake-arg", action="append", default=[], help="extra CMake configure argument for vc_render")
    args = ap.parse_args()
    if args.role:
        build(args.role, args.prepare_only, args.register, args.cmake_arg)
    else:
        for role, entry in ROLES.items():
            print(f"{role:25} {entry['record']['engine']}")
