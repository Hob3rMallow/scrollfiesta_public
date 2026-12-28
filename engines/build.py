"""Build one engine role from its recorded translation units and matching headers."""
import argparse
from datetime import datetime, timezone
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


def link_deps(spec, variant, dest):
    """deps/ as the repository's.  A recipe whose record changed dependency sources lists those packages in
    "deps_overlay" and keeps its files in engines/<dir>/deps/<package>/: each such package is copied whole into the
    stage and the recipe's files laid over it, so the package's own relative includes (TAUCS's wrappers include
    ../../src/...) reach the recipe's files on every platform; the other packages stay linked."""
    out = dest / "deps"
    packages = spec.get("deps_overlay", [])
    if not packages:
        link_directory(ROOT / "deps", out)
        return
    if out.exists() and out.samefile(ROOT / "deps"):
        raise ValueError(f"{out} links the shared deps; stage this recipe afresh")
    out.mkdir(parents=True, exist_ok=True)
    for entry in sorted((ROOT / "deps").iterdir()):
        target = out / entry.name
        if entry.name in packages:
            shutil.copytree(entry, target, dirs_exist_ok=True)
            shutil.copytree(variant / "deps" / entry.name, target, dirs_exist_ok=True)
        elif entry.is_dir():
            link_directory(entry, target)
        elif not target.exists() or target.read_bytes() != entry.read_bytes():
            shutil.copyfile(entry, target)


def platform_key():
    arch = platform.machine().lower()
    return f"{sys.platform}-{'aarch64' if arch == 'arm64' else arch}"


def prepare(spec, dest):
    variant = HERE / spec["directory"]
    overlay = spec.get("platform_overlays", {}).get(platform_key())
    roots = [variant]
    if "shared" in spec:
        roots.append(HERE / spec["shared"])
    if "inherits" in spec:
        roots.append(HERE / spec["inherits"])
    roots.extend([HERE / "base", ROOT])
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
    link_deps(spec, variant, dest)
    link_directory(ROOT / "docs", dest / "docs")
    if not spec.get("cmake"):
        shutil.copyfile(HERE / "cmake/Record.cmake", dest / "CMakeLists.txt")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cmake_recipe(spec, engine, stage):
    """A recipe that is its record's own CMake project ("cmake": true; its project is the CMakeLists.txt): build the
    target, whose dependencies bring its libraries, and install the executable with the libraries spec["libraries"]
    names for this platform side by side in build/engines/<engine>/. A recipe with a "profile" also gets the
    record's profile there, rewritten with this build's digests (the record's own stay under "record")."""
    cfg = stage / "build"
    configure = ["cmake", "-S", stage, "-B", cfg, f"-DRECORD_MODULES={(HERE / 'cmake').as_posix()}"]
    configure += ["-A", "x64"] if os.name == "nt" else ["-DCMAKE_BUILD_TYPE=Release"]
    subprocess.run(configure, check=True)
    subprocess.run(["cmake", "--build", cfg, "--config", "Release", "--parallel", "--target", spec["target"]],
                   check=True)
    out = ROOT / "build/engines" / engine
    out.mkdir(parents=True, exist_ok=True)
    names = [spec["target"] + (".exe" if os.name == "nt" else "")]
    names += spec.get("libraries", {}).get(platform_key(), [])
    for name in names:
        shutil.copy2(cfg / "bin" / name, out / name)
    if spec.get("profile"):
        template = json.loads((HERE / spec["directory"] / spec["profile"]).read_text(encoding="utf-8"))
        profile = dict(template, sha256=sha256(out / names[0]),
                       libraries={name: sha256(out / name) for name in template["libraries"] if (out / name).is_file()},
                       record=dict(sha256=template["sha256"], libraries=template["libraries"]))
        (out / spec["profile"]).write_text(json.dumps(profile, indent=1) + "\n", encoding="utf-8")
    return out / names[0]


def msbuild():
    exe = shutil.which("MSBuild")
    if exe:
        return exe
    vswhere = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    return subprocess.check_output([vswhere, "-latest", "-products", "*", "-requires",
                                    "Microsoft.Component.MSBuild", "-find", "MSBuild/Current/Bin/MSBuild.exe"],
                                   text=True).strip()


def windows_sdk_tool(name):
    exe = shutil.which(name)
    if exe:
        return exe
    kits = Path(os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)")) / "Windows Kits/10/bin"
    found = sorted(kits.glob(f"10.*/x64/{name}.exe"))
    if not found:
        raise FileNotFoundError(f"{name}.exe (Windows SDK) not found")
    return str(found[-1])


def embed_manifest(spec, exe):
    """Replace the executable's manifest with the recipe's, as the record was built (mt.exe ...;#1)."""
    manifest = HERE / spec["directory"] / spec["embed_manifest"]
    subprocess.run([windows_sdk_tool("mt"), "-nologo", "-manifest", str(manifest),
                    f"-outputresource:{exe};#1"], check=True)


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


def choose(role, engine=None):
    """(entry, is_record): the role's record, or the alternative named `engine` (an engine a reference
    reconstruction still pins, kept buildable under engines/reference/)."""
    r = ROLES[role]
    if engine in (None, r["record"]["engine"]):
        return r["record"], True
    for alt in r.get("alternatives", []):
        if alt["engine"] == engine:
            return alt, False
    known = [r["record"]["engine"]] + [a["engine"] for a in r.get("alternatives", [])]
    raise SystemExit(f"{role} has no engine {engine}; it builds {', '.join(known)}")


def register_alternative(role, entry, exe):
    """This machine's build of an alternative engine, in the "alternatives" section of configs/engines.local.json
    (gitignored). The "roles" section, which engine_audit resolves, keeps the build of the role's record."""
    path = ROOT / "configs/engines.local.json"
    doc = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    with exe.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    doc.setdefault("alternatives", {})[entry["engine"]] = {
        "role": role, "path": exe.resolve().relative_to(ROOT.resolve()).as_posix(), "sha256": digest,
        "built_from": head.stdout.strip() if head.returncode == 0 else "",
        "registered": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")


def build(role, prepare_only=False, register=False, cmake_args=(), engine_name=None):
    record, is_record = choose(role, engine_name)
    engine = record["engine"]
    spec = SOURCES[engine]
    if not is_record and "directory" not in spec:
        raise SystemExit(f"{engine} is not a recipe build; only the role's record builds from the shared tree")
    if role == "vc_render":
        exe = villa_renderer(spec, prepare_only, cmake_args)
        if prepare_only:
            return
    elif "python_sources" in spec:
        import augmentation
        exe = augmentation.build(role, record, spec, prepare_only)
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
    elif spec.get("cmake"):
        stage = ROOT / "build/engine-src" / spec["directory"]
        prepare(spec, stage)
        if prepare_only:
            print(stage)
            return
        exe = cmake_recipe(spec, engine, stage)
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
            if spec["directory"] == "asm_ribbon" or "metis" in spec.get("needs", ()):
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
            if spec.get("embed_manifest"):
                embed_manifest(spec, exe)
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
    if register and not is_record:
        register_alternative(role, record, exe)
    elif register:
        audit = ROOT / "scripts/engine_audit.py"
        for key, entry in ROLES.items():
            if entry["record"]["engine"] == engine:
                subprocess.run([sys.executable, audit, "register-local", exe, key], cwd=ROOT, check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("role", nargs="?", choices=sorted(ROLES))
    ap.add_argument("--engine", help="build this alternative of the role instead of its record (default: the record)")
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--register", action="store_true", help="use this build for the role on this machine")
    ap.add_argument("--cmake-arg", action="append", default=[], help="extra CMake configure argument for vc_render")
    args = ap.parse_args()
    if args.role:
        build(args.role, args.prepare_only, args.register, args.cmake_arg, args.engine)
    else:
        for role, entry in ROLES.items():
            print(f"{role:25} {entry['record']['engine']}")
            for alt in entry.get("alternatives", []):
                print(f"{'':25} {alt['engine']} (alternative: --engine)")
