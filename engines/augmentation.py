"""Build the CPU Atlas and joined-sheet applications with local engine identities."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import engine_audit


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def registered(role):
    try:
        return engine_audit.resolve(role, run_spec=False)
    except (RuntimeError, FileNotFoundError) as exc:
        raise ValueError(f"Run python engines/build.py {role} --register first") from exc


def compile_libraries(dest):
    cfg = ROOT / "build/engine-src/sheet_guards"
    configure = ["cmake", "-S", ROOT / "engines/sheet_guards", "-B", cfg,
                 "-DGUARD_OUTPUT=" + dest.as_posix()]
    configure.extend(["-A", "x64"] if os.name == "nt" else ["-DCMAKE_BUILD_TYPE=Release"])
    subprocess.run(configure, check=True)
    subprocess.run(["cmake", "--build", cfg, "--config", "Release", "--parallel", "2"], check=True)


def build(role, record, spec, prepare_only):
    out = ROOT / record["path"]
    out.parent.mkdir(exist_ok=True, parents=True)
    prefix = spec.get("archive_root")
    files = {(name.removeprefix(prefix) if prefix else Path(name).name): ROOT / name
             for name in spec["python_sources"]}
    if len(files) != len(spec["python_sources"]) or not all(path.is_file() for path in files.values()):
        raise ValueError("Missing or duplicate Python source")
    if prepare_only:
        print(*files.values(), sep="\n")
        return
    sources = {name: path.read_bytes().replace(b"\r\n", b"\n") for name, path in files.items()}
    if role == "atlas_augmentation":
        native = registered("atlas_quadribbon")
        name = "quadribbon.exe" if os.name == "nt" else "quadribbon"
        dest = out.parent / name
        shutil.copy2(native["path"], dest)
        if digest(dest) != native["sha256"]:
            raise ValueError("Atlas fitter changed while packaging")
        sources["atlas_pin.py"] = f"NAME = {name!r}\nNATIVE = {native['sha256']!r}\n".encode()
        sources["__main__.py"] = b"from atlas_record import main\nmain()\n"
    elif role == "joined_sheet_trailfill":
        recipe = json.loads((ROOT / "configs/joined_sheet_trailfill.json").read_bytes())
        recipe["roles"] = {key: registered(key)["sha256"] for key in recipe["roles"]}
        compile_libraries(out.parent)
        policy = out.parent / "joined_sheet_trailfill.json"
        policy.write_text(json.dumps(recipe, indent=2) + "\n", encoding="utf8")
        names = ["sheet_trail_grid.dll", "sheet_trail_guard.dll", "sheet_trail_faces.dll", "trail_guard.dll", policy.name]
        pins = {name: digest(out.parent / name) for name in names}
        sources["__main__.py"] = (f"PINS = {pins!r}\n".encode() + sources.pop("joined_main.py"))
    temp = out.with_suffix(".pending")
    with zipfile.ZipFile(temp, "w") as bundle:
        for name, data in sorted(sources.items()):
            if name.endswith(".py"):
                compile(data, name, "exec")
            bundle.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)
    temp.replace(out)
    return out
