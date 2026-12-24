"""Place immutable, shared close-up inputs on this workstation's SSD tier."""
import hashlib
import json
import os
import errno
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
POLICY = ROOT / 'configs/shared_closeup_mesh_storage.json'
sys.path.insert(0, str(ROOT/'scripts'))
from ink.workspace_lock import locked, write_json_atomic
from toolchain_env import local_path


def policy(path):
    # Repository fixtures own their scratch files. CPU-only Linux runs have no Windows drive tier. Without a storage
    # policy (configs/shared_closeup_mesh_storage.json: a workstation's SSD tier) inputs are read in place.
    if (os.name != 'nt' or Path(path).resolve().is_relative_to((ROOT/'selftest').resolve())
            or not POLICY.is_file()):
        return None
    return json.loads(POLICY.read_text(encoding='utf-8'))


def identity(st):
    return [st.st_size, st.st_mtime_ns, st.st_dev, st.st_ino]


def key(path, binding):
    return hashlib.sha256(json.dumps([os.path.normcase(str(path)), binding]).encode()).hexdigest()


def verified(path, binding, dest):
    try:
        data = json.loads(dest.with_name(dest.name+'.verified.json').read_text(encoding='utf-8'))
        if (data['source'] == str(path) and data['binding'] == binding
                and data['replica'] == identity(dest.stat()) and len(data['sha256']) == 64):
            return data
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def copy_verified(path, binding, dest):
    """Single sequential source pass and independent SSD readback, with atomic publication."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    pending = dest.with_name(dest.name+'.partial')
    sha = hashlib.sha256()
    size = 0
    last = time.monotonic()
    print(f'[orch] status Copying shared {path.name} to {dest.drive} ({binding[0]/2**30:.2f} GiB)', flush=True)
    with path.open('rb', buffering=0) as src, pending.open('wb', buffering=0) as dst:
        buf = memoryview(bytearray(8 << 20))
        while n := src.readinto(buf):
            if dst.write(buf[:n]) != n:
                raise OSError(f'Incomplete SSD write: {dest}')
            sha.update(buf[:n])
            size += n
            if time.monotonic() - last >= 20:
                print(f'[orch] status {path.name} on {dest.drive}: {size/2**30:.1f}/{binding[0]/2**30:.1f} GiB', flush=True)
                last = time.monotonic()
        os.fsync(dst.fileno())
    with pending.open('rb') as f:
        match = hashlib.file_digest(f, 'sha256').digest() == sha.digest()
    if size != binding[0] or not match or identity(path.stat()) != binding:
        raise OSError(f'Shared mesh copy changed or failed readback: {path}')
    os.utime(pending, ns=(path.stat().st_atime_ns, binding[1]))
    os.replace(pending, dest)
    result = dict(source=str(path), binding=binding, path=str(dest), replica=identity(dest.stat()), sha256=sha.hexdigest())
    write_json_atomic(dest.with_name(dest.name+'.verified.json'), result)
    return result


def placed_files(paths, *, together=False, config=None):
    """Return physical read paths; when requested keep a native directory's input names together."""
    paths = list(dict.fromkeys(Path(p).resolve(strict=True) for p in paths))
    config = policy(paths[0]) if config is None else config
    if not config:
        return {p: p for p in paths}
    volumes = {s.upper() for s in config['ssd_volumes']}
    direct = {p: p for p in paths if p.drive.upper() in volumes}
    if len(direct) == len(paths) and (not together or len({p.parent for p in paths}) == 1):
        return direct
    slow = paths if together else [p for p in paths if p not in direct]
    if len({p.name.lower() for p in slow}) != len(slow):
        raise ValueError('Shared close-up inputs have conflicting filenames')
    bindings = {p: identity(p.stat()) for p in slow}
    # Keep a given native directory together. Any new generation gets separate immutable files.
    group = hashlib.sha256(json.dumps(sorted(key(p, b) for p, b in bindings.items())).encode()).hexdigest()
    roots = [Path(t['root']) for t in config['targets']]
    folders = [root/'sets'/group for root in roots]

    def existing():
        for folder in folders:
            if all(verified(p, bindings[p], folder/p.name) for p in slow):
                return direct | {p: folder/p.name for p in slow}
        return None

    ready = existing()
    if ready:
        return ready
    print(f'[orch] status Waiting for SSD placement of {slow[0].name}', flush=True)
    with locked(config['placement_lock'], timeout=None):
        ready = existing()
        if ready:
            return ready
        for target, root, folder in zip(config['targets'], roots, folders):
            anchor = next((p for p in (root, *root.parents) if p.is_dir()), None)
            if anchor is None:
                continue
            missing = [p for p in slow if not verified(p, bindings[p], folder/p.name)]
            free = shutil.disk_usage(anchor).free
            pending_bytes = sum(f.stat().st_size for p in missing if (f := folder/(p.name+'.partial')).is_file())
            if free + pending_bytes - sum(bindings[p][0] for p in missing) < target['reserve_gib'] * 2**30:
                continue
            try:
                for p in missing:
                    copy_verified(p, bindings[p], folder/p.name)
            except OSError as exc:
                if exc.errno != errno.ENOSPC and getattr(exc, 'winerror', None) != 112:
                    raise
                # This cache's unpublished temp can be discarded before trying another approved SSD.
                (folder/(p.name+'.partial')).unlink(missing_ok=True)
                continue
            ready = existing()
            if ready and all(identity(p.stat()) == b for p,b in bindings.items()):
                return ready
            raise OSError(f'Shared inputs changed during SSD placement: {slow[0]}')
    raise OSError(f'No configured SSD has room for the shared inputs for {slow[0]}')


def seed_reads(job):
    fields = ['mesh', 'cache', 'index']
    if job.get('ribbon'):
        fields.append('ribbon')
    inputs = [job[k] for k in fields] + [p['chart'] for p in job['parts']]
    # Place the large mesh separately so the review/index builder and every crop share the same copy.
    sources = {name: local_path(name).resolve() for name in inputs}
    paths = placed_files([sources[job['mesh']]])
    paths.update(placed_files(sources[name] for name in inputs[1:]))
    use = {name: str(paths[path]) for name,path in sources.items()}
    return dict(job, **{k: use[job[k]] for k in fields},
                parts=[dict(p, chart=use[p['chart']]) for p in job['parts']])


def layout_reads(directory, *, seed=False):
    directory = local_path(ROOT/directory).resolve()
    paths = [directory/'stage6_repaired.vmesh', directory/'stage6_repaired_chart.i32']
    if seed:
        paths.append(directory/'sheet_index.json')
    index = directory/'stage6_repaired.vmesh.chartidx'
    if index.is_file():
        paths.append(index)
    return placed_files(paths, together=True)[paths[0].resolve()].parent


def surface_reads(stem):
    stem = local_path(ROOT/stem).resolve()
    primary = Path(str(stem)+'_surface.vmesh')
    paths = [primary, Path(str(stem)+'_surface_chart.i32'), Path(str(stem)+'_surface_attr.u8')]
    index = Path(str(primary)+'.chartidx')
    if index.is_file():
        paths.append(index)
    return placed_files(paths, together=True)[primary.resolve()].parent/stem.name


def translate_holdings(path, mapping, destination):
    """Only storage path strings change. Native pool ordinals and chart rows remain exact."""
    src = Path(path)
    data = json.loads(src.read_text(encoding='utf-8-sig'))
    if data['schema'] != 'closeup-holdings-v1':
        raise ValueError(f'Unknown close-up holdings format: {src}')
    pools = [mapping.get(Path(p).resolve(), p) for p in data['pools']]
    if pools == data['pools'] and src == Path(destination):
        return str(src)
    write_json_atomic(destination, dict(data, pools=pools))
    return str(destination)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Prestage the exact inputs named by a production close-up.')
    parser.add_argument('native_seed', type=Path)
    parser.add_argument('receipt', type=Path)
    args = parser.parse_args()
    j = json.loads(args.native_seed.read_text(encoding='utf-8-sig'))
    used = seed_reads(j)
    write_json_atomic(args.receipt, {k: used.get(k) for k in ('mesh', 'cache', 'index', 'ribbon', 'parts')})
    print(f'[orch] status Shared mesh and seed inputs ready on SSD: {used["mesh"]}', flush=True)
