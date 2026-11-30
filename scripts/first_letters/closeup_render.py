"""Resumable native close-up rendering shared by Close-ups and Explore."""
import json
from pathlib import Path
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts/ink'))
from workspace_lock import locked
sys.path.insert(0, str(ROOT/'scripts'))
from pipeline_progress import run_logged


def render_complete(folder, stem):
    """A report is published last; a truncated report from an interrupted write is not completion."""
    try:
        report = json.loads((folder/(stem+'_render_report.json')).read_text(encoding='utf-8'))
        shape = report['grid']['shape_hw']
        layers = json.loads((folder/(stem+'_layers.zarr')/'0/.zarray').read_text())
        return (report['id'] == stem and len(shape) == 2 and all(int(n) > 0 for n in shape)
                and layers['shape'] == [report['layers']['depth'], *shape]
                and (folder/(stem+'_geometry.zarr')/'0/.zarray').is_file()
                and (folder/(stem+'_ct.tif')).is_file() and (folder/(stem+'_layers_mask.tif')).is_file())
    except (OSError, ValueError, KeyError, TypeError):
        return False


def preserve_incomplete_render(folder, stem):
    """Keep failed render outputs for inspection; leave the expensive surface untouched."""
    folder = Path(folder).resolve()
    if not stem or Path(stem).name != stem or '/' in stem or '\\' in stem:
        raise ValueError('Invalid close-up render stem')
    suffixes = ('_layers.zarr', '_geometry.zarr', '_layers.zarr.partial', '_geometry.zarr.partial',
                '_layers_mask.tif', '_ct.tif', '_ct.png', '_provenance.png', '_render_report.json')
    paths = [(folder/(stem+suffix)).resolve() for suffix in suffixes]
    archive = (folder/('incomplete_render_'+uuid.uuid4().hex)).resolve()
    # Check every resolved source and destination before moving directories on Windows.
    for path in [archive, *paths]:
        path.relative_to(folder)
        if path.parent != folder:
            raise ValueError(f'Render output escapes its directory: {path}')
    existing = [path for path in paths if path.exists()]
    if not existing:
        return
    archive.mkdir()
    for path in existing:
        deadline = time.monotonic()+5
        while True:
            try:
                path.rename(archive/path.name)
                break
            except PermissionError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.05)


def render_closeup(exe, config, log_path, attempts=3):
    config = Path(config).resolve()
    cfg = json.loads(config.read_text(encoding='utf-8'))
    folder = (ROOT/cfg['out_dir']).resolve()
    stem = cfg['id']
    with locked(folder/(stem+'_render.lock')):
        if render_complete(folder, stem):
            return
        for attempt in range(attempts):
            preserve_incomplete_render(folder, stem)
            code = run_logged([exe, config], log_path, cwd=ROOT, check=False)
            if code == 0 and render_complete(folder, stem):
                return
            if attempt+1 < attempts:
                time.sleep(1)
        tail = Path(log_path).read_text(encoding='utf-8', errors='replace')[-2000:] if Path(log_path).exists() else ''
        raise RuntimeError(f'Close-up render failed (exit {code}); see {log_path}\n{tail}')


if __name__ == '__main__':
    if len(sys.argv) != 4:
        raise SystemExit('usage: closeup_render.py <ink_closeup.exe> <config.json> <log>')
    render_closeup(*sys.argv[1:])
