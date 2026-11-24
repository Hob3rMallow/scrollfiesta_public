"""Close-up context for an inked sweep, using its existing native geometry."""
from __future__ import annotations

import csv
from copy import deepcopy
import json
import os
from pathlib import Path
import re
import sys
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[2]


def absolute(path):
    return (ROOT / path).resolve()


def retain_fiber_policy(current, previous):
    """Keep a sheet's fiber data and qualified route when intake is repeated.

    Intake refreshes geometry and model settings, but cannot silently remove a
    separately activated native fiber policy. A different source or engine
    needs its own binding; carrying the old one across that change is unsafe.
    The ordinary request capture still verifies the complete release closure.
    """
    previous = previous or {}
    kept = {k: deepcopy(previous[k]) for k in
            ('native_completed_alignment', 'fiber_fields', 'fiber_archives', 'fiber_bundles')
            if previous.get(k) is not None and current.get(k) is None}
    if not kept:
        return current
    for key in (('layout', 'raw') if 'native_completed_alignment' in kept else ('raw',)):
        if not previous.get(key) or absolute(previous[key]) != absolute(current[key]):
            raise ValueError(f'Close-up {key} changed during intake; bind the native fiber policy to the new source')
    if 'native_completed_alignment' in kept:
        old_engine = (previous.get('tools') or {}).get('ink_closeup')
        new_engine = (current.get('tools') or {}).get('ink_closeup')
        if not old_engine or not new_engine or absolute(old_engine) != absolute(new_engine):
            raise ValueError('Close-up engine changed during intake; bind its native fiber release before registration')
    return dict(current, **kept)


def write(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, separators=(',', ':')) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def seed_layout(layout):
    """Supply the three fields ink_closeup reads without rebuilding a full review index.

    The ribbon's packing ledger is emitted only for exported charts and records
    the same protected-region roots as the detailed sheet index. Keep this
    consumer-specific index separate from the full review index's filename.
    """
    layout = absolute(layout)
    mesh = layout / 'stage6_repaired.vmesh'
    chart = layout / 'stage6_repaired_chart.i32'
    for path in (mesh, chart):
        if not path.is_file():
            raise FileNotFoundError(f'Close-up geometry is missing: {path}')
    if (layout / 'sheet_index.json').is_file():
        return layout
    with (layout / 'region_pack.csv').open(newline='', encoding='utf-8-sig') as stream:
        charts = [dict(id=int(r['chart']), region=int(r['protected_region']), placed=True)
                  for r in csv.DictReader(stream)]
    if not charts or len({r['id'] for r in charts}) != len(charts):
        raise ValueError(f'Empty or duplicate charts in {layout}/region_pack.csv')
    if any(r['id'] < 0 or r['region'] < 0 for r in charts):
        raise ValueError(f'Negative chart or region in {layout}/region_pack.csv')
    ribbon = layout / 'ribbon_layout.json'
    if ribbon.is_file():
        report = json.loads(ribbon.read_text())
        if len(charts) != report['charts'] or len({r['region'] for r in charts}) != report['regions']:
            raise ValueError(f'Packing ledger disagrees with {ribbon}')
        if {r['id'] for r in charts}.intersection(report.get('dropped_charts', [])):
            raise ValueError(f'Packing ledger includes refused charts from {ribbon}')
    dest = layout / 'closeup_context'
    dest.mkdir(exist_ok=True)
    for src in (mesh, chart):
        target = dest / src.name
        if target.exists():
            if not os.path.samefile(src, target):
                raise ValueError(f'Close-up geometry link is stale: {target}')
        else:
            os.link(src, target)
    write(dest / 'sheet_index.json', dict(schema='closeup-chart-regions-v1', source_modified=False,
          source=str(layout / 'region_pack.csv'), charts=charts))
    return dest


def context(job, layout, vc_config, tools=None):
    """Bind the reviewed UV geometry, scan orientation and actual published model."""
    layout = absolute(layout)
    url = job['raw_url']
    parsed = urlparse(url)
    match = re.search(r'/volumes/(\d+)(?:-|/|$)', parsed.path)
    if not match:
        raise ValueError(f'Cannot identify scan volume from {url}')
    if tools is None:
        sys.path.insert(0, str(ROOT / 'scripts'))
        import engine_audit
        tools = {key: engine_audit.resolve(role)['path'] for key, role in
                 [('ink_closeup', 'ink_closeup'), ('vmesh_tifxyz', 'tifxyz'), ('vc_render', 'vc_render')]}
    # Full exports retain the whole bottom-up pool. Checkpoint-only exports
    # reuse the reviewed mesh; no second full-volume export is necessary.
    pool = layout.parent
    if not all((pool / name).is_file() for name in ('stage6_repaired.vmesh', 'stage6_repaired_chart.i32')):
        pool = layout
    seed = seed_layout(layout)
    raw, axis = absolute(job['raw_zarr']), absolute(job['exp']) / 'axis.csv'
    # the scroll's configured annotator base (2026-10-16, user: "it should pull from the actual base used"): never the
    # vc config template's model (G12k), which is not what the annotator inks this scroll with
    sys.path.insert(0, str(ROOT / 'scripts' / 'ink'))
    import readerv2_annotate as A
    base = A.base_spec(job['scroll'])
    btag = re.sub(r'[^A-Za-z0-9_.-]+', '_', (base.get('label') or 'base').split(' (')[0]).strip('_') or 'base'
    for path in (raw, axis, absolute(base['checkpoint'])):
        if not path.exists():
            raise FileNotFoundError(f'Close-up input is missing: {path}')
    s3 = ('s3://' + parsed.netloc.removesuffix('.s3.amazonaws.com') + parsed.path
          if parsed.scheme == 'https' and parsed.netloc.endswith('.s3.amazonaws.com') else url)
    result = dict(name=job['id'], layout=str(seed), pool=[str(pool)], raw=str(raw), axis=str(axis),
                voxel_um=job['voxel_um'], z_top_to_bottom=bool(job.get('z_top_to_bottom', True)),
                volume_id=match.group(1), s3=s3, job_dir=job['exp'], grow_px=256, passes=6, min_gain=0.01,
                tools=tools, model=dict(tag=btag, path=base['checkpoint'], label=base.get('label') or btag,
                                        sha256=base.get('sha256')),
                pool_scope='whole assembly' if pool != layout else 'reviewed exported charts')
    for key in ('fiber_fields', 'fiber_archives', 'fiber_bundles'):
        if job.get(key) is not None:
            result[key] = deepcopy(job[key])
    return result
