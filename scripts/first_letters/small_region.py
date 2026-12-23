"""A local geometry workflow. The full reference jobs and their validation stay immutable."""
import csv
import itertools
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from uuid import uuid4
from zipfile import ZipFile

import reconstruct_scroll as ref

SAMPLE = ref.ROOT / 'examples/first_mesh/tiles.zip'
DIGEST = '05512499c84c1312da6f41b00d27c345a8055aa60fba68dcdde1a5667d5aaec8'
BOX = [11904, 12032, 3840, 3968, 4864, 5120]
UNITS = ('Z0', 'Z1', 'Y0', 'Y1', 'X0', 'X1')


def configure(parser, demo):
    parser.add_argument('--out', type=Path, required=not demo, help='new output directory')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--plan', action='store_true', help='check inputs without building or writing')
    parser.add_argument('--no-build', action='store_true', help='require previously registered executables')
    parser.add_argument('--no-stitch', action='store_true', help='omit tile stitching for a comparison')
    if demo:
        parser.set_defaults(scroll='PHerc0343', box=BOX, mode='tiles', axis=None, pitch=None,
                            grid=None, zarr=None, ct=None, voxel_um=8.64, threshold=None)
        return
    parser.add_argument('--scroll', required=True, help='PHerc0343, PHerc0211, or a custom scan ID with --axis and --pitch')
    parser.add_argument('--box', type=int, nargs=6, metavar=UNITS, required=True, help='level-0 bounds, end exclusive')
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument('--grid', type=Path, help='directory containing cubes_PRED')
    sources.add_argument('--zarr', type=Path, help='local level-0 surface predictions, Z Y X')
    parser.add_argument('--ct', type=Path, help='matching local level-0 CT Zarr for scan overlays')
    parser.add_argument('--voxel-um', type=float, required=True)
    parser.add_argument('--threshold', type=float, help='required cutoff for probability Zarr in [0,1]')
    parser.add_argument('--axis', type=Path, help='Z_l0,y_l0,x_l0 calibration CSV')
    parser.add_argument('--pitch', type=float, help='distance between turns in voxels')
    parser.add_argument('--mode', choices=('binary', 'untangle', 'tiles', 'stitched'), default='binary',
                        help='binary masks, run the untangler, two adjacent edge cubes, or already stitched labels')


def cubes(box):
    for z, y, x in itertools.product(*(range(lo, hi, 128) for lo, hi in zip(box[::2], box[1::2]))):
        yield f'z{z:05}_y{y:05}_x{x:05}.tif', (z,y,x)


def open_volume(path, box, voxel_um=None):
    import zarr
    store = zarr.open(str(path), mode='r')
    if hasattr(store, 'keys'):
        attrs = (store.attrs.get('multiscales') or [{}])[0]
        axes = attrs.get('axes', [])
        if axes and [a if isinstance(a, str) else a['name'] for a in axes] != ['z','y','x']:
            raise ValueError('Expected level-0 Z, Y, X axes')
        for dataset in attrs.get('datasets', []):
            if str(dataset.get('path')) != '0':
                continue
            for tr in dataset.get('coordinateTransformations', []):
                if tr.get('type') == 'translation' and any(tr.get('translation', [])):
                    raise ValueError('Use an origin-aligned level-0 Zarr')
                if tr.get('type') == 'scale' and axes and voxel_um:
                    scales = tr.get('scale', [])
                    if len(scales)!=3 or any(s<=0 or not math.isfinite(s) for s in scales):
                        raise ValueError('Expected three positive level-0 scales')
                    for axis,scale in zip(axes,scales):
                        unit = axis.get('unit') if isinstance(axis,dict) else None
                        factor = {'micrometer':1,'µm':1,'um':1,'nanometer':.001,'millimeter':1000}.get(unit)
                        if factor and not math.isclose(scale*factor,voxel_um,abs_tol=.001):
                            raise ValueError('OME-Zarr level-0 spacing differs from --voxel-um')
        store = store['0']
    if len(store.shape) != 3 or any(b > size for b, size in zip(box[1::2], store.shape)):
        raise ValueError(f'{path} does not cover these level-0 Z Y X coordinates')
    return store


def validate(args):
    b = args.box
    if not 1 <= args.threads <= 32:
        raise ValueError('Choose 1–32 threads')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}', args.scroll):
        raise ValueError('Expected a simple scan ID')
    if any(not (0 <= lo < hi <= 100000) or lo % 128 or hi % 128 for lo, hi in zip(b[::2], b[1::2])):
        raise ValueError('Each interval must increase and use nonnegative multiples of 128 below 100000')
    shape = [(hi-lo)//128 for lo,hi in zip(b[::2], b[1::2])]
    if max(shape) > 12:
        raise ValueError('Use the full reference workflow for boxes wider than the 12-cube single window')
    n = math.prod(shape)
    if args.no_stitch and args.mode != 'tiles':
        raise ValueError('--no-stitch needs two adjacent tiled predictions')
    if args.mode == 'tiles' and n != 2:
        raise ValueError('Use two adjacent cubes on opposite sides of an original tile face')
    template = ref.read(ref.CASES['PHERC0343'])
    if (args.axis is None) != (args.pitch is None):
        raise ValueError('Supply both --axis and --pitch')
    name = args.scroll.upper()
    if not math.isfinite(args.voxel_um) or args.voxel_um <= 0:
        raise ValueError('Expected positive finite voxel spacing')
    if args.axis is None:
        if name not in ref.CASES:
            raise ValueError('Supply --axis and --pitch for this scan')
        job = ref.read(ref.CASES[name])
        p = job['priors']
        if 'axis' not in p:
            raise ValueError('This profile has no frozen axis. Supply the measured --axis and --pitch')
        if not math.isclose(args.voxel_um, job['voxel_um'], abs_tol=0.0001):
            raise ValueError(f"Expected the {job['voxel_um']} µm scan")
        extent = job['box_l0_zyx']
        if any(lo < a or hi > z for lo,hi,a,z in zip(b[::2], b[1::2],extent[::2],extent[1::2])):
            raise ValueError('Box outside the calibrated region. Supply measured --axis and --pitch')
        axis, pitch = ref.PROFILES / p['axis'], p['wrap_pitch']
        center = p['umbilicus_yx_mid']
        template = job
    else:
        axis, pitch, center = args.axis.resolve(), args.pitch, None
    with axis.open(encoding='utf-8-sig') as f:
        header = next((s.strip() for s in f if s.strip() and not s.startswith('#')), '')
    if header.lower().replace(' ','') != 'z_l0,y_l0,x_l0':
        raise ValueError('Expected axis CSV header Z_l0,y_l0,x_l0')
    rows = ref.axis_rows(axis)
    if (not math.isfinite(pitch) or pitch <= 0 or len(rows) < 2 or rows[0][0] > b[0]+64
            or rows[-1][0] < b[1]-64 or any(a[0]>=c[0] for a,c in zip(rows,rows[1:]))
            or not all(math.isfinite(v) for row in rows for v in row)):
        raise ValueError('Check axis order, coverage, finite coordinates and positive pitch')
    if center is None:
        center = min(rows, key=lambda r: abs(r[0]-(b[0]+b[1])/2))[1:]
    if args.mode == 'untangle':
        if not 8.5 <= args.voxel_um <= 9.7:
            raise ValueError('The untangler is calibrated for coarse scans near 9 µm')
        if intersects_axis(rows,b):
            raise ValueError('Box includes the scroll axis. Use binary mode to avoid splitting the spiral')
    if args.threshold is not None and (args.zarr is None or not 0 < args.threshold <= 1):
        raise ValueError('--threshold requires a probability Zarr and a value in (0,1]')
    if args.zarr is not None and args.mode in ('stitched','tiles'):
        raise ValueError('Colored predictions require the original grid and sheet_colours.json')
    if args.action == 'demo':
        if ref.sha(SAMPLE) != DIGEST:
            raise ValueError('The example archive is missing or damaged. Re-extract the release')
    else:
        try:
            import numpy
            import tifffile
            if args.ct or args.zarr:
                import zarr
        except ImportError as e:
            raise ValueError('Install the optional inputs with python -m pip install numpy tifffile zarr') from e
        if args.grid:
            folder = args.grid.resolve() / 'cubes_PRED'
            missing = [f for f,_ in cubes(b) if not (folder/f).is_file()]
            if missing:
                raise ValueError(f'{len(missing)} missing predictions, starting with {folder/missing[0]}')
            marker = folder/'sheet_colours.json'
            if marker.exists() != (args.mode in ('stitched','tiles')):
                raise ValueError('Select a prediction mode matching the sheet_colours.json marker')
            if marker.exists() and args.mode not in ref.read(marker):
                raise ValueError('The grid marker and chosen mode disagree')
        else:
            source = open_volume(args.zarr, b, args.voxel_um)
            if args.threshold is None and source.dtype not in (numpy.dtype('bool'),numpy.dtype('uint8')):
                raise ValueError('Use a uint8 mask or supply --threshold for probabilities')
        if args.ct:
            open_volume(args.ct, b, args.voxel_um)
    out = (args.out or Path('output') / ('control' if args.no_stitch else 'first-mesh')).resolve()
    if out.exists():
        raise ValueError(f'{out} already exists. Pick a new --out directory')
    parent = next(d for d in out.parents if d.exists())
    free = shutil.disk_usage(parent).free
    if free < n*128**3:
        raise ValueError('Insufficient disk even for the input TIFF payload')
    summary = (f"{args.scroll} · {n} cubes · {args.mode} · pitch {pitch:g} vox · {args.threads} workers max. "
               f"Input payload {2*n} MiB. Free disk {free/2**30:.1f} GiB. "
               "Peak memory and intermediate storage depend on fragmentation.")
    if args.mode == 'untangle':
        estimate = 59*n/1728
        summary += f" Approximate untangler RAM {estimate:.1f} GiB plus overhead, based on the 12³ test."
        try:
            import psutil
            available = psutil.virtual_memory().available/2**30
            summary += f" Available RAM {available:.1f} GiB."
            if available < estimate:
                raise ValueError('This untangler estimate exceeds available RAM. Choose a smaller box')
        except ImportError:
            pass
    summary += ' Boundary cubes have no neighbours outside this crop. Inspect edges before use.'
    return dict(out=out, job=template, axis=axis, pitch=pitch, center=center, summary=summary)


def intersects_axis(rows, box):
    """Intersect piecewise-linear axis segments with the crop, including sparse samples."""
    for a,b in zip(rows,rows[1:]):
        near,far = 0.,1.
        for p,q,lo,hi in zip(a,b,box[::2],box[1::2]):
            if p==q:
                if not lo<=p<=hi:
                    near,far=1.,0.
                    break
            else:
                t0,t1=sorted(((lo-p)/(q-p),(hi-p)/(q-p)))
                near,far=max(near,t0),min(far,t1)
        if near<=far:
            return True
    return False


def prepare(args, work):
    folder = work / 'input/cubes_PRED'
    folder.mkdir(parents=True)
    if args.action == 'demo':
        with ZipFile(SAMPLE) as z:
            for name in [k for k,_ in cubes(BOX)] + ['sheet_colours.json']:
                (folder / name).write_bytes(z.read(name))
        return
    import numpy as np
    import tifffile
    zarr = open_volume(args.zarr, args.box) if args.zarr else None
    nonempty = False
    for name, loc in cubes(args.box):
        dst = folder / name
        if zarr is None:
            shutil.copyfile(args.grid / 'cubes_PRED' / name, dst)
            a = tifffile.imread(dst)
        else:
            a = np.asarray(zarr[tuple(slice(i,i+128) for i in loc)])
            if args.threshold is not None:
                if not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
                    raise ValueError('Thresholded values must be finite and in [0,1]')
                a = (a >= args.threshold).astype('uint8')
            if a.dtype == np.bool_:
                a = a.astype('uint8')
            tifffile.imwrite(dst, a, photometric='minisblack', metadata=None)
        if a.shape != (128,)*3 or a.dtype != np.uint8:
            raise ValueError(f'Expected 128³ uint8 at {name}. For probabilities use --threshold')
        if args.mode in ('binary','untangle') and not np.isin(a, [0,1,255]).all():
            raise ValueError(f'Expected binary masks at {name}. Check labels and threshold')
        nonempty |= bool(a.any())
    if not nonempty:
        raise ValueError('The selected region has no predicted surface')
    if args.mode == 'tiles':
        ref.save(folder/'sheet_colours.json', dict(policy='decouple_v1', stem_policy='whole',
                 tiles=dict(count=2, core_cubes=1, halo_cubes=1, class_colours=31)))
    if args.mode == 'stitched':
        shutil.copyfile(args.grid/'cubes_PRED/sheet_colours.json', folder/'sheet_colours.json')


def run_stage(work, name, command, threads, record):
    argv = list(map(str, command))
    try:
        import psutil
    except ImportError:
        psutil = None
    start = time.perf_counter()
    peak = None
    log = work / (name + '.log')
    with log.open('wb') as stream:
        process = subprocess.Popen(argv, cwd=work, env=dict(os.environ, OMP_NUM_THREADS=str(threads)),
                                   stdout=stream, stderr=subprocess.STDOUT)
        if psutil:
            while process.poll() is None:
                try:
                    root = psutil.Process(process.pid)
                    rss = sum(p.memory_info().rss for p in [root, *root.children(recursive=True)])
                    peak = max(peak or 0, rss)
                except psutil.Error:
                    pass
                try:
                    process.wait(timeout=0.1)
                except subprocess.TimeoutExpired:
                    pass
        rc = process.wait()
        if os.name == 'nt' and peak is None:
            # Windows retains the peak working set while the process handle is open.
            import ctypes
            class Counters(ctypes.Structure):
                _fields_ = [('size', ctypes.c_uint32), ('faults', ctypes.c_uint32),
                            ('peak', ctypes.c_size_t), ('rest', ctypes.c_size_t * 7)]
            counters = Counters()
            size = counters.size = ctypes.sizeof(counters)
            if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(int(process._handle)),
                                                        ctypes.byref(counters), size):
                peak = counters.peak
    kind = 'sampled_tree' if psutil else 'windows_process' if peak else 'unavailable'
    dt = time.perf_counter()-start
    record['steps'][name] = dict(argv=argv, seconds=dt, peak_rss_sample_bytes=peak, rss_method=kind, returncode=rc)
    ref.save(work/'receipt.json', record)
    if rc:
        raise RuntimeError(f'{name} failed ({rc}). See {log}')
    if not name.startswith('audit_'):
        print(f'{name:>10} {dt:7.2f} s', flush=True)
    return log


def commands(args, cfg, tools, work):
    job = cfg['job']
    job['box_l0_zyx'] = args.box
    axis = str(cfg['axis'])
    cy, cx = cfg['center']
    priors = dict(axis=axis, umbilicus_yx_mid=[cy,cx], wrap_pitch=cfg['pitch'])
    raw = work/'cubes_RAW'  # geometry-only branch, no raw argument for the ribbon exporter
    config = ref.read(ref.PROFILES / job['assembly_template'])
    config.pop('source_template_sha256', None)
    config['compute']['threads'] = args.threads
    config['raw_source']['path'] = str(raw)
    config['bake']['exe'] = str(tools['bake'])
    config['verdict'].update(umb_y=cy, umb_x=cx, pitch=cfg['pitch'], axis_table=axis)
    config['pose'] = {'axis_table': axis}
    config['pile_bbox'] = args.box
    ref.save(work/'assembly.json', config)
    cmds = ref.commands(job, tools, raw, work/'input', work, priors, args.threads)
    steps = {}
    grid = work/'input'
    if args.mode == 'untangle':
        # One window. A small crop has no tiled stitch pass.
        steps['decouple'] = [tools['decoupler'], grid, work/'decoupled', '--threads', args.threads]
        grid = work/'decoupled'
    if args.mode == 'tiles' and not args.no_stitch:
        cmds['stitch'][2] = grid
        steps['stitch'] = cmds['stitch']
        grid = work/'stitched'
    cmds['mesh'][1] = grid
    for k in ('mesh','inventory','assemble','review'):
        steps[k] = cmds[k]
    steps['export'] = [tools['tifxyz'], work/'review/stage6_repaired.vmesh', work/'segments',
                       '--prefix', args.scroll, '--top', 0, '--min-area', 0, '--native-grid',
                       '--uv-join', 4, '--seam-fill', 0, '--no-bridge']
    return steps


def execute(args, cfg, tools, digests):
    print(cfg['summary'], flush=True)
    work = cfg['out']
    work.mkdir(parents=True)
    record = dict(schema='sf-region-v1', status='incomplete', scroll=args.scroll, voxel_um=args.voxel_um,
                  box_l0_zyx=args.box, mode=args.mode, stitch=args.mode=='tiles' and not args.no_stitch,
                  pitch_vox=cfg['pitch'], axis_sha256=ref.sha(cfg['axis']), threshold=args.threshold,
                  threads=args.threads, engines=digests, steps={}, verified_surface=False)
    ref.save(work/'receipt.json', record)
    try:
        prepare(args, work)
        record['inputs'] = {p.name: ref.sha(p) for p in sorted((work/'input/cubes_PRED').iterdir())}
        steps = commands(args, cfg, tools, work)
        start = time.perf_counter()
        for key, cmd in steps.items():
            run_stage(work, key, cmd, args.threads, record)
            if key == 'mesh':
                with (work/'mesh/pipeline_summary.csv').open(newline='') as stream:
                    rows = list(csv.DictReader(stream))
                record['cubes'] = rows
                if not rows or any(int(row['exit_code']) != 0 for row in rows):
                    raise RuntimeError(f'Cube errors or refusals. See {work / "mesh.log"}')
        index_path = work/'segments/tifxyz_index.json'
        index = ref.read(index_path)
        pieces = index['pieces']
        if not pieces:
            raise RuntimeError(f'No exported segments. Inspect {work / "export.log"}')
        outputs, audits, kept = {}, {}, []
        record['rejected'] = []
        for piece in pieces:
            directory = work/'segments'/piece['dir']
            log = run_stage(work, 'audit_'+directory.name, [tools['tifxyz'],'--audit-grid',directory],
                            args.threads, record)
            row = json.loads(next(line for line in log.read_text(errors='replace').splitlines()
                                  if line.startswith('{') and 'bad_edges' in line))
            row.pop('source',None)
            if row['bad_edges'] or row['valid_before'] != piece['cells_filled']:
                raise RuntimeError(f'Grid audit failed. Inspect {log}')
            if not row['valid_before']:
                (work/'rejected').mkdir(exist_ok=True)
                directory.rename(work/'rejected'/directory.name)
                record['rejected'].append(dict(piece=piece, reason='no valid grid samples', audit=row))
                continue
            audits[directory.name] = row
            kept.append(piece)
            for filename in ('x.tif','y.tif','z.tif','meta.json','mask.tif'):
                outputs[directory.name+'/'+filename] = ref.sha(directory/filename)
        if record['rejected']:
            ref.save(work/'export_index.json', index)
            ref.save(index_path, dict(index, pieces=kept))
            print(f"Set aside {len(record['rejected'])} empty grids. See receipt.json and rejected/.")
        if not kept:
            raise RuntimeError('All exports were empty. See receipt.json and rejected/.')
        record.update(seconds=time.perf_counter()-start, audits=audits, output_sha256=outputs,
                      valid_points=sum(a['valid_before'] for a in audits.values()))
        if args.ct:
            from region_overlay import generate
            generate(work, open_volume(args.ct, args.box), args.box, kept)
            record['ct'] = str(args.ct.resolve())
        record['status'] = 'complete'
        print(f"{len(kept)} segments, {record['valid_points']:,} valid points. No flagged grid edges.")
        print(f"Geometry and checks took {record['seconds']:.1f} s. Review {work / 'segments'}")
    except Exception as exc:
        record['failure'] = str(exc)
        raise
    finally:
        ref.save(work/'receipt.json', record)


def publish(run, destination, prefix):
    """Stage generated patches in a fresh directory, never into verified geometry."""
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,48}',prefix):
        raise ValueError('Use an alphanumeric prefix with optional hyphens and underscores')
    destination = destination.resolve()
    if 'verified_patches' in [part.lower() for part in destination.parts] or destination.exists():
        raise ValueError('Choose a new unverified folder. Existing folders are never modified')
    receipt = ref.read(run/'receipt.json')
    if receipt.get('schema') != 'sf-region-v1' or receipt['status'] != 'complete' or not receipt['audits']:
        raise ValueError('Expected a successful region run with native audits')
    files = ('x.tif','y.tif','z.tif','mask.tif','meta.json')
    sources = []
    for segment, audit in receipt['audits'].items():
        if audit['bad_edges'] or not audit['valid_before'] or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]+', segment):
            raise ValueError('Invalid or failed segment')
        src = run/'segments'/segment
        for f in files:
            if ref.sha(src/f) != receipt['output_sha256'][segment+'/'+f]:
                raise ValueError(f'Changed segment {segment}/{f}')
        sources.append(src)
    destination.parent.mkdir(parents=True,exist_ok=True)
    stage = destination.parent / f'.staging-{uuid4().hex}'
    stage.mkdir()
    try:
        for i,src in enumerate(sources):
            dst = stage/f'{prefix}_{i:04}'
            dst.mkdir(parents=True)
            for f in files[:-1]:
                shutil.copyfile(src/f, dst/f)
            meta = ref.read(src/'meta.json')
            meta.update(uuid=dst.name, tags=['scrollfiesta','unverified'],
                        scrollfiesta=dict(source_segment=src.name, scan=receipt['scroll'],
                                          voxel_um=receipt['voxel_um'], verified=False))
            ref.save(dst/'meta.json',meta)
        if destination.exists():
            raise ValueError('Destination already exists')
        stage.rename(destination)
    except OSError as e:
        raise OSError(f'{e}. Inspect the unfinished copy at {stage}') from e
    print(f'Staged {len(sources)} unverified tifxyz segments at {destination}')
