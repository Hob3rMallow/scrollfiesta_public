"""Joint proposals for Global from a frozen assembly and a pre-completion seed.

The local completion engine resolves ambiguous paths between adjacent turns.
Its output is a proposal only. Never use the annotator's accepted/preview
surface as input, or its interpolated vertices as measured material.
"""
import os
from pathlib import Path
import subprocess

import numpy as np

from global_closeup import ROOT, engine_record, read, require, save, sha, storage, twin_digest, twin_matches, verify
from global_closeup_extract import chart_records, header


def check_source(fit, dest):
    source = read(fit / 'inputs.json')
    require(source['schema'] == 'global-closeup-input-v1', 'Expected an original Global fit')
    require('selective_cut' not in source, 'Selective cut slots cannot index the original mesh')
    for k, binding in source['bindings'].items():
        require(storage.identity(Path(source['physical'][k]).stat()) == binding, 'Source changed ' + k)
    for k, value in source['derived'].items():
        require(sha(fit/k) == value, 'Source partition changed ' + k)
    rec = engine_record('asm_ribbon')
    frozen = source['current_assembly_record']
    require(rec['sha256'] == frozen['sha256'] and twin_digest(rec) == twin_digest(frozen)
            and rec['chart_min_area_within10_fraction'] >= .90 and 'afgw8b' in rec['engine'], 'Wrong assembly pins')
    require(sha(ROOT / rec['path']) == rec['sha256'] and twin_matches(rec), 'Changed assembly engine')
    pool = storage.layout_reads(source['physical']['pool'])
    mesh = pool/'stage6_repaired.vmesh'
    require(mesh.samefile(source['physical']['mesh']) and
            (pool/'stage6_repaired_chart.i32').samefile(source['physical']['chart']), 'Different completion pool')
    verify(dict(source['physical'], chart_index=Path(str(mesh)+'.chartidx')), dest)
    return source, pool


def piece_box(source, piece):
    strip = read(source['physical']['strip'])
    require(0 <= piece < len(strip['piece_list']), 'Invalid seed piece')
    row = dict(zip(strip['piece_fields'], strip['piece_list'][piece]))
    return [row[k] for k in ('x0', 'y0', 'x1', 'y1')]


def make_seed(fit, piece, dest, threads):
    """Rebuild a fibre-framed piece from original strip data. No preview, request or live line mask."""
    import sys
    import tifffile
    from scipy.spatial import cKDTree
    source, _ = check_source(fit, dest)
    setup, files = source['original'], source['physical']
    runtime = Path(files['runtime'])
    # Native seed extraction, strip sampling and alignment use one pinned
    # workstation installation, including the original render receipt.
    previous = list(sys.path)
    sys.path.insert(0, str(runtime/'scripts/first_letters'))
    try:
        import closeup_seed
        import closeup_splice as cu
    finally:
        sys.path[:] = previous
    # Resolve the render receipt from the original intake, even if the old
    # sheet has been retired or has never had a workspace registration.
    volume = Path(files['volume']).parent
    require(volume.name.endswith('_layers.zarr'), 'Expected original layers volume')
    report = volume.with_name(volume.stem+'_report.json')
    render = read(report)
    if render.get('blocks'):
        render['blocks'] = [b for b in render['blocks'] if not str(b.get('k','')).startswith('cu:')]
    pins = {role: dict(record=engine_record(role, runtime))
            for role in ('ink_closeup','tifxyz','closeup_strip_turn','closeup_seed')}
    tools = {}
    for role in ('ink_closeup','tifxyz','closeup_strip_turn','closeup_seed'):
        pin = pins[role]['record']
        tools[role] = runtime / pin['path']
        require(sha(tools[role]) == pin['sha256'], 'Changed native seed tool ' + role)
    box = piece_box(source, piece)
    layout = storage.layout_reads(setup['layout'], seed=True)
    seed = closeup_seed.freeze(layout, dict(layers_report=str(report)))
    require(seed and seed['seed_engine']['sha256'] == pins['closeup_seed']['record']['sha256'],
            'Need the original rendered seed')
    verify(dict(tools, report=report, seed_mesh=seed['mesh'],seed_index=seed['index']), dest)
    dest.mkdir(parents=True, exist_ok=False)
    cropped = closeup_seed.prepare(seed, box, setup['grow_px'], dest/'layout')
    args = {k:setup[k] for k in ('raw','axis','voxel_um','z_top_to_bottom')}
    args.update(id='start', out_dir=str(dest), layout=str(cropped), seed_box=box, grow_px=setup['grow_px'],
                seed_all_pieces=True, complete_gaps=False)
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    def run(tool, *argv):
        subprocess.run([tools[tool], *argv], cwd=runtime, check=True, env=env)
    save(dest/'start.json',args)
    run('ink_closeup', dest/'start.json', '--stop-after', 'surface')
    run('tifxyz', dest/'start_surface.vmesh', dest/'input', '--prefix','seed','--top','1',
        '--min-area','100','--native-grid','--canvas')
    seg = dest/'input/seed_p000'
    x = np.stack([tifffile.imread(seg/f'{a}.tif').astype(np.float32) for a in 'xyz'], -1)
    ok = (x > -.5).all(-1) & (tifffile.imread(seg/'mask.tif') > 0)
    rr, cc, points, _ = cu.closeup_cells(x, ok)
    width, height = box[2]-box[0],box[3]-box[1]
    crop = [0,0,width,height]
    reg = dict(sheet=source['sheet'], fragments=[dict(piece=piece, source=box, crop=crop)])
    # Supply only this original fragment and its original render ledgers to
    # the reader's geometry sampler. Never consult mutable regions or labels.
    geometry = dest/'geometry'
    geometry.mkdir()
    save(geometry/'layers.json',render)
    save(geometry/'region.json',dict(reg,box=source['sheet'],layers_report=str(geometry/'layers.json')))
    save(geometry/'workspace.json',dict(regions=[dict(sheet=source['sheet'],dir=str(geometry))]))
    # As in the reader, every geometrically valid cell of a required piece
    # counts, including cells outside the old painted mask.
    xs,ys,_,orig,_ = cu.box_samples(geometry, reg, crop, [piece],
                                   valid=np.broadcast_to(False,(height,width)))
    d,i = cKDTree(points).query(orig, distance_upper_bound=cu.MATCH_VOX)
    hit = np.isfinite(d)
    matches = np.column_stack([cc[i[hit]],rr[i[hit]],xs[hit],ys[hit]]).astype('<f8')
    matches.tofile(dest/'matches.f64')
    save(dest/'turn.json', dict(seg=str(seg), matches=str(dest/'matches.f64'), count=len(matches),
                               out=str(dest/'aligned')))
    run('closeup_strip_turn', dest/'turn.json')
    args.update(id='seed', layout=str(layout), grow_px=0, surface_source=str(dest/'start'))
    save(dest/'seed.json', args)
    run('ink_closeup', dest/'seed.json','--reuv',dest/'aligned')
    save(dest/'origin.json', dict(fit=sha(fit/'inputs.json'), piece=piece, box=box, matches=len(matches),
                                 tools={k:sha(v) for k,v in tools.items()}))
    return dest/'seed'


def propose(fit, seed, piece, dest, threads):
    """Run the native local fitter, without creating an annotator request."""
    source, pool = check_source(fit, dest)
    setup = source['original']
    require(len(setup['pool']) == 1 and 1 <= threads <= 32, 'Expected one chart family and 1–32 threads')
    box = piece_box(source, piece)
    seed = storage.surface_reads(seed)
    report = read(str(seed)+'_surface_report.json')
    require(report['schema'] == 'ink-closeup-reuv-v1' and report['faces_flipped'] == 0, 'Need aligned seed')
    files = {k: Path(str(seed)+'_surface' + k) for k in ('.vmesh', '_chart.i32', '_attr.u8', '_report.json')}
    mesh = files['.vmesh']
    n, _ = header(mesh)
    labels = np.fromfile(files['_chart.i32'], '<i4')
    regions = np.fromfile(fit/'regions.i32', '<i4')
    require(len(labels) == n and labels.min() >= -1 and 0 <= labels.max() < len(regions)
            and np.all(regions[labels[labels >= 0]] >= 0), 'Unrecognised seed labels')
    pin = engine_record('ink_closeup')
    engine = Path(setup.get('tools',{}).get('ink_closeup',ROOT/pin['path'])).resolve(strict=True)
    require(sha(engine) == pin['sha256'], 'Different local solver')
    layout = storage.layout_reads(setup['layout'], seed=True)
    verify(dict(files, engine=engine, layout=layout), dest)
    job = {k:setup[k] for k in ('raw','axis','voxel_um','z_top_to_bottom')}
    job.update(layout=str(layout), seed_box=box, grow_px=0, complete_gaps=True, seed_all_pieces=True,
               candidate_sources=str(dest/'sources.json'), adopt_audit=True, search_margin_vox=setup['grow_px'],
               adopt=dict(rounds=3))
    command = dict(schema='ink-closeup-complete-chain-v2', base=str(dest), stem='proposal', source=str(seed),
                   passes=6, min_gain=.01, until_min_gain=True, relax_after_converged=True, keep_pass_meshes=False,
                   pass_config=job, summary=dict(path=str(dest/'summary.json'), area='proposal',
                   operation='align-closeup', seed_box=box))
    contract = dict(fit=str(fit.resolve()), inputs=sha(fit/'inputs.json'), piece=piece, box=box,
                    seed=str(seed), hashes={k:sha(p) for k,p in files.items()}, solver=pin['sha256'],
                    threads=threads, assembly=source['current_assembly_record'])
    dest.mkdir(parents=True, exist_ok=False)
    save(dest/'source.json', contract)
    save(dest/'sources.json', dict(sources=[dict(layout=str(pool))], skipped_optional=[]))
    save(dest/'proposal.json', command)
    subprocess.run([engine, dest/'proposal.json', '--complete-chain'], check=True,
                   env=dict(os.environ, OMP_NUM_THREADS=str(threads)))
    require(all(sha(p) == contract['hashes'][k] for k,p in files.items()), 'Seed changed during fit')
    save(dest/'complete.json', dict(contract=sha(dest/'source.json'), result=sha(dest/'summary.json')))
    save(dest/'ledger.json', ledger(dest))


def ledger(folder):
    """Bind every successful and rejected proposal to the local solver receipt."""
    complete = read(folder/'complete.json')
    require(sha(folder/'source.json') == complete['contract'] and sha(folder/'summary.json') == complete['result'],
            'Changed local proposal')
    config = read(folder/'proposal.json')
    paths = [folder/k for k in ('complete.json','proposal.json','sources.json')]
    steps = read(folder/'summary.json')['passes']
    require(steps and config['stem'] == 'proposal' and config['pass_config']['adopt_audit'],
            'Need a complete local adoption audit')
    for j, row in enumerate(steps,1):
        base = folder/f'grow{j}'
        report = base/f'proposal_grow{j}_surface_report.json'
        require(row['k']==j and row['adopted']==read(report)['adopt']['charts'], 'Missing adoption report')
        paths.append(report)
        paths.extend(sorted(base.glob('proposal_grow*_adopt_pool0_round*.csv')))
    return {k.relative_to(folder).as_posix():sha(k) for k in paths}


def verify_seed(proposal, seed, inputs, pool):
    """A resumed solve must start at exactly the same original unexpanded grid.

    Rebuilding a strip transform can round a double UV differently. The fitter
    stores that observation as float. Require bitwise equal inputs at that precision.
    """
    c = read(proposal/'source.json')
    spec = read(proposal/'proposal.json')
    start = storage.surface_reads(c['seed'])
    def path(stem, suffix):
        return Path(str(stem)+'_surface'+suffix)
    pin = engine_record('ink_closeup')
    require(c['solver']==pin['sha256'] and c['assembly']==inputs['current_assembly_record']
            and spec['source']==c['seed'] and spec['pass_config']['seed_box']==c['box']
            and read(proposal/'sources.json')['sources']==[dict(layout=str(pool))],
            'Different solver, seed or pool')
    files = {key:path(start,key) for key in c['hashes']}
    verify(files, proposal, report_only=True)
    require(all(sha(file)==c['hashes'][key] for key,file in files.items()), 'Changed proposal seed')
    for ext in ('_attr.u8','_chart.i32'):
        require(sha(path(seed,ext))==c['hashes'][ext], 'Seed labels differ')
    a,b = (path(stem,'.vmesh') for stem in (seed,start))
    n,f = header(a)
    require(header(b)==(n,f), 'Seed size changed')
    for dtype,pos,shape in [('<f4',64,(n,3)),('<f8',64+12*n,(n,2)),('<i4',64+28*n,(f,3))]:
        x,y = (np.memmap(k,dtype,'r',pos,shape) for k in (a,b))
        if dtype=='<f8':
            x,y = x.astype('f4'),y.astype('f4')
        require(np.array_equal(x,y), 'Different scanner frame, UV or seed topology')


LINKS = np.dtype([(k,'<i4' if i < 3 else '<f4') for i,k in enumerate(
    'a b samples span rms gap offset cosine angle ax ay bx by'.split())])
POSES = np.dtype([('chart','<i4'), ('part','<i4'), ('rotation','<c16'), ('center','<c16')])


def as_complex(x):
    return x[...,0] + 1j*x[...,1]


def source_geometry(pool, regions):
    path = pool / 'stage6_repaired.vmesh'
    nv, nf = header(path)
    idx = chart_records(path, nv, nf)
    labels = idx['id']
    require(labels.min() >= 0 and labels.max() < len(regions)
            and len(np.unique(labels)) == len(labels) == int((regions >= 0).sum())
            and np.all(regions[labels] >= 0), 'Expected one indexed run per original chart')
    refs = np.full(len(regions), -1, '<i4')
    refs[labels] = np.arange(len(labels), dtype='<i4')
    xyz = np.memmap(path, '<f4','r', 64, (nv,3))
    uv = np.memmap(path, '<f8','r', 64+12*nv, (nv,2))
    return idx, refs, xyz, uv


def seed_poses(stem, regions, geo):
    """Obtain rigid frames per measured source chart on the fibre-corrected seed."""
    from scipy.spatial import cKDTree
    idx, refs, xyz, uv = geo
    stem = storage.surface_reads(stem)
    mesh = Path(str(stem)+'_surface.vmesh')
    n, _ = header(mesh)
    x = np.memmap(mesh,'<f4','r',64,(n,3))
    q = np.memmap(mesh,'<f8','r',64+12*n,(n,2))
    labels = np.fromfile(str(stem)+'_surface_chart.i32', '<i4')
    require(n == len(labels) and labels.min() >= -1 and 0 <= labels.max() < len(regions)
            and np.all(regions[labels[labels >= 0]] >= 0), 'Missing seed chart')
    live = np.flatnonzero(labels >= 0)
    owners, counts = np.unique(regions[labels[live]], return_counts=True)
    key = int(owners[counts.argmax()])
    original = np.flatnonzero(np.isin(regions, owners))
    tree = cKDTree(x[live])
    pairs = []
    for chart in original:
        r = idx[refs[chart]]
        take = slice(r['v0'],r['v1'])
        p = xyz[take]
        # The seed has a dense 2-voxel grid. A source vertex is located by
        # its closest measured neighbour. Robustly discard other turns.
        d, j = tree.query(p)
        src = as_complex(uv[take] - (r['hi']+r['lo'])*.5)
        dst = as_complex(q[live[j]])
        good = d <= 3.
        for _ in range(3):
            if good.sum() < 3:
                break
            s, t = src[good], dst[good]
            a, b = s.mean(), t.mean()
            z = np.vdot(s-a, t-b)
            if abs(z) < 1.e-6:
                break
            rot = z / abs(z)
            center = b - rot*a
            error = np.abs(dst-rot*src-center)
            updated = good & (error <= 4)
            if np.array_equal(updated, good):
                pairs.append((int(chart), rot, center, int(good.sum()), 0))
                break
            good = updated
    require(pairs, 'Seed has no verifiable registration')
    return key, pairs


def local_poses(folder, regions, geo, count=None, *, extensions=()):
    """Recover absolute chart frames without sampling the proposal mesh.

    Admission records contain the rotation and the bounds of the transformed
    vertices, including vertex support discarded during split handling. The
    midpoint of these bounds need not be the transformed chart centre.
    """
    import csv
    contract = read(folder/'source.json')
    if count is None:
        require(read(folder/'ledger.json') == ledger(folder), 'Changed local adoption ledger')
        count = len(read(folder/'summary.json')['passes'])
    idx, refs, xyz, uv = geo
    seed, frames = seed_poses(contract['seed'], regions, geo)
    poses = {k:(rot,center,n,j) for k,rot,center,n,j in frames}
    shift = 0j
    stats = dict(seed_charts=len(poses), events=0, reflected=0, repeated=0, split=0, cropped=0)
    for j in range(1, count+1):
        step = folder/f'grow{j}'
        report = read(step/f'proposal_grow{j}_surface_report.json')
        delta = complex(*report['uv_translation'])
        require(report['schema'] == 'ink-closeup-completion-v1' and
                report['frame'] == 'source UV retained; integer translation only', 'Unsupported completion frame')
        acquired = 0
        for fn in sorted(step.glob('proposal_grow*_adopt_pool0_round*.csv')):
            with fn.open(newline='') as f:
                for row in csv.DictReader(f):
                    if row['reason'] != '5':
                        continue
                    acquired += 1
                    chart = int(row['source_chart'])
                    require(0 <= chart < len(refs) and refs[chart] >= 0, 'Unassigned chart in proposal')
                    if int(row['reflect']):
                        stats['reflected'] += 1
                        continue
                    if int(row['split_dropped_faces']):
                        # The local placement qualified a fragment. Expanding
                        # it to a whole chart can sever an earlier good seam.
                        # Reconsider only after checking the full footprint.
                        stats['split'] += 1
                        if extensions is not None and chart not in extensions:
                            continue
                    n = int(row['corr'])
                    if chart in poses:
                        stats['repeated'] += 1
                        if not poses[chart][3] or poses[chart][2] >= n:
                            continue
                    r = idx[refs[chart]]
                    rot = np.exp(1j*np.deg2rad(float(row['theta_deg'])))
                    vertices = as_complex(uv[r['v0']:r['v1']] - (r['hi']+r['lo'])*.5)*rot
                    lo, hi = (complex(float(row['u_'+end]),float(row['v_'+end])) for end in ('min','max'))
                    size = complex(np.ptp(vertices.real), np.ptp(vertices.imag))
                    if abs(hi-lo-size) >= .02:
                        # A search window can trim a chart. Its surviving
                        # bounds do not identify the full chart translation.
                        stats['cropped'] += 1
                        continue
                    mid = complex(vertices.real.min(),vertices.imag.min()) + size*.5
                    # The fitter reports placements before rebasing this
                    # pass. Only translations of earlier grids apply.
                    center = (hi+lo)*.5 - mid - shift
                    poses[chart] = rot,center,n,j
        require(acquired == report['adopt']['charts'], 'Incomplete local adoption ledger')
        shift += delta
        stats['events'] += acquired
    return seed, poses, stats


def reconcile(poses, links, regions):
    """Fit the contact graph against the fibre frame, with robust, bounded
    per-chart rotations. No path may place a distant turn on this page just
    because it has a strong physical contact. Return one pose per chart.
    """
    from scipy import sparse
    from scipy.sparse.linalg import spsolve
    keys = np.asarray(sorted(poses), '<i4')
    require(len(keys) > 1 and keys[0] >= 0 and keys[-1] < len(regions), 'Invalid chart selection')
    n = len(keys)
    inv = np.full(len(regions), -1, '<i4')
    inv[keys] = np.arange(n)
    for col in ('a','b'):
        require(links[col].min() >= 0 and links[col].max() < len(inv), 'Contact chart outside family')
    active = (inv[links['a']] >= 0) & (inv[links['b']] >= 0)
    e = links[active]
    a, b = inv[e['a']], inv[e['b']]
    initial = np.array([poses[k][:2] for k in keys], np.complex128)
    rotation, center = initial.T.copy()
    require(np.isfinite(initial).all() and np.all(np.abs(np.abs(rotation)-1) < 1e-8), 'Invalid local pose')
    la = e['ax'].astype(float) + 1j*e['ay']
    lb = e['bx'].astype(float) + 1j*e['by']
    # Each chart's tangent frames agree at its physical seam midpoint.
    def gap():
        return center[a] + rotation[a]*la - center[b] - rotation[b]*lb
    dist = np.abs(gap())
    good = (dist <= 4.5) & (e['rms'] <= 1.5) & (e['cosine'] >= .94) & (e['offset'] <= .9)
    require(np.count_nonzero(good & (regions[keys[a]] != regions[keys[b]])) >= 2,
            'No supported inter-region contacts in this frame')
    a,b,la,lb,e = (x[good] for x in (a,b,la,lb,e))
    m = len(e)
    weight = np.clip(e['samples']/10., .2, 3.) / (1 + e['rms']**2 + 4*e['offset']**2)
    length = np.minimum(36., e['span']/np.sqrt(12.))
    phase = np.exp(1j*e['angle'].astype(float))
    r = np.arange(m)
    unit = np.ones(m)
    diff = sparse.csr_matrix((np.r_[unit,-unit],(np.r_[r,r],np.r_[a,b])),shape=(m,n))
    zero = sparse.csr_matrix((m,n))
    def both(x,y):
        return sparse.csr_matrix((np.r_[x,-y],(np.r_[r,r],np.r_[a,b])),shape=(m,n))
    anchor = np.array([1.0 if poses[k][3] == 0 else .4 for k in keys])
    penalty = np.r_[anchor,anchor,32*anchor+7]**2
    before = np.abs(gap())
    for _ in range(4):
        u, v = rotation[a]*la, rotation[b]*lb
        g = gap()
        angle = np.angle(rotation[a]*phase*np.conj(rotation[b]))
        # Linearise the SO(2) rotations at the current pose. Long seams
        # constrain angle better than a short point-like contact.
        residual = np.r_[g.real,g.imag,angle*length]
        jac = sparse.bmat([[diff,zero,both(-u.imag,-v.imag)],
                           [zero,diff,both(u.real,v.real)],
                           [zero,zero,diff.multiply(length[:,None])]],format='csr')
        w = np.tile(weight / np.sqrt(1. + np.abs(g)**2 + (angle*length)**2),3)
        jt = jac.T.multiply(w).tocsr()
        dc = center - initial[:,1]
        d = np.r_[dc.real, dc.imag, np.angle(rotation*np.conj(initial[:,0]))]
        update = spsolve(jt@jac + sparse.diags(penalty), -jt@residual-penalty*d)
        x,y,phi = np.split(d+update,3)
        t = x+1j*y
        center = initial[:,1]+t/np.maximum(1.,np.abs(t)/2.)
        rotation = initial[:,0]*np.exp(1j*np.clip(phi,-.035,.035))
    after = np.abs(gap())
    require(np.isfinite(after).all(), 'Non-finite joint fit')
    diagnostics = dict(candidate_contacts=int(active.sum()), used=m, different_regions=int(np.sum(
        regions[keys[a]] != regions[keys[b]])), median_before=float(np.median(before)),
        median_after=float(np.median(after)), p95_before=float(np.quantile(before,.95)),
        p95_after=float(np.quantile(after,.95)), max_center_shift=float(np.max(np.abs(center-initial[:,1]))))
    return keys, rotation, center, diagnostics


def plan_joint(source, proposal, contacts, out, piece, exe, passes=None, *, extensions=(), subset=None):
    """Assemble a disjoint placement proposal against the *pre-rim* owners."""
    import csv
    inputs, pool = check_source(source, out)
    contract = read(proposal/'source.json')
    require(contract['piece'] == piece and contract['box'] == piece_box(inputs, piece),
            'Different seed piece')
    original = Path(contract['fit'])
    require(contract['inputs'] == sha(original/'inputs.json'), 'Changed proposal source')
    base = read(original/'inputs.json')
    require(all(inputs[k] == base[k] for k in ('sheet','scan','hashes')) and
            all(inputs['bindings'][name] == base['bindings'][name] for name in ('chart','mesh')) and
            all(inputs['derived'][name] == base['derived'][name] for name in ('regions.i32','strips.i32')),
            'Different original source')
    require(not (source/'active/trace.path').exists(), 'Join charts before scan extension')
    require(contacts.stat().st_size > 0 and contacts.stat().st_size % LINKS.itemsize == 0,
            'Incomplete source contacts')
    regions = np.fromfile(source/'regions.i32', '<i4')
    owners = np.fromfile(source/'active/parts.i32', '<i4')
    require(owners.shape == regions.shape and np.array_equal(owners < 0,regions < 0), 'Incomplete prior partition')
    with (source/'active/placements.csv').open(newline='') as f:
        depth = {int(r['region']):int(r['depth']) for r in csv.DictReader(f)}
    geo = source_geometry(pool, regions)
    seed, poses, stats = local_poses(proposal, regions, geo, passes, extensions=extensions)
    allowed = {k:p for k,p in poses.items() if 0 <= depth[owners[k]] < 6}
    stats['at_limit'] = len(poses) - len(allowed)
    if subset is not None:
        # Retry a smaller hypothesis from the original measurements. Never
        # carry over a fitted pose, bridge, or patch from a rejected mesh.
        keys = set(subset)
        require(len(keys)>1 and len(keys)==len(subset) and keys.issubset(allowed),
                'Invalid chart subset for refit')
        stats['reserved_before_refit'] = len(allowed)-len(keys)
        allowed = {k:p for k,p in allowed.items() if k in keys}
    out.mkdir(parents=True,exist_ok=False)
    regions.tofile(out/'regions.i32')
    np.asarray(sorted(allowed),'<i4').tofile(out/'proposed.i32')
    subprocess.run([exe,'chart-check',pool,out], check=True)
    with (out/'rejected.csv').open(newline='') as f:
        rejected = [int(r['chart']) for r in csv.DictReader(f)]
    for k in rejected:
        del allowed[k]
    stats['outside_band'] = len(rejected)
    require(allowed and any(regions[k] == seed for k in allowed), 'No eligible seed at this depth')
    level = max(depth[owners[k]] for k in allowed)+1
    links = np.memmap(contacts, LINKS, 'r')
    ids, rot, center, quality = reconcile(allowed, links, regions)
    require(max(depth)+len(ids) < 2**28, 'Part ID overflow')
    move = np.empty(len(ids), POSES)
    move['chart'] = ids
    move['part'] = max(depth)+1+np.arange(len(ids))
    move['rotation'],move['center'] = rot,center
    move.tofile(out/'selected.bin')
    report = dict(source=str(source), inputs=sha(source/'inputs.json'), proposal=sha(proposal/'source.json'),
                  ledger=sha(proposal/'ledger.json') if passes is None else None,
                  contacts=sha(contacts), selected=sha(out/'selected.bin'), level=level, seed=int(seed),
                  piece=piece, stats=stats, quality=quality, charts=len(ids), regions=len(np.unique(regions[ids])),
                  partial_passes=passes)
    save(out/'plan.json',report)
    return report



def connected_report(folder, section, seed):
    """Measure genuine shared-edge connectivity in the exported section.
    Report point contacts and little islands separately from the main sheet."""
    import csv
    base = folder/'result'
    declared = read(base/'summary.json')
    require(declared['mesh_readback'] and declared['remaining_conflicts'] == 0, 'Unverified Global export')
    with (base/'sections.csv').open(newline='') as f:
        row, = (r for r in csv.DictReader(f) if int(r['region']) == section)
    v0,v1,f0,f1 = [int(row[k]) for k in ('v_begin','v_end','f_begin','f_end')]
    path = base/'global_surface.vmesh'
    nv,nf = header(path)
    require(0 <= v0 < v1 <= nv and 0 <= f0 < f1 <= nf, 'Missing joined mesh')
    faces = np.memmap(path,'<i4','r',64+28*nv+12*f0,(f1-f0,3))
    tags = np.memmap(base/'global_surface_chart.i32','<i4','r',4*v0,(v1-v0,))
    source = np.fromfile(folder/'regions.i32','<i4')
    labels = np.memmap(base/'global_surface_support.u8','u1','r',v0,(v1-v0,))
    roots = np.fromfile(folder/'joint_components.i32','<i4')
    require(len(roots)==len(faces) and roots.min()>=0 and roots.max()<len(roots) and
            np.array_equal(roots[roots],roots) and faces.min()>=v0 and faces.max()<v1 and
            tags.min()>=0 and tags.max()<len(source), 'Invalid component assignment')
    sizes = np.bincount(roots)
    group = source[tags]
    require(group.min()>=0 and seed in group, 'Unowned vertices or missing seed')
    hits = np.zeros(len(sizes), np.int64)
    for lo in range(0,len(faces),500000):
        tri = faces[lo:lo+500000]-v0
        weight = ((group[tri]==seed)&(labels[tri]==0)).sum(1)
        np.add.at(hits,roots[lo:lo+len(tri)],weight)
    main = int(hits.argmax())
    require(hits[main] > 0, 'Missing measured seed triangles')
    groups = np.bincount(group)
    contributions = np.zeros_like(groups)
    shared = np.zeros_like(groups)
    represented = np.zeros(len(tags),bool)
    mixed = measured = 0
    for lo in range(0,len(faces),500000):
        tri = faces[lo:lo+500000]
        ids = tri[roots[lo:lo+len(tri)]==main]-v0
        if not len(ids):
            continue
        represented[ids] = True
        all_measured = np.all(labels[ids]==0,axis=1)
        measured += int(all_measured.sum())
        owners = group[ids]
        different = (owners[:,0]!=owners[:,1]) | (owners[:,1]!=owners[:,2])
        mixed += int(different.sum())
        join = owners[different & all_measured & np.any(owners==seed,axis=1)]
        if len(join):
            np.add.at(shared,join.ravel(),1)
    np.add.at(contributions,group[represented],1)
    significant = np.flatnonzero(groups)
    by_group = [dict(region=int(k),vertices=int(groups[k]),on_seed=int(contributions[k]),
                     measured_contacts_to_seed=int(shared[k]) if k!=seed else 0)
                for k in significant[np.argsort(-groups[significant])]]
    result = dict(section=section, seed_region=seed, component=main, components=int((sizes>0).sum()),
                  faces=len(roots), connected_faces=int(sizes[main]), share=float(sizes[main]/len(roots)),
                  seed_vertices=int(groups[seed]), connected_seed_vertices=int(contributions[seed]),
                  vertices=v1-v0, connected_vertices=int(represented.sum()), connected_measured_faces=measured,
                  connected_mixed_faces=mixed, connected_source_charts=len(np.unique(tags[represented])),
                  connected_groups=int((contributions>0).sum()), groups=by_group)
    save(folder/'joint_connectivity.json', result)
    return result


def check_connected(report):
    """A successful graph fit alone does not authorize an ownership change."""
    require(report['connected_faces']*10 >= 9*report['faces'] and
            report['connected_seed_vertices']*10 >= 9*report['seed_vertices'] and
            report['connected_groups'] >= 2 and any(
                row['measured_contacts_to_seed'] >= 2 for row in report['groups']),
            'The measured seed still lacks an edge-connected joint')


def prepare_evidence(source, piece, out, exe, threads):
    inputs, pool = check_source(source, out)
    require(inputs.get('refinement',{}).get('context') and 'colours' in inputs['physical']
            and not (source/'active/trace.path').exists(), 'Need pre-extension fit with scan context')
    require(not out.exists(), 'Choose a new evidence directory')
    seed = make_seed(source, piece, out/'start', threads)
    contacts = out/'contacts.bin'
    subprocess.run([exe,'chart-contacts',pool,contacts,str(threads)], check=True)
    receipt = dict(inputs=sha(source/'inputs.json'),piece=piece,seed=str(seed),engine=sha(exe),
                   contacts=sha(contacts),index=sha(pool/'stage6_repaired.vmesh.chartidx'),
                   origin=sha(out/'start/origin.json'))
    save(out/'evidence.json',receipt)


def screen_extensions(whole, possible, pool):
    """A split admission suggests a pose, never a whole-chart entitlement.

    Compare each original vertex with the already connected portion of the
    whole-chart fit at its proposed UV. On a locally flat page the measured
    displacement is bounded by the sheet distance plus sampling error.
    An adjacent wrap breaks this bound even when normals are parallel.
    """
    import csv
    from scipy.spatial import cKDTree
    primary = np.fromfile(whole/'selected.bin',POSES)
    candidates = np.fromfile(possible/'selected.bin',POSES)
    extra = candidates[~np.isin(candidates['chart'],primary['chart'])]
    region = np.fromfile(whole/'regions.i32','<i4')
    idx,refs,x,uv = source_geometry(pool,region)
    mesh = whole/'result/global_surface.vmesh'
    n,f = header(mesh)
    xyz = np.memmap(mesh,'<f4','r',64,(n,3))
    grid = np.memmap(mesh,'<f8','r',64+12*n,(n,2))
    faces = np.memmap(mesh,'<i4','r',64+28*n,(f,3))
    labels = np.fromfile(whole/'joint_components.i32','<i4')
    main = read(whole/'joint_connectivity.json')['component']
    vertices = np.unique(faces[labels==main])
    with (whole/'result/sections.csv').open(newline='') as file:
        row, = csv.DictReader(file)
    offset = [float(row['origin_u']),float(row['origin_v'])]
    tree = cKDTree(grid[vertices]+offset,balanced_tree=False,compact_nodes=False)
    eligible = set()
    with (possible/'extension_check.csv').open('x',newline='') as file:
        audit = csv.writer(file)
        audit.writerow(['chart','vertices','near_sheet','incompatible','max_excess_vox'])
        for rec in extra:
            k = int(rec['chart'])
            r = idx[refs[k]]
            sl = slice(r['v0'],r['v1'])
            q = as_complex(uv[sl]-(r['lo']+r['hi'])*.5)*rec['rotation']+rec['center']
            d,j = tree.query(np.column_stack([q.real,q.imag]),distance_upper_bound=7.)
            near = np.isfinite(d)
            dist = np.linalg.norm(x[sl][near]-xyz[vertices[j[near]]],axis=1)
            excess = dist-d[near]
            bad = int(np.count_nonzero(excess>2.5))
            audit.writerow([k,len(q),near.sum(),bad,excess.max(initial=0.)])
            if not bad:
                eligible.add(k)
    return eligible


def preserves_joint(first, later):
    """Require a net measured gain without severing an existing branch."""
    if later['connected_faces'] <= first['connected_faces'] or (
            later['connected_measured_faces'] < first['connected_measured_faces']):
        return False
    after = {row['region']:row['on_seed'] for row in later['groups']}
    lost = sum(max(0,row['on_seed']-after.get(row['region'],0)) for row in first['groups'])
    return lost <= first['connected_vertices']*.01


def refit(source, piece, evidence, proposal, out, exe, threads, solver=None):
    import shutil
    from global_closeup_chart_partition import retain_connected
    inputs,pool = check_source(source, out)
    files = inputs['physical']
    receipt = read(evidence/'evidence.json')
    contacts = evidence/'contacts.bin'
    require(receipt['inputs']==sha(source/'inputs.json') and receipt['piece']==piece and
            receipt['engine']==sha(exe) and receipt['contacts']==sha(contacts) and
            receipt['index']==sha(pool/'stage6_repaired.vmesh.chartidx') and
            receipt['origin']==sha(evidence/'start/origin.json'), 'Wrong chart contact generation')
    context = Path(inputs['refinement']['context'])
    for k in ('support.idx','support.bin'):
        require((context/k).samefile(files['parent_'+k]), 'Different fitted observations')
    scans = [Path(files[k]) for k in ('colours','raw')]
    a,b = (read(scan/'0/.zarray') for scan in scans)
    require(a['shape']==b['shape'] and all(
        x['chunks']==[128]*3 and x['dtype']=='|u1' and x['compressor'] is None and
        x['dimension_separator']=='/' and x['order']=='C' for x in (a,b)), 'Unsupported scan volume')
    verify(dict(evidence=evidence,proposal=proposal,exe=exe),out)
    verify_seed(proposal,Path(receipt['seed']),inputs,pool)
    def run(command, *args):
        subprocess.run([exe,command,*map(str,args)],check=True,
                       env=dict(os.environ,OMP_NUM_THREADS=str(threads),VESUVIUS_CLOSEUP_CUDA_FIT='0'))
    params = read(files['strip'])['params']
    def recount(folder,section,seed):
        run('publish',folder,threads)
        run('measure-joint',folder,int(params['merge_gap_vox']),int(params['kibble_area_vox2']),threads,section)
        report = connected_report(folder,section,seed)
        print('Joint readback',{k:v for k,v in report.items() if k!='groups'},flush=True)
        return report
    def fit(folder,extensions=(),subset=None):
        core = folder/'fit'
        plan = plan_joint(source,proposal,contacts,core,piece,exe,extensions=extensions,subset=subset)
        print('Joint proposal',plan,flush=True)
        run('chart-refit',pool,core,plan['level'],inputs['grid_step'],context)
        for name in ('plan.json','selected.bin','regions.i32','chart_stretch.csv','rejected.csv'):
            shutil.copyfile(core/name,folder/name)
        run('chart-seams',core,folder,*scans,min(16,threads))
        section = int(np.fromfile(folder/'selected.bin',POSES,count=1)[0]['part'])
        return plan,recount(folder,section,plan['seed'])

    # These are competing proposals against the same original partition.
    # Only one may advance the ownership depth.
    winner = out/'whole'
    plan,first = fit(winner)
    decision = dict(whole=first['connected_faces'],eligible=0,selected='whole')
    if plan['stats']['split']:
        possible = out/'provisional'
        plan_joint(source,proposal,contacts,possible,piece,exe,extensions=None)
        eligible = screen_extensions(winner,possible,pool)
        decision['eligible'] = len(eligible)
        if eligible:
            alternative = out/'expanded'
            _,later = fit(alternative,eligible)
            decision['expanded'] = later['connected_faces']
            if preserves_joint(first,later) and later['share']>=.90:
                winner = alternative
                decision['selected'] = 'expanded'
    if solver is not None:
        import global_closeup_joint_reserve as guard
        verify(dict(solver=solver),out,report_only=True)
        # A failed connectedness check can propose a smaller refit. The
        # rejected mesh is never passed directly to the partition cutter.
        previous = read(winner/'joint_connectivity.json')
        regions = np.fromfile(source/'regions.i32','<i4')
        idx = source_geometry(pool,regions)[0]
        centres = np.zeros(len(regions),'<c16')
        centres[idx['id']] = as_complex((idx['lo']+idx['hi'])*.5)
        links = np.memmap(contacts,LINKS,'r')
        def check_poses(folder):
            poses = np.fromfile(folder/'selected.bin',POSES)
            pairs,_ = guard.conflicts(links,poses,regions,centres)
            return poses['chart'],pairs
        ids,pairs = check_poses(winner)
        decision.update(solver=sha(solver),broken=len(pairs))
        if len(pairs) or previous['share']<.90:
            section = previous['section']
            graph = guard.graphs(winner,{section})[section]
            subset = guard.refit_subset(graph,ids,regions,plan['seed'],pairs)
            extensions = eligible if decision['selected']=='expanded' else ()
            winner = out/'retry'
            _,fresh = fit(winner,extensions,subset)
            require(fresh['connected_measured_faces']>=.99*previous['connected_measured_faces'] and
                    fresh['connected_seed_vertices']>=.99*previous['connected_seed_vertices'],
                    'Refit lost too much of the measured sheet')
            require(not len(check_poses(winner)[1]),'Refit still has a broken source seam')
            decision.update(retry=fresh['connected_faces'],selected='retry')
        check_connected(read(winner/'joint_connectivity.json'))
    save(out/'decision.json',decision)
    print('Joint choice',decision,flush=True)
    section = retain_connected(source,winner,out)
    result = recount(out,section,plan['seed'])
    check_connected(result)
    if solver is not None:
        guard.check_export(solver,out,result,[],threads)
    save(out/'verified.json',fingerprint(out))


def fingerprint(out):
    return {name:sha(out/name) for name in ('selected.bin','plan.json','chart_stretch.csv','seams.csv',
            'joint_connectivity.json','active/sections.bin','active/parts.i32','active/placements.csv')}


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['evidence','propose','refit','transfer'])
    for name in ('source','out','exe','proposal','evidence','joint'):
        parser.add_argument('--'+name,type=Path,required=name in ('source','out','exe'))
    parser.add_argument('--piece',type=int,required=True)
    parser.add_argument('--solver',type=Path,help='Experimental seam retry and crossing audit on refit')
    parser.add_argument('--threads',type=int,choices=range(1,33),default=12)
    args = parser.parse_args()
    require(args.solver is None or args.stage=='refit','Use --solver on the refit stage')
    source = args.source.resolve(strict=True)
    out,exe = args.out.resolve(),args.exe.resolve(strict=True)
    piece = args.piece
    threads = args.threads
    if args.stage=='evidence':
        prepare_evidence(source,piece,out,exe,threads)
    elif args.stage=='propose':
        receipt = read(args.evidence/'evidence.json')
        require(receipt['inputs']==sha(source/'inputs.json') and receipt['piece']==piece,'Different seed')
        propose(source,Path(receipt['seed']),piece,out,threads)
    elif args.stage=='refit':
        refit(source,piece,args.evidence,args.proposal,out,exe,threads,args.solver)
    else:
        from global_closeup_chart_partition import transfer
        check_source(source,out)
        require(read(args.joint/'plan.json')['piece']==piece,'Wrong joint')
        print(transfer(source,args.joint,out),flush=True)


if __name__ == '__main__':
    main()
