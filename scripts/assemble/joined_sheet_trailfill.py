"""Registered, restartable post-join repair. Run from the pinned archive in a take-in."""
import argparse
import re
import concurrent.futures
from sheet_trail_publish import *
import sheet_trail_guard as geometry
from ink.workspace_lock import locked
import engine_audit
import joined_audit as take

ROLE='joined_sheet_trailfill'
ARCHIVE=Path(sys.argv[0]).resolve()
DLL=ARCHIVE.parent/'sheet_trail_grid.dll'
GUARD=ARCHIVE.parent/'sheet_trail_guard.dll'
# The initial signed index has the same on-disk representation below 2**31.
SIGNED_GRID='21a1ab671dc02a5a94436000eedf46e4983ae0476e6898ddd9589e28d3eb401b'

def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()

def engine(path,role=ROLE):
    result=engine_audit.resolve(role,run_spec=str(path) if path else False)
    ssd(result['path'])
    if role==ROLE:need(ARCHIVE.samefile(result['path']),'must invoke the pinned joined-sheet engine')
    return result

def pinned(plan,source):
    take.check_pins(plan)
    take.require_qualified_assembly(plan)
    need(sha(ssd(plan['job_config']))==plan['job_config_sha256'],'job changed')
    need(int(plan.get('grow_join_round_ceiling',6))<=6,'grow/join ceiling')
    for role,pin in read(POLICY)['roles'].items():
        need(engine(source,role)['sha256']==pin,role)
    return engine(source)['sha256']

def run_missing(c,workers):
    n=len(c.jobs)
    done=sum(1 for _ in c.folder.glob('*/*.json'))
    if n==done:return
    log('Continuing from',done,'of',n,'windows')
    def worker(k):
        subprocess.run([sys.executable,'-Bu',str(ARCHIVE),'windows',str(c.root),f'{k}/{workers}'],check=True)
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        list(pool.map(worker,range(workers)))

def once(path,document):
    if path.is_file():
        need(read(path)==document,('changed inputs',path))
    else:save(path,document)

def registration_pin(path,work):
    path=ssd(path)
    need(path.name=='evidence.json' and read(path)['schema']=='native-contact-evidence-v1',
         'Expected a frozen contact evidence manifest')
    return dict(path=str(path),sha256=sha(path),work=str(ssd(work)))

def before_fill(c,req,report,pin):
    """Install registered CT and face samples, then rebuild interior ownership and solve windows."""
    import sheet_trail_prefill as prefill
    import sheet_trail_registered as registered
    path=ssd(pin['path'])
    work=ssd(pin['work'])
    need(registration_pin(path,work)==pin and not work.samefile(c.root),'Stale or shared registration path')
    # The original geometry guard belongs to the unmodified source campaign.
    exclusions=geometry.masks(c,report,GUARD,c.root/'geometry')
    package=prefill.prepare(c,path.parent,req['report'],exclusions,work/'material')
    need(read(package)['binding']['evidence']==pin['sha256'],'Contact input changed')
    rec=registered.plan(c,package,work/'all')
    need(not rec['binding']['focus'],'A bounded run cannot supply a whole sheet')
    derived=registered.Registered(work/'all')
    link=dict(parent=c.key,evidence=pin['sha256'],package=sha(package),
              changed_windows=rec['recompute'],seeds=rec['material']['seeds'])
    return derived,exclusions,link

def prepare(req,plan,root,report,ledger):
    reuse=plan.get('joined_reimport')
    snapshot=root/'source.json'
    if reuse:
        snapshot=ssd(reuse['source_plan'])
        need(sha(snapshot)==reuse['source_hash'] and sha(req['report'])==reuse['report_hash']
             and sha(req['ledger'])==reuse['ledger_hash'],'source take-in changed')
    else:
        data=dict(plan,joined_inputs=dict(closeup=req['closeup'],inputs=dict(strip_ledger=req['ledger'],
            volume=str(Path(report['zarr'])/'0'),report=req['report'],mask=report['mask'])))
        for k in ('jobs','owner','revisions','claims','job_options','rev'):data.pop(k,None)
        once(snapshot,data)
    if not (root/'grid.json').is_file():grid(root,snapshot,DLL)
    doc=read(root/'grid.json')
    compatible=doc['tool']==SIGNED_GRID and 0<doc['face_ends'][-1]<2**31
    need(Path(doc['source_plan']).samefile(snapshot) and doc['plan_hash']==sha(snapshot)
         and (doc['tool']==sha(DLL) or compatible) and ssd(doc['review'])==ssd(plan['review_dir']),'index provenance')
    if not (root/'campaign.json').is_file():census(root)
    c=Campaign(root)
    run=c.run
    src=read(snapshot)
    need(run['source_hash']==sha(src['job_config'])==src['job_config_sha256']
         and run['sheet']==src['sheet'] and ssd(run['ledger'])==ssd(req['ledger'])
         and run['summary']['strips']==len(ledger['piece_list'])
         and run['assembly_pins']==plan.get('assembly_pins',run['assembly_pins']),'campaign identity')
    model=run.get('reader_model') or run['policy']['ink']
    need(req['closeup']['model']['sha256']==model['sha256']==sha(ssd(run['paths'][0])) and
         ssd(req['closeup']['raw'])==ssd(run['config']['raw']) and
         ssd(req['closeup']['layout'])==ssd(run['config']['layout']) and
         sha(req['closeup']['axis'])==sha(run['config']['axis'])==plan['axis_sha256'],'reader, scan, layout or axis changed')
    need(sha(root/'index.i32')==doc['index_hash'],'corrupt grid')
    # The first interactive close-up normally creates this index. A new
    # take-in runs repair before the first interactive close-up can exist.
    seed=ssd(storage.layout_reads(c.layout,seed=True))
    mesh=seed/'stage6_repaired.vmesh'
    index=seed/'stage6_repaired.vmesh.chartidx'
    if not index.is_file():
        need(mesh.samefile(c.sources[0].path),'inconsistent measurement pool')
        builder=plan['engines']['ink_closeup']
        need(sha(ssd(builder['path']))==builder['sha256'],'chart index engine')
        subprocess.run([builder['path'],'--build-index',mesh,seed/'stage6_repaired_chart.i32'],check=True)
    guard.chart_index(seed)
    return c

def ensure(path):
    from sheet_trail_finish import Finish,profile
    path=ssd(path)
    req=read(path)
    source=ssd(req['plan'])
    plan=read(source)
    registration=plan.get('registered_patches')
    need(req.get('registered_patches',registration)==registration,'Unexpected registration request')
    version=pinned(plan,source)
    reuse=plan.get('joined_reimport',{})
    out=path.parent
    root=Path(reuse.get('root',out/'joined_work')).resolve()
    root.mkdir(parents=True,exist_ok=True)
    ssd(root)
    with locked(root/'repair.lock',timeout=None):
        report=read(ssd(req['report']))
        ledger=read(ssd(req['ledger']))
        volume,side,index=check_source(report,ledger)
        need(ssd(out).drive==volume.drive,'destination volume')
        c=prepare(req,plan,root,report,ledger)
        job=read(plan['job_config'])
        need(job['id']==plan['id'] and job['exp']==plan['exp'],'job identity')
        claim=plan.get('claims',{}).get('intake',{})
        threads=int(claim.get('threads',4))
        exclusions=None
        if registration is not None:
            c,exclusions,link=before_fill(c,req,report,registration)
        run_missing(c,max(1,min(6,threads//2,(int(claim.get('mem_gb',48))-12)//16)))
        notes=receipts(c)
        renderer=engine(source,'vc_render')
        identity=dict(engine=version,shas=c.run['policy']['roles'],renderer=renderer['sha256'],
                      input_report=sha(req['report']),input_ledger=sha(req['ledger']),mask_index=sha(side),
                      campaign=c.key,windows=notes,source_sheet=c.run['sheet'],sheet=plan['sheet'],
                      pack_hash=sha(plan['job_config']),axis=plan['axis_sha256'])
        if registration is not None:identity['registration']=link
        identity['cracks']=profile(c,plan)
        key=digest(identity)
        ready=out/'joined_ready.json'
        if ready.is_file():
            result=read(ready)
            need(result['identity']==identity and result['engine']==version and result['sheet']==plan['sheet'],'stale publication')
            verify(result)
            log('Verified previously repaired sheet',result['sheet'],result['added'])
            return
        dest=out/('joined_'+key[:16])
        dest.mkdir(exist_ok=True)
        once(dest/'identity.json',identity)
        files=render_all(c,report,renderer['path'],dest/'samples',key,min(threads,8))
        if exclusions is None:exclusions=geometry.masks(c,report,GUARD,c.root/'geometry')
        finish=Finish(c,report,exclusions,renderer['path'],ARCHIVE.parent/'sheet_trail_faces.dll',min(threads,8),
                      identity['cracks'],dest)
        receipt=publish(report,ledger,files,dest,plan['box'].lower(),identity,exclusions,
                        registered=c.package if registration is not None else None,finish=finish)
        receipt.update(engine=version,sheet=plan['sheet'],work=str(c.root))
        verify(receipt)
        need(sha(req['report'])==identity['input_report'] and sha(req['ledger'])==identity['input_ledger'],'source changed')
        save(ready,receipt)
        log('Verified all sheets',c.run['summary'],'added pixels',receipt['added'],'pieces',receipt['pieces_changed'])

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    cmd=parser.add_subparsers(required=True,dest='command')
    p=cmd.add_parser('ensure')
    p.add_argument('request',type=Path)
    p=cmd.add_parser('windows')
    p.add_argument('work',type=Path)
    p.add_argument('selection')
    p=cmd.add_parser('verify')
    p.add_argument('receipt',type=Path)
    args=parser.parse_args()
    if args.command=='ensure':ensure(args.request)
    elif args.command=='windows':run_windows(args.work,args.selection)
    else:
        result=read(args.receipt)
        need(result['engine']==sha(ARCHIVE),'different engine')
        verify(result)
        log('Verified',result['sheet'])
if __name__=='__main__':main()
