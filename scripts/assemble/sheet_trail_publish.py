"""Materialize a separate sheet. Only verified additions and exclusions may change a column."""
from sheet_trail_render import *
from collections import defaultdict
import copy

def check_source(report,ledger):
    need('joined_repair' not in report and 'joined_repair' not in ledger,'recursive repair')
    volume=ssd(report['zarr'])/'0'
    meta=read(ssd(volume/'.zarray'))
    need(report['mask_storage']=='blocks' and meta['shape']==[21,ledger['source_h'],ledger['source_w']] and
         meta['chunks']==[21,128,128] and meta['dimension_separator']=='.' and meta['compressor'] is None
         and meta['dtype']=='|u1' and meta['order']=='C' and meta['fill_value']==0 and
         report['grid']['origin_uv']==[0,0] and report['grid']['step_uv']==[1,1],'unsupported source storage')
    side=ssd(str(report['mask'])+'.blocks.json')
    info=read(side)
    need(info['schema']=='sheet-block-mask-v1' and info['shape']==meta['shape'][1:] and
         len(info['blocks'])==len(report['blocks']),'mask layout')
    end=0
    for b,t in zip(report['blocks'],info['blocks']):
        need(b['col0']==t['col0']==end and t['shape']==b['mask_shape']
             and b['col1']-end==t['shape'][1],'block index')
        ssd(side.parent/t['path'])
        end=b['col1']
    need(end==ledger['source_w'] and ledger['covered_px']==report['complete_px'],'source coverage or width')
    return volume,side,info

def distribute(files,blocks):
    groups=defaultdict(list)
    starts=[b['col0'] for b in blocks]
    for p in files:
        with np.load(p) as d:
            idx=np.searchsorted(starts,d['u'],side='right')-1
            for k in np.unique(idx):
                need(0<=k<len(blocks),'render beyond sheet')
                groups[k].append(p)
    return groups

def additions(files,b,mask,pieces):
    # A protected region may be split into many strips. Never expand a strip's
    # address space, switch a tray into main, or replace a previously valid cell.
    saved=[]
    for p in files:
        with np.load(p) as d:
            u,v=d['u'],d['v']
            j=np.flatnonzero((u>=b['col0'])&(u<b['col1'])&(v>=0)&(v<len(mask)))
            if not len(j):continue
            ix=np.searchsorted(pieces[:,0],u[j],side='right')-1
            ok=(ix>=0)&(u[j]<pieces[ix,1])&(v[j]>=pieces[ix,2])&(v[j]<pieces[ix,3])
            ok &= mask[v[j],u[j]-b['col0']]==0
            j=j[ok]
            if len(j):
                saved.append((u[j],v[j],d['grade'][j],d['z'][j],ix[ok]))
    if not saved:return None
    u,v,grade,z,piece=map(np.concatenate,zip(*saved))
    # Duplicate addresses in a resumed render or across tile edges are a bug.
    need(len(np.unique((u.astype('i8')<<32)+v))==len(u),'duplicate repair cells')
    need((grade>=2).all() and (grade<=4).all() and z.any(1).all(),'invalid repair support')
    mask[v,u-b['col0']]=255
    return u,v,grade,z,piece

def overlay(volume,target,changed,u,v,z):
    chunk_id=(v.astype('i8')//128<<32)+u//128
    order=np.argsort(chunk_id)
    keys,starts=np.unique(chunk_id[order],return_index=True)
    for i,k in enumerate(keys):
        j=order[starts[i]:starts[i+1] if i+1<len(keys) else len(order)]
        name=f'0.{k>>32}.{k&0xffffffff}'
        # Adjacent blocks can share a partial final chunk. Resume always starts
        # with the original array, never with an earlier attempt's added pixels.
        src=(target if name in changed else volume)/name
        arr=np.fromfile(src,'u1').reshape(21,128,128) if src.exists() else np.zeros((21,128,128),'u1')
        arr[:,v[j]%128,u[j]%128]=z[j].T
        out=target/name
        tmp=target/(name+'.pending')
        arr.tofile(tmp)
        need(tmp.read_bytes()==arr.tobytes(),'changed chunk readback')
        tmp.replace(out)
        changed[name]=hashlib.sha256(arr).hexdigest()

def install_unchanged(volume,target,changed):
    count=0
    for src in volume.iterdir():
        if src.name in changed or src.name.startswith('.'):continue
        need(src.name.startswith('0.') and src.stat().st_size==21*128*128,'unsupported array entry')
        dst=target/src.name
        if not dst.exists():os.link(src,dst)
        need(dst.samefile(src),'unexpected existing destination')
        count+=1
        if count%50000==0:log('Verified original chunks',count)
    return count

def combine_columns(files,block,mask,pieces,volume,registrations):
    # Quarantined cells are already marked occupied. Only the remaining
    # addresses can be assigned, first to registered CT, then to native fill.
    from sheet_trail_prefill import install_columns
    placed,trace=install_columns(registrations,volume,block,mask,pieces)
    filled=additions(files,block,mask,pieces)
    if placed is None:return filled,trace
    if filled is None:return placed,trace
    return tuple(np.concatenate(pair) for pair in zip(placed,filled,strict=True)),trace

def publish(report,ledger,files,output,tag,identity,exclusions,registered=None,finish=None):
    need(('cracks' in identity)==(finish is not None),'missing or unexpected finish stage')
    report=copy.deepcopy(report)
    ledger=copy.deepcopy(ledger)
    volume,side,index=check_source(report,ledger)
    output.mkdir(exist_ok=True,parents=True)
    target=output/(tag+'_layers.zarr')/'0'
    target.mkdir(parents=True,exist_ok=True)
    need(ssd(target).drive==volume.drive and not target.samefile(volume),'separate SSD destination on source volume required')
    masks=output/'block_masks'
    masks.mkdir(exist_ok=True)
    groups=distribute(files,report['blocks'])
    pieces=np.array(ledger['piece_list'],dtype='i8')
    need((pieces[:-1,1]<=pieces[1:,0]).all(),'overlapping strips')
    totals=np.zeros(len(pieces),'i8')
    removed=np.zeros_like(totals)
    need(len(exclusions)==len(index['blocks']),'incomplete geometry checks')
    registrations=defaultdict(list)
    if registered is not None:
        from sheet_trail_prefill import registration_groups
        registrations=registration_groups(registered,report,pieces,side,exclusions,identity)
    evidence={}
    edits=output/'edits'
    edits.mkdir(exist_ok=True)
    counts=np.zeros(7,'i8')
    changed={}
    validations={}
    initial=report['complete_px']
    for i,(b,t) in enumerate(zip(report['blocks'],index['blocks'])):
        space(target,3)
        old=ssd(side.parent/t['path'])
        dest=masks/f'b{b["k"]:02d}.tif'
        mask=tifffile.imread(old,maxworkers=2)
        need(list(mask.shape)==t['shape'] and mask.dtype=='u1' and np.count_nonzero(mask)==b['complete_px'],'source block mask')
        # Reserve all contested locations before considering an addition. A
        # fill cannot claim a pixel just quarantined by this same transaction.
        with np.load(exclusions[i]) as flags:
            x,y,reason=flags['x'],flags['y'],flags['reason']
        need(((x>=0)&(x<mask.shape[1])&(y>=0)&(y<mask.shape[0])).all() and
             ((reason>0)&(reason<=3)).all(),'geometry exclusions')
        live=mask[y,x]>0
        mask[y,x]=255
        delta,trace=combine_columns(groups[i],b,mask,pieces,volume,registrations[i])
        if finish is not None:
            # Leave contested cells reserved until the very last addition.
            delta=finish.apply(i,mask,(x,y),pieces,volume,delta,trace,groups[i])
        mask[y,x]=0
        cut=x[live]+b['col0']
        cy=y[live]
        if delta is None and not len(cut):
            if not dest.exists():os.link(old,dest)
            need(dest.samefile(old),'old block identity')
        else:
            if len(cut):
                ix=np.searchsorted(pieces[:,0],cut,side='right')-1
                need(((ix>=0)&(cut<pieces[ix,1])&(cy>=pieces[ix,2])&(cy<pieces[ix,3])).all(),'excluded column outside strip')
                np.add.at(removed,ix,1)
                # Invalid voxels must not leak into inference on nearby valid pixels.
                overlay(volume,target,changed,cut,cy,np.zeros((len(cut),21),'u1'))
            u=v=grade=np.empty(0,'i4')
            if delta is not None:
                u,v,grade,z,ids=delta
                overlay(volume,target,changed,u,v,z)
                np.add.at(totals,ids,1)
                counts+=np.bincount(grade,minlength=len(counts))
                del z,ids,delta
            b.update(complete_px=b['complete_px']+len(u)-len(cut),added_px=len(u),excluded_px=len(cut))
            changes=edits/(dest.stem+'.npz')
            np.savez_compressed(changes,excluded_u=cut,excluded_v=cy,reason=reason[live],
                                added_u=u,added_v=v,grade=grade,**trace)
            evidence[changes.name]=sha(changes)
            tmp=dest.with_suffix('.pending.tif')
            tifffile.imwrite(tmp,mask,tile=(256,256),compression='zlib',maxworkers=2,metadata=None)
            need(np.array_equal(tifffile.imread(tmp,maxworkers=2),mask),'block mask readback')
            tmp.replace(dest)
            del u,v,grade
        need(np.count_nonzero(mask)==b['complete_px'],'mask conservation')
        del mask
        validations[dest.name]=sha(dest)
        t['path']=str(dest.relative_to(output))
        b['mask']=str(dest)
        if i%10==0:log('Block',i,'added',int(totals.sum()),'pixels')
    for p in (volume/'.zarray',volume.parent/'.zattrs',volume.parent/'.zgroup'):
        if p.exists():shutil.copyfile(p,target.parent/p.relative_to(volume.parent))
    links=install_unchanged(volume,target,changed)
    need(sum(1 for f in target.glob('0.*'))==links+len(changed),'unexpected chunks')
    mask_path=output/(tag+'_layers_mask.tif')
    meta=Path(str(mask_path)+'.blocks.json')
    save(meta,index)
    proof=output/'repair_verification.json'
    checks=dict(chunks=changed,masks=validations,edits=evidence,mask_index=sha(meta),array=sha(target/'.zarray'))
    if finish is not None:
        need(len(finish.proof)==2*len(report['blocks']) and counts[6]==finish.stats['count'],'incomplete crack pass')
        checks['cracks']=finish.proof
    save(proof,checks)
    n=int(totals.sum())
    excluded=int(removed.sum())
    net=totals-removed
    final=initial+n-excluded
    summary=dict(identity=identity,source_pixels=initial,added=n,excluded=excluded,net=n-excluded,
                 pieces_changed=int(((totals+removed)>0).sum()),pieces_filled=int((totals>0).sum()),
                 independent=int(counts[2]),inferred=int(counts[3]),shared=int(counts[4]),
                 verification=str(proof),proof_hash=sha(proof),unchanged_chunks=links)
    if finish is not None:
        summary.update(cracks=int(counts[6]),crack_sources=dict(finish.stats),filled=int(counts[2:5].sum()))
    if registered is not None:
        doc=read(registered)
        need(counts[1]==doc['total']['pixels'],'Missing registered CT')
        summary.update(registered=int(counts[1]),distinct_sources=doc['total']['unique'],
                       filled=int(counts[2:5].sum()),placements=len(doc['accepted']))
    need(n==counts.sum() and final==sum(b['complete_px'] for b in report['blocks']),'published count')
    for k in np.flatnonzero(net):
        row=ledger['piece_list'][k]
        row[4]+=int(net[k]);row[5]+=int(net[k])
        need(row[4]>=0 and row[5]>=0,'negative piece area')
    for field,tray in [('main_area_vox2',0),('tray_area_vox2',1)]:
        ledger[field]+=int(net[pieces[:,6]==tray].sum())
    ledger.update(covered_px=final,joined_repair=summary)
    report.update(complete_px=final,mask=str(mask_path),zarr=str(target.parent),chunks_written=links+len(changed),
                  joined_repair=summary,built_by='joined_sheet_trailfill',
                  verify_vs_render=dict(original_chunks=links,readback=len(changed)))
    ledger_path=output/(tag+'_plan.json')
    report_path=output/(tag+'_layers_report.json')
    save(ledger_path,ledger)
    save(report_path,report)
    return dict(report=str(report_path),ledger=str(ledger_path),report_hash=sha(report_path),ledger_hash=sha(ledger_path),
                **summary)

def verify(receipt):
    need(sha(ssd(receipt['report']))==receipt['report_hash'] and sha(ssd(receipt['ledger']))==receipt['ledger_hash']
         and sha(ssd(receipt['verification']))==receipt['proof_hash'],'modified output')
    proof=read(receipt['verification'])
    report=read(receipt['report'])
    volume=ssd(report['zarr'])/'0'
    side=ssd(str(report['mask'])+'.blocks.json')
    need(sha(side)==proof['mask_index'] and sha(volume/'.zarray')==proof['array'],'changed output index')
    for file,h in proof['masks'].items():need(sha(ssd(side.parent/'block_masks'/file))==h,'changed mask')
    for file,h in proof['edits'].items():need(sha(ssd(side.parent/'edits'/file))==h,'changed edit evidence')
    if 'cracks' in receipt['identity']:
        need(len(proof['cracks'])==2*len(report['blocks']) and
             receipt['crack_sources']['count']==receipt['cracks'] and
             receipt['added']==receipt.get('registered',0)+receipt['filled']+receipt['cracks'],'crack accounting')
        for file,h in proof['cracks'].items():
            need(sha(ssd(side.parent/'cracks'/file))==h,'changed crack evidence')
    for file,h in proof['chunks'].items():need(sha(volume/file)==h,'changed repair samples')
    need(sum(1 for f in volume.glob('0.*'))==report['chunks_written'],'missing CT chunks')
    return receipt
