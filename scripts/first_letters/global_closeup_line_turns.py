"""Measure a layout-only alternative on a published sheet's original masks."""
from argparse import ArgumentParser
from pathlib import Path
import os
import subprocess
from global_closeup import read,save,sha,require,verify,storage


def turns(ledger):
    keys=ledger['piece_fields']
    require(keys[:4]==['x0','x1','y0','y1'] and not ledger.get('piece_turns'),'Expected upright strip plan')
    sizes=[(p[1]-p[0],p[3]-p[2]) for p in ledger['piece_list']]
    height=max(min(w,h) for w,h in sizes)
    # Turn only pieces that would otherwise raise the limiting height.
    return height,[[i,90,0] for i,(w,h) in enumerate(sizes) if h>height]


def counts(ledger):
    li=ledger['line_fields'].index('tray')
    height=ledger['line_fields'].index('h')
    lines=ledger['line_list']
    require(max(a[height] for a in lines)*ledger['flow_width']<=ledger['max_line_pixels'],'Line budget exceeded')
    return dict(review_lines=sum(not a[li] for a in lines),tray_lines=sum(a[li] for a in lines),
                all_lines=len(lines),flow_width=ledger['flow_width'],tallest=max(a[height] for a in lines),
                split=ledger['split_main_pieces'],covered=ledger['covered_px'],pieces=ledger['pieces'],
                tray_pieces=ledger['tray_pieces'],tray_pixels=ledger['tray_area_vox2'])


def crosswalk(prior,trial,report):
    """Verify exact unsplit intervals and map 1-based displayed line numbers."""
    import csv
    require(prior['piece_list']==trial['piece_list'] and not prior.get('piece_turns') and
            prior['covered_px']==trial['covered_px'] and trial['max_line_pixels']==prior['max_line_pixels'],
            'Unrelated plans or already turned source')
    def lookup(plan):
        require(plan['fragment_fields']==['piece','line','sx0','sx1','sy0','sy1','dx'] and
                plan['line_fields']==['dy','h','tray'],'Unexpected strip schema')
        found={}
        for i,(k,line,x0,x1,y0,y1,dx) in enumerate(plan['fragment_list']):
            turn,flip=plan['piece_turns'][k] if 'piece_turns' in plan else (0,0)
            if 'fragment_turns' in plan:
                require(plan['fragment_turns'][i]==[turn,flip],'Inconsistent turn')
            require(turn in (0,90) and not flip,'Unexpected orientation')
            w,h=(x1-x0,y1-y0) if not turn else (y1-y0,x1-x0)
            require(0<=dx and dx+w<=plan['flow_width'] and h<=plan['line_list'][line][1] and
                    plan['piece_list'][k][-1]==plan['line_list'][line][2],'Invalid fragment bounds')
            found.setdefault(k,[]).append((x0,x1,y0,y1,line+1,dx,w,h,turn))
        require(len(found)==plan['pieces'],'Missing pieces')
        for k,items in found.items():
            pos=plan['piece_list'][k][0]
            for f in sorted(items):
                require(f[0]==pos and f[1]>pos,'Gap or duplicate in strip')
                pos=f[1]
            require(pos==plan['piece_list'][k][1],'Truncated strip')
        return found
    a,b=lookup(prior),lookup(trial)
    with report.open('x',newline='',encoding='utf-8') as file:
        w=csv.writer(file)
        w.writerow(['piece','source_x0','source_x1','old_line','old_dx','new_line','new_dx','rotation_degrees','covered_pixels'])
        for k,p in enumerate(prior['piece_list']):
            if p[-1]:continue
            for u in a[k]:
                for v in b[k]:
                    lo=max(u[0],v[0])
                    hi=min(u[1],v[1])
                    if lo>=hi:continue
                    whole=lo==p[0] and hi==p[1]
                    w.writerow([k,lo,hi,u[4],u[5]+lo-u[0],v[4],v[5]+lo-v[0],v[-1],p[4] if whole else ''])


def run(job,out,threads):
    original=read(job/'plan.json')
    layout=Path(original['review_dir']).resolve(strict=True)
    config=Path(original['job_config'])
    require(sha(config)==original['job_config_sha256'],'Changed job')
    ink=read(config)['ink_all']
    pin=ink['sheet_strip_plan']
    exe=Path(pin['exe']).resolve(strict=True)
    require(sha(exe)==pin['sha256'],'Wrong production planner')
    prep=job/'ink_all/annotator_prep.json'
    plan=Path(read(prep)['plan']).resolve(strict=True)
    ledger=read(plan)
    height,choices=turns(ledger)
    before=counts(ledger)
    require(ledger['max_line_pixels']==ink['line_max_pixels'] and read(prep)['status']=='complete',
            'Different original line limit')
    mask,=(job/'ink_all/annotator_inputs').glob('*.tif.blocks.json')
    index=read(mask)
    h,w=index['shape']
    require([h,w]==[ledger['source_h'],ledger['source_w']] and len(index['blocks'])==ledger['blocks'],
            'Wrong mask index')
    inputs={str(k['col0']):(mask.parent/k['path']).resolve(strict=True) for k in index['blocks']}
    require(len(inputs)==len(index['blocks']),'Repeated mask position')
    verify(dict(plan=plan,model=exe,index=mask,layout=layout,**inputs),out,report_only=True)
    def bindings():
        return {k:storage.identity(v.stat()) for k,v in inputs.items()}
    snapshot=bindings()
    out.mkdir(parents=True,exist_ok=False)
    blocks=out/'blocks.txt'
    blocks.write_text(''.join(k+' '+v.as_posix()+'\n' for k,v in inputs.items()),encoding='utf-8')
    turn=out/'turns.json'
    save(turn,dict(turns=choices))
    job_hash=sha(plan)
    print('Before',before,'height target',height,'turns',choices,flush=True)
    cmd=[str(exe),'--repack',str(layout),str(out/'turned'),str(h),str(w),str(turn),'@'+str(blocks)]
    env=dict(os.environ,OMP_NUM_THREADS=str(threads),VESUVIUS_STRIP_LINE_PIXELS=str(ledger['max_line_pixels']))
    with (out/'planner.log').open('wb') as log:
        res=subprocess.run(cmd,cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,
                           creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name=='nt' else 0)
    require(not res.returncode and snapshot==bindings() and sha(exe)==pin['sha256'] and sha(plan)==job_hash,
            'Production repack failed or inputs changed')
    new=read(out/'turned.json')
    require(all(new[k]==ledger[k] for k in ('max_line_pixels','params','source_w','source_h','piece_fields',
            'piece_list','tray_pieces','covered_px','tray_area_vox2','main_area_vox2')),'Changed original mask')
    actual=[[i,*t] for i,t in enumerate(new.get('piece_turns',[])) if t!=[0,0]]
    require(actual==choices,'Wrong turns')
    after=counts(new)
    report=dict(sheet=original['sheet'],binary=pin['sha256'],plan=job_hash,turns=choices,
                mask_index=sha(mask),trial=sha(out/'turned.json'),budget=ledger['max_line_pixels'],
                before=before,after=after,height_limit=height,layout_only=True,blocks=len(inputs))
    crosswalk(ledger,new,out/'lines.csv')
    report['lines']=sha(out/'lines.csv')
    save(out/'comparison.json',report)
    print('After',after,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--job',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,default=8,choices=range(1,65))
    args=p.parse_args()
    run(args.job.resolve(strict=True),args.out.resolve(),args.threads)
