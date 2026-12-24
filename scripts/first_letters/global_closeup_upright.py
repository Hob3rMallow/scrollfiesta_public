"""Pack an upright strip ledger into tight annotator regions, retaining source order by default."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from global_closeup import ROOT,annotator_station,read,require,save,sha,verify
from global_closeup_line_turns import crosswalk


def balance(pieces,limit,gap,width_limit=0):
    """Minimize lines, then maximum width, then total region pixels at that width."""
    def solve(cap,area=True):
        best=[(0,0,0)]
        for end in range(1,len(pieces)+1):
            width=-gap
            height=0
            value=None
            for start in range(end-1,-1,-1):
                w,h=pieces[start]
                width+=gap+w
                height=max(h,height)
                if width*height>limit or (cap and width>cap):break
                lines,extent,_=best[start]
                # Once the minimum width is known, optimize the area over all
                # prefixes again, including those that used a little more width.
                cost=lines+1,extent+width*height if area else max(extent,width),start
                if value is None or cost<value:value=cost
            require(value is not None,'Cannot fit a whole piece inside a review line')
            best.append(value)
        return best
    minimum,width,_=solve(width_limit,False)[-1]
    best=solve(width)
    runs=[]
    end=len(pieces)
    while end:
        start=best[end][2]
        runs.append((start,end))
        end=start
    require(len(runs)==minimum,'Lost the minimum line count')
    return runs[::-1]


def line_lower_bound(pieces,limit,gap,width_limit=0):
    """Relax the width of each upright piece into divisible units.

    Charge each piece its width plus one gap, and give each line one
    extra gap of capacity. Sort the lines of any legal layout by their
    tallest piece. Before the next line, all pieces taller than that
    line have been served. A tallest-first fractional packing that has
    served as much total width therefore has an equal or shorter next
    piece and at least as much line capacity. This holds by induction.
    """
    require(limit>0 and gap>=0 and width_limit>=0,'Invalid line budget')
    lines=room=0
    for w,h in sorted(pieces,key=lambda p:-p[1]):
        require(w>0 and h>0 and w*h<=limit and (not width_limit or w<=width_limit),
                'A whole piece exceeds the line budget')
        cost=w+gap
        if room<cost:
            lines+=1
            room+=min(width_limit or limit,limit//h)+gap
        room-=cost
    return lines


def check(p,allow_split=False):
    """Rebuild the tight rectangles and require a bijection of whole pieces."""
    require(p['plan_only'] and p['piece_fields']==['x0','x1','y0','y1','covered_px','area_vox2','tray']
            and p['fragment_fields']==['piece','line','sx0','sx1','sy0','sy1','dx']
            and p['line_fields']==['dy','h','tray'] and not p.get('piece_turns') and not p.get('fragment_turns')
            and p['params']['du']==p['params']['dv']==1 and (allow_split or not p['split_main_pieces']),
            'Expected an upright unit-scale plan without output splits')
    pieces,frags,lines=p['piece_list'],p['fragment_list'],p['line_list']
    require(p['pieces']==len(pieces) and len(frags)==p['fragments'] and len(lines)==p['lines']
            and sum(int(x[4]) for x in pieces)==p['covered_px']==p['main_area_vox2']+p['tray_area_vox2']
            and sum(x[4] for x in pieces if x[-1])==p['tray_area_vox2'],'Piece coverage changed')
    seen=set()
    partial={}
    order=[]
    boxes=[]
    members=[]
    lower=0
    for y,h,tray in lines:
        require(y>=lower and h>0 and y+h<=p['page_h'] and tray in (0,1),'Overlapping or invalid lines')
        lower=y+h
        boxes.append([p['margin'],y,0,h])
        members.append([])
    gap=int(p['params']['piece_gap_vox'])
    for i,k,x0,x1,y0,y1,dx in frags:
        require(0<=i<len(pieces) and 0<=k<len(lines) and lines[k][2]==pieces[i][-1],
                'Unknown piece or line')
        left,right,top,bottom=pieces[i][:4]
        require(0<=left<=x0<x1<=right<=p['source_w'] and 0<=top<=y0<y1<=bottom<=p['source_h'],
                'Fragment outside source rectangle')
        if (left,right,top,bottom)!=(x0,x1,y0,y1):
            require(allow_split and not lines[k][2] and (i not in seen or i in partial),
                    'Unexpected partial rectangle')
            end,first,last,row=partial.get(i,(left,bottom,top,k-1))
            require(x0==end and row+1==k and (i not in seen or order[-1]==i),
                    'Gap, overlap or out-of-order split')
            partial[i]=(x1,min(first,y0),max(last,y1),k)
        else:require(i not in seen,'Repeated source rectangle')
        box=boxes[k]
        require(dx==(box[2]+gap if box[2] else 0) and y1-y0<=box[3],'Invalid offset within a line')
        box[2]=dx+x1-x0
        require(box[2]<=p['flow_width'] and box[2]+p['margin']<=p['page_w'] and
                box[2]*box[3]<=p['max_line_pixels'],'Annotator box exceeds budget')
        members[k].append(i)
        if i not in seen and not lines[k][2]:order.append(i)
        seen.add(i)
    require(len(seen)==len(pieces) and len(partial)==p['split_main_pieces'] and
            all([end,top,bottom]==pieces[i][1:4] for i,(end,top,bottom,_) in partial.items()),
            'Truncated source piece or incorrect split count')
    expected=[i for i,a in enumerate(pieces) if not a[-1]]
    if 'layout_by_height' in p:
        cap=p['layout_by_height']
        require(isinstance(cap,int) and cap>0 and not p.get('layout_move'),'Invalid height ordering')
        expected.sort(key=lambda i:pieces[i][2]-pieces[i][3])
    if p.get('layout_move'):
        move=p['layout_move']
        i,j=move['source_index'],move['display_index']
        require(0<=i<len(expected) and 0<=j<len(expected) and i!=j and expected[i]==move['piece']
                and abs(i-j)==move['distance'],'Invalid merged piece position')
        expected.insert(j,expected.pop(i))
    require(all(members) and order==expected
            and len(order)==p['main_pieces']==len(pieces)-p['tray_pieces'],'Missing or reordered pieces')
    count=sum(not ln[-1] for ln in lines)
    require(all(not t for _,_,t in lines[:count]) and sum(map(len,members[:count]))==len(frags)-p['tray_pieces'],
            'Interleaved tray')
    main=boxes[:count]
    if 'layout_by_height' in p:
        require(all(b[2]<=p['layout_by_height'] for b in main),'Review line exceeds width limit')
    summary=dict(review_lines=count,tray_lines=len(lines)-count,covered=p['covered_px'],tray_pixels=p['tray_area_vox2'],
                 pieces=p['pieces'],main_pieces=len(order),widest=max((b[2] for b in main),default=0),
                 largest=max((w*h for _,_,w,h in main),default=0),pixels=sum(w*h for _,_,w,h in main))
    return summary,boxes[:count],members[:count]


def upright(p,move=None,width_limit=None):
    require(not p.get('layout_move') and 'layout_by_height' not in p,'Expected a plan in source order')
    require(width_limit is None or (width_limit>=0 and not move),'Choose one layout option')
    old,_,_=check(p,allow_split=True)
    n=old['review_lines']
    if not n:return dict(p)
    params=p['params']
    gap=int(params['piece_gap_vox'])
    vertical=int(params['line_gap_vox'])
    cut=len(p['fragment_list'])-p['tray_pieces']
    require(all(f[1]<n for f in p['fragment_list'][:cut]),'Expected the main strips first')
    # A native wrap can trim blank top and bottom margins on either
    # fragment. Restore the verified full source bounds before packing.
    main=[[i,0,*piece[:4],0] for i,piece in enumerate(p['piece_list']) if not piece[-1]]
    if move:main.insert(move['display_index'],main.pop(move['source_index']))
    sizes=[(f[3]-f[2],f[5]-f[4]) for f in main]
    if width_limit is not None:
        if not width_limit:
            ordered=balance(sizes,p['max_line_pixels'],gap)
            width_limit=max(sum(w+gap for w,_ in sizes[i:j])-gap for i,j in ordered)
        main.sort(key=lambda f:f[4]-f[5])
        sizes.sort(key=lambda pair:-pair[1])
    rows=balance(sizes,p['max_line_pixels'],gap,width_limit or 0)
    y=p['margin']
    lines=[]
    frags=[]
    widest=0
    for k,(i,j) in enumerate(rows):
        x=0
        h=max(b for a,b in sizes[i:j])
        lines.append([y,h,0])
        for idx,_,x0,x1,y0,y1,_ in main[i:j]:
            frags.append([idx,k,x0,x1,y0,y1,x])
            x+=x1-x0+gap
        widest=max(widest,x-gap)
        y+=h+vertical
    old_y,old_h,_=p['line_list'][n-1]
    dy=y-vertical-old_y-old_h
    lines.extend([a+dy,h,t] for a,h,t in p['line_list'][n:])
    for i,k,x0,x1,y0,y1,dx in p['fragment_list'][cut:]:
        frags.append([i,k+len(rows)-n,x0,x1,y0,y1,dx])
        widest=max(widest,dx+x1-x0)
    out=dict(p,lines=len(lines),line_list=lines,fragment_list=frags,fragments=len(frags),split_main_pieces=0,
             page_h=p['page_h']+dy,
             page_w=widest+2*p['margin'],flow_width=widest,region_widths='tight',layout_only=True)
    if width_limit is not None:out['layout_by_height']=width_limit
    if move:
        require(move['planned']==len(rows)<move['prior_lines'],'Reposition did not shorten the plan')
        out['layout_move']=move
    after,_,_=check(out)
    require(after['review_lines']<=n and after['tray_lines']==old['tray_lines'],'Inconsistent upright plan')
    return out


def whole_locations(ledger,path):
    """Read the source-fragment CSV as one verified location per whole output piece."""
    import csv
    locations={}
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            k=int(row['piece'])
            require(0<=k<len(ledger['piece_list']) and not int(row['rotation_degrees']),'Bad reference')
            p=ledger['piece_list'][k]
            left,right=int(row['source_x0']),int(row['source_x1'])
            require(not p[-1] and p[0]<=left<right<=p[1],'Invalid fragment width')
            if k not in locations:
                require(p[0]==left,'Missing leading fragment')
                locations[k]=dict(row)
            else:
                prior=locations[k]
                require(int(prior['source_x1'])==left and prior['new_line']==row['new_line'] and
                        int(prior['new_dx'])+left-p[0]==int(row['new_dx']),'Inconsistent fragment offsets')
                prior['source_x1']=row['source_x1']
            require(row['covered_pixels']==(str(p[4]) if (left,right)==(p[0],p[1]) else ''),
                    'Repeated or incorrect coverage')
    require(len(locations)==ledger['main_pieces'],'Missing reference')
    for i,k,x0,x1,_,_,dx in ledger['fragment_list'][:ledger['main_pieces']]:
        r=locations[i]
        require([int(r[key]) for key in ('source_x0','source_x1','new_line','new_dx')]==[x0,x1,k+1,dx],
                'Fragment map does not reproduce the whole new strip')
        r['covered_pixels']=str(ledger['piece_list'][i][4])
    return locations


def line_regions(R, sheet_spec, cfg, ledger):
    """The annotator reader's line regions (readerv2_annotate.line_regions) for a Global plan, built with the reader
    module R's own helpers. A connected-chart plan whose review already selected its fragments keeps every line, as the
    reader the Global record was qualified with does (2026-12-14). This repository's scripts/ink reader predates
    connected charts and would drop lines, so the rule is applied here."""
    cfg = R.sheet_cfg(cfg, sheet_spec)
    led = ledger if isinstance(ledger, dict) else R.H.read(ledger or R.sheet_input(cfg, sheet_spec, 'strip_ledger'))
    lines = [dict(zip(led['line_fields'], v)) for v in led['line_list']]
    frs = [dict(zip(led['fragment_fields'], v)) for v in led['fragment_list']]
    for f, tn in zip(frs, led.get('fragment_turns') or [None] * len(frs)):      # a turned fragment's page width
        f['page_w'] = R.FT.turned_shape(f['sy1'] - f['sy0'], f['sx1'] - f['sx0'],
                                        R.FT.normalize(*tn) if tn else R.FT.IDENTITY)[1]
    retired = [r for r in cfg.get('retired_regions', []) if r['sheet'] == sheet_spec['sheet'] and 'page_box' in r]
    out = []
    for i, ln in enumerate(lines):
        fl = [f for f in frs if f['line'] == i]
        if not fl:
            continue
        x0 = min(led['margin'] + f['dx'] for f in fl)
        x1 = max(led['margin'] + f['dx'] + f['page_w'] for f in fl)
        box = [int(x0), int(ln['dy']), int(x1 - x0), int(ln['h'])]
        box[3] = R.patched_height(i, box, sheet_spec.get('patches'))
        box[2] = R.patched_width(i, box, sheet_spec.get('patches'))
        carried = [dict(name=r['name'], page_box=r['page_box'], hecate=r.get('hecate'),
                        region_check=r.get('region_check')) for r in retired if R.boxes_meet(r['page_box'], box)]
        pieces = sorted({int(f['piece']) for f in fl})
        selected = led.get('connected_charts') and led.get('review_selection')
        if not selected and not R.keeps_line(ln, pieces, carried, R.held_pieces(cfg, sheet_spec)):
            continue
        note = (f"{sheet_spec['sheet']}: strip page line {i + 1} of {len(lines)} "
                f"({'kibble tray' if ln['tray'] else 'spiral order'}), {len(pieces)} pieces"
                + ''.join(f"; holds part of the old {c['name']} box" for c in carried))
        out.append(dict(name=f"{sheet_spec['prefix']}_line{i + 1:02d}", box=sheet_spec['box'],
                        scroll=sheet_spec.get('scroll') or sheet_spec['box'].split('_')[0], sheet=sheet_spec['sheet'],
                        page_box=box, line=i, lines=len(lines), tray=bool(ln['tray']), pieces=pieces,
                        carried=carried, overlays=R.sheet_overlays(sheet_spec), note=note, view=sheet_spec.get('view'),
                        **({'connected_charts': led['connected_charts']} if led.get('connected_charts') else {}),
                        z_top_to_bottom=sheet_spec.get('z_top_to_bottom'),
                        **({'patches': sheet_spec['patches']} if sheet_spec.get('patches') else {}),
                        **{k: sheet_spec[k] for k in R.SHEET_KEYS if sheet_spec.get(k)}))
    return out


def reader(plan,boxes,members,dest,*,include_tray=False):
    """Use only the line reader. There is no live sheet registration or patch migration."""
    rt=Path(annotator_station()['runtime']).resolve(strict=True)
    script=rt/'scripts/ink/readerv2_annotate.py'
    verify(dict(reader=script),dest,report_only=True)
    sys.path.insert(0,str(script.parent))
    import readerv2_annotate as R
    require(script.samefile(R.__file__),'Wrong annotator reader')
    entry=dict(prefix='Trial',box='Trial',scroll='Trial',sheet='Trial',overlays=[])
    cfg=dict(sheets=[entry],regions=[],retired_regions=[],lead_areas=[],no_train_areas=[],retired_sheets=[])
    if include_tray:
        # Exercise the reader's keep-line path for every tray row only
        # in this in-memory fixture. Never change a real lead or label.
        held=[m[0] for m,ln in zip(members,plan["line_list"],strict=True) if ln[2]]
        cfg["lead_areas"]=[dict(box=entry["box"],pieces=held)]
    specs=line_regions(R,entry,cfg,plan)
    require([s['page_box'] for s in specs]==boxes and [s['line'] for s in specs]==list(range(len(boxes))) and
            all(sorted(s['pieces'])==sorted(m) and s["tray"]==bool(plan["line_list"][k][2])
                for k,(s,m) in enumerate(zip(specs,members))),'Reader changed review regions')
    return dict(regions=len(specs),reader=sha(script))


def join_source(atlas):
    """Trace group-only continuations back to the large-join ledger."""
    current=atlas
    walked=set()
    while not (current/'main_joins.csv').is_file():
        require(current not in walked,'Cycle in group history')
        walked.add(current)
        job=read(current.parents[1]/'campaign.json')
        run=read(current/'stitch.json')
        require(job.get('groups') and not run['rc'] and sha(current/'map.bin')==run['outputs']['map.bin'] and
                sha(current/'group_fits.csv')==run['outputs']['group_fits.csv'],'Changed group history')
        parent=Path(job['control'])
        require(sha(parent/'result.json')==job['old_result'],'Changed parent result')
        current=Path(read(parent/'result.json')['atlas']).resolve(strict=True)
        require(sha(current/'score.json')==job['old_score'] and sha(current/'map.bin')==job['map'],
                'Different parent geometry')
    return current


def place_joined(p,atlas):
    """Test only the new unions, between their two former positions, closest first."""
    from bisect import bisect_right
    from global_closeup_score import rows
    summary,_,members=check(p)
    result=read(atlas.parents[1]/'result.json')
    source=join_source(atlas)
    run=read(source/'stitch.json')
    receipt=result['source_readback']
    ledger=source/'main_joins.csv'
    import numpy as np
    from global_closeup_metrics import MAP
    positions=np.fromfile(atlas/'map.bin',MAP)
    require(len(positions)==len(np.fromfile(source/'map.bin',MAP)) and
            sha(atlas/'map.bin')==result['main_joins']['map'],'Changed island indices')
    area=result['score']['export']['render_strips']
    require(Path(result['atlas']).samefile(atlas) and receipt['source_faces_once'] and
            receipt['score_sha256']==sha(atlas/'score.json') and sha(ledger)==run['outputs']['main_joins.csv']
            and p['pieces']==area['pieces'] and p['covered_px']==area['total'] and
            p['tray_area_vox2']==area['tray'],'Different merged sheet')
    frames=[tuple(int(r[k]) for k in ('x0','width','frame')) for r in rows(atlas/'result/frames.csv')]
    starts=[a for a,_,_ in frames]
    main=p['fragment_list'][:p['main_pieces']]
    ids=[]
    for i,_,x0,x1,*_ in main:
        x,w,f=frames[bisect_right(starts,x0)-1]
        require(x<=x0<x1<=x+w,'Piece crosses merged frames')
        ids.append(f)
    require(ids==sorted(ids),'Changed frame order')
    candidates=[]
    for item in rows(ledger):
        if item['verdict']!='joined':continue
        a,b=int(item['a']),int(item['b'])
        f,other=int(positions['frame'][a]),int(item['donor'])
        require(positions['frame'][b]==f and positions['root'][a]==positions['root'][b],
                'Earlier union disappeared')
        if ids.count(f)!=1 or other in ids:continue
        i=ids.index(f)
        end=bisect_right(ids,other)-(other>f)
        sign=1 if end>i else -1
        # Move a single new group by at most one row of pieces.
        for shift in range(1,1+min(abs(end-i),max(map(len,members)))):
            candidates.append((shift,i,i+sign*shift,f,other))
    sizes=[(f[3]-f[2],f[5]-f[4]) for f in main]
    gap=int(p['params']['piece_gap_vox'])
    budget=p['max_line_pixels']
    original_count=len(balance(sizes,budget,gap))
    for distance,i,j,f,other in sorted(candidates):
        # Longest feasible prefix gives the minimum count for this order.
        # Removing the prefix from any solution cannot lengthen its suffix.
        trial=sizes.copy()
        trial.insert(j,trial.pop(i))
        w=h=n=0
        for a,b in trial:
            if w and (w+gap+a)*max(h,b)>budget:w=h=0
            if not w:n+=1
            w+=a+(gap if w else 0)
            h=max(h,b)
        if n<summary['review_lines'] and n<original_count:
            return dict(piece=main[i][0],source_index=i,display_index=j,frame=f,other=other,
                        distance=distance,prior_lines=original_count,planned=n,joins=sha(ledger))
    return None


def run(path,out,check_reader=False,atlas=None,width_limit=None):
    files=dict(plan=path)
    if atlas:
        files.update(frames=atlas/'result/frames.csv',joins=join_source(atlas)/'main_joins.csv',
                     trial=atlas.parents[1]/'result.json',positions=atlas/'map.bin')
    verify(files,out,report_only=True)
    digest=sha(path)
    original=read(path)
    move=place_joined(original,atlas) if atlas else None
    new=upright(original,move,width_limit)
    out.mkdir(exist_ok=False,parents=True)
    target=out/'upright.json'
    with target.open('x',encoding='utf-8') as f:json.dump(new,f,separators=(',',':'),allow_nan=False)
    before,_,_=check(original,allow_split=True)
    actual=read(target)
    require(actual==new and sha(path)==digest,'Changed ledger')
    after,boxes,members=check(actual)
    crosswalk(original,actual,out/'lines.csv')
    whole_locations(actual,out/'lines.csv')
    result=dict(source=str(path),plan=digest,trial=sha(target),budget=original['max_line_pixels'],before=before,
                after=after,lines=sha(out/'lines.csv'),turns=0,layout_only=True)
    if original['split_main_pieces']:result['restored_whole']=original['split_main_pieces']
    if move:result['layout_move']=move
    if 'layout_by_height' in new:
        result['layout_by_height']=new['layout_by_height']
        # Even a perfect packing must fit the sum of widths and all
        # inter-piece gaps, with only the last gap on each line removed.
        gap=int(new['params']['piece_gap_vox'])
        demand=sum(x1-x0+gap for x0,x1,*_,tray in new['piece_list'] if not tray)
        result['minimum_by_width']=-(-demand//(new['layout_by_height']+gap))
        sizes=[(x1-x0,y1-y0) for x0,x1,y0,y1,*_,tray in new['piece_list'] if not tray]
        result['minimum_without_width_cap']=line_lower_bound(sizes,result['budget'],gap)
        result['minimum_at_width_cap']=line_lower_bound(sizes,result['budget'],gap,new['layout_by_height'])
        require(result['minimum_without_width_cap']<=result['minimum_at_width_cap']<=after['review_lines'],'Inconsistent minimum line count')
    if check_reader:result.update(reader(actual,boxes,members,out))
    save(out/'comparison.json',result)
    print('Upright',before['review_lines'],'to',after,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--ledger',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--check-reader',action='store_true')
    group=cli.add_mutually_exclusive_group()
    group.add_argument('--by-height',type=int,nargs='?',const=0,metavar='WIDTH',
                       help='Group upright pieces by height. Default to the widest in-order review line.')
    group.add_argument('--place-joined',type=Path,help='Try moving one whole merged piece towards its other parent')
    args=cli.parse_args()
    run(args.ledger.resolve(strict=True),args.out.resolve(),args.check_reader,
        args.place_joined.resolve(strict=True) if args.place_joined else None,args.by_height)
