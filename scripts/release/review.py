"""Make the offline comparison and anonymized CT review from completed, matched runs."""
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/first_letters'))
from score_boundaries import CASES, report

STYLE = """<style>
:root{font:16px/1.5 system-ui;color:#172725;background:#f5f5ef}
body{max-width:1120px;margin:auto;padding:2rem 4vw}h1{font-size:clamp(1.7rem,4vw,3rem);letter-spacing:-.04em;line-height:1.1;margin:.55em 0}
p{max-width:76ch}a{color:#006557;text-underline-offset:.18em}strong{color:#006557}
table{width:100%;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums}
td,th{padding:10px 12px;text-align:right;border-bottom:1px solid #d7dfda;white-space:nowrap}
td:first-child,th:first-child{text-align:left}th{background:#e3ebe6}
tr.loss{background:#fff0e2}tr.loss td:first-child{color:#9b4316}
main{overflow:auto}small{font-size:14px;color:#415548}nav{display:flex;gap:14px;align-items:center;flex-wrap:wrap}
button,select{padding:.55em .85em;font:inherit;border:1px solid #81968f;border-radius:5px;background:white}
button[aria-pressed=true]{color:white;background:#075949}
iframe{width:100%;height:880px;border:0;border-radius:6px;margin-top:12px;background:#11191d}
</style>"""


def page(title):
    return ('<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport '
            'content="width=device-width,initial-scale=1"><title>'+title+'</title>'+STYLE)


def write(folder,rel,data):
    target=folder/rel
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_bytes(data if isinstance(data,bytes) else data.encode('utf8'))


def blind_review(panel, folder):
    rng=random.Random(20261220)
    tests=list(CASES)
    rng.shuffle(tests)
    cards=[]
    key=[]
    ledger=['reviewer,case,view,z,seam_x,y,same_turn_or_switch_or_uncertain,reason']
    for i,c in enumerate(tests,1):
        z0,z1,_,_,x0,_=c['box']
        plane=rng.randrange(3)
        z=z0+(plane+1)*(z1-z0)//4
        side=x0+128
        arms=['off','on']
        rng.shuffle(arms)
        for letter,arm in zip('AB',arms):
            source=panel/c['id']/arm/'REVIEW.html'
            view=source.read_text(encoding='utf8').replace('let ix=1;',f'let ix={plane};')
            write(folder,f'blind/{i}{letter}.html',view)
            ledger.append(f',{i},{letter},{z},{side},,,')
        key.append(dict(case=i,input=c['id'],A=arms[0],B=arms[1],z=z,x=side))
        cards.append(f'<option value="{i}">Case {i} · Z {z} · X {side}</option>')
    write(folder,'key.json',json.dumps(key,indent=2))
    write(folder,'blind/ratings.csv','\n'.join(ledger)+'\n')
    write(folder,'blind/OPEN.html',page('CT review')+"""
    <strong>ScrollFiesta / CT review</strong><h1>Check one seam at a time</h1>
    <p>Use the listed Z plane first. Follow crossings of the centre vertical boundary at the
    listed X coordinate. Log the Y coordinate and your judgment for each crossing in the
    <a href="ratings.csv">review sheet</a>. Duplicate rows as needed. Record absent or ambiguous
    crossings. Switch A and B to compare the same CT. You can check other slices for context.</p>
    <nav><select aria-label="Case">"""+''.join(cards)+"""</select>
    <button aria-pressed=true>View A</button><button aria-pressed=false>View B</button></nav>
    <iframe title="CT slice and grid"></iframe><script>
    const frame=document.querySelector('iframe'),pick=document.querySelector('select'),b=document.querySelectorAll('button');
    function swap(i){frame.src=pick.value+'AB'[i]+'.html';b.forEach((a,j)=>a.setAttribute('aria-pressed',i===j))}
    pick.onchange=()=>swap(0);b.forEach((a,i)=>a.onclick=()=>swap(i));swap(0)
    </script></html>""")


def sanitized(text, panel, source):
    for path,token in [(source,'$RUN'),(ROOT,'$ROOT'),(panel,'$PANEL')]:
        for p in (str(path),path.as_posix()):
            text=text.replace(p.replace('\\','\\\\'),token).replace(p,token)
    # Modelled path tokens have no meaning outside the recorded invocation.
    return re.sub(r'[A-Za-z]:[\\/]+[^\s"\']+', '$LOCAL',text)


def copy_evidence(panel,folder,c,arm):
    source=panel/c/arm
    dest=folder/'cases'/c/arm
    for name in ['receipt.json','segments/tifxyz_index.json','export_index.json','assembly/bottom_up.json',
                 'review/layer_fill.json','assembly/assembly_source_disposition.csv',
                 'assembly/hierarchy_refused.csv','mesh/pipeline_summary.csv','assembly.json']:
        if (source/name).is_file():
            text=sanitized((source/name).read_text(encoding='utf8'),panel,source)
            if name.endswith('.json'):
                json.loads(text)
            write(dest,name,text)
    for log in source.glob('*.log'):
        write(dest,log.name,sanitized(log.read_text(encoding='utf8',errors='replace'),panel,source))
    for name in ['REVIEW.html','review/stage6_repaired.vmesh','review/stage6_fill.vmesh']:
        if (source/name).is_file():
            write(dest,name,(source/name).read_bytes())
    for pattern in ['segments/*/*','rejected/*/*','review/stage6_repaired_*.i32','input/cubes_PRED/*']:
        for p in source.glob(pattern):
            if p.is_file():
                write(dest,p.relative_to(source),p.read_bytes())


def build(panel,folder):
    panel=panel.resolve()
    folder.mkdir(parents=True)
    rows=report(panel,folder/'measurements.csv')
    table=[]
    for before,after in zip(rows[::2],rows[1::2]):
        case=before['case']
        for arm in ('off','on'):
            copy_evidence(panel,folder,case,arm)
        style=' class="loss"' if int(after['components'])>int(before['components']) else ''
        line=f'<tr{style}><td>{case.replace("_"," · Y ")}</td>'
        for field in ['components','largest_quads','stacked_pairs','seconds']:
            line+=f'<td>{before[field]:,} → {after[field]:,}</td>'
        for arm in ['off','on']:
            line+=f'<td><a href="cases/{case}/{arm}/REVIEW.html">{arm.title()}</a></td>'
        table.append(line+'</tr>')
    blind_review(panel,folder)
    header=page('Stitching across six boundaries')
    body="""<strong>ScrollFiesta / December 2026 · Geometry</strong>
    <h1>What changes at a tile boundary?</h1>
    <p>Switching on stitching reduced fragmentation in four of six crops.
    One was unchanged. On PHerc0211 at Y 4096 it left three extra components.
    The assembly diagnostic flagged more stacked pairs in every crop.
    Check layer identity in CT before accepting any extra connections.</p>
    <p>Each row starts with stitching off and ends with it on. Open either CT view to
    inspect the same three slices. The seam is halfway across the frame.</p>
    <main><table><thead><tr><th>Crop</th><th>Components</th><th>Largest, quads</th>
    <th>Stacked pairs</th><th>Seconds</th><th colspan=2>CT views</th></tr></thead><tbody>"""
    tail="""</tbody></table></main>
    <p><small>Two adjacent prepared prediction cubes per crop. One run per arm on a shared
    Windows x64 Threadripper PRO 7985WX workstation with four workers. Time excludes setup,
    prediction and CT rendering. The crops were chosen during development.
    Both arms use the same November engine family.</small></p>
    <nav><a href="measurements.csv">Full measurements</a><a href="DECEMBER.md">Methods and limits</a>
    <a href="cases/">Grids, hashes and logs</a><a href="blind/OPEN.html">Blinded review</a></nav>
    <p>Share only the blind folder for an independent rating. The case order and the
    method labels are randomized. Keep key.json with the coordinator.</p></html>"""
    write(folder,'OPEN.html',header+body+''.join(table)+tail)
    for name in ('DECEMBER.md','FIELD_TEST.md','field-test.csv',
                 'december-geometry.csv','december-linux.json','DECOUPLE.md','FIRST_MESH.md'):
        doc = (ROOT/'docs'/name).read_text(encoding='utf-8')
        if name=='DECEMBER.md':
            doc=doc.replace('../examples/first_mesh/','examples/first_mesh/')
            doc=doc.replace('../configs/region_jobs/fl_c32','configs/region_jobs/fl_c32')
        write(folder,name,doc)
