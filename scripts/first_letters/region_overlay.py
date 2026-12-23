"""Write a self-contained, offline CT contact sheet with toggleable grid crossings."""
import base64
import json
import numpy as np
import tifffile


def generate(work, volume, box, pieces):
    z0, z1, y0, y1, x0, x1 = box
    cuts = [z0 + (z1-z0)*i//4 for i in (1,2,3)]
    planes = np.stack([volume[i, y0:y1, x0:x1] for i in cuts]).astype(np.float32)
    if not np.isfinite(planes).all():
        raise ValueError('Nonfinite CT values at the review planes')
    lo, hi = np.percentile(planes, [1,99.8])
    images = np.clip((planes-lo)*(255/max(hi-lo,1e-6)),0,255).astype(np.uint8)
    frames = [dict(z=cut, ct=base64.b64encode(im.tobytes()).decode(), traces=[])
              for cut,im in zip(cuts, images)]
    for piece in pieces:
        src = work / 'segments' / piece['dir']
        xyz = np.stack([tifffile.imread(src/f'{a}.tif') for a in 'xyz'], axis=-1)
        mask = tifffile.imread(src/'mask.tif') > 0
        if not mask.any():
            continue
        for frame in frames:
            cut = frame['z']
            if not xyz[...,2][mask].min() <= cut <= xyz[...,2][mask].max():
                continue
            trace = []
            for dim in (0,1):
                grid = xyz.swapaxes(0,dim)
                valid = mask.swapaxes(0,dim)
                side = grid[...,2] < cut
                cross = (side[1:] != side[:-1]) & valid[1:] & valid[:-1]
                a, b = grid[1:][cross], grid[:-1][cross]
                delta = b-a
                pts = a[:,:2] + delta[:,:2]*((cut-a[:,2:])/delta[:,2:])
                trace.extend(np.round(pts-[x0,y0],2).tolist())
            if trace:
                frame['traces'].append([piece['dir'], trace])
    data = dict(frames=frames, width=x1-x0, height=y1-y0, x=x0, y=y0, low=float(lo), high=float(hi))
    (work/'REVIEW.html').write_text(PAGE.replace('/*DATA*/', json.dumps(data).replace('<','\\u003c')), encoding='utf8')
    print('CT review', work/'REVIEW.html')


PAGE = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>ScrollFiesta · Inspect the scan</title>
<style>
body{background:#11191d;color:#f4f3ea;font:16px/1.5 system-ui;margin:auto;padding:2rem;max-width:1080px}
strong{color:#80dfd6} h1{font-size:1.75rem;margin:.25rem 0} button,select{font:inherit;background:#203036;color:white;
border:1px solid #6a898a;border-radius:.4rem;padding:.4rem .65rem}button[aria-pressed=true]{background:#8de0cc;color:#111}
nav{display:flex;flex-wrap:wrap;gap:12px;align-items:center}canvas{width:100%;margin:1rem 0;image-rendering:pixelated}
p,output{color:#c0c9cc}label{cursor:pointer}</style>
<strong>ScrollFiesta / Local review</strong><h1>Does the grid follow the same turn?</h1>
<p>Each dot is a valid grid edge crossing the CT plane. Look for jumps between adjacent layers.
A missing dot can also mean an edge runs parallel to the cut. Check neighbouring slices before accepting a join.</p>
<nav><select id="segment" aria-label="Segment"></select><label><input type=checkbox checked id="show"> Show crossings</label></nav>
<canvas id="scan"></canvas><output></output>
<script>
const d=/*DATA*/, c=document.querySelector('canvas'), g=c.getContext('2d'), nav=document.querySelector('nav');
const sel=document.querySelector('select'), show=document.querySelector('input'), info=document.querySelector('output');
let ix=1;
function draw(){
 const f=d.frames[ix], ct=atob(f.ct), w=d.width, h=d.height, s=Math.min(6,Math.ceil(1800/Math.max(w,h)));
 nav.querySelectorAll('button').forEach((b,i)=>b.setAttribute('aria-pressed',i===ix));
 const tmp=document.createElement('canvas');tmp.width=w;tmp.height=h;
 const t=tmp.getContext('2d'), im=t.createImageData(w,h);
 for(let i=0;i<ct.length;i++){im.data.fill(ct.charCodeAt(i),i*4,i*4+3);im.data[i*4+3]=255}
 t.putImageData(im,0,0); c.width=w*s;c.height=h*s;g.imageSmoothingEnabled=false;g.drawImage(tmp,0,0,c.width,c.height);
 let n=0;
 for(const [name,pts] of f.traces){
  if(sel.value && name!==sel.value)continue;
  n+=pts.length;
  if(!show.checked)continue;
  g.fillStyle=['#4cfad8','#ffb43e','#df87ff','#fff177','#71baff'][Array.from(sel.options).findIndex(a=>a.value===name)%5];
  const r=Math.max(2,s*.75);
  for(const [x,y] of pts)g.fillRect((x+.5)*s-r/2,(y+.5)*s-r/2,r,r)
 }
 info.textContent=n+' crossings · origin X '+d.x+' Y '+d.y+' · '+w+' × '+h+' voxels · CT window '+d.low.toFixed(1)+' to '+d.high.toFixed(1)+' · colours repeat'
}
sel.add(new Option('All visible segments',''));
for(const name of [...new Set(d.frames.flatMap(f=>f.traces.map(t=>t[0])))].sort())sel.add(new Option(name,name));
d.frames.forEach((f,i)=>{const b=document.createElement('button');b.textContent='Z '+f.z;b.onclick=()=>{ix=i;draw()};nav.append(b)});
sel.onchange=show.onchange=draw;draw()
</script>"""
