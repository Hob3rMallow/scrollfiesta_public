"""Qualify a trail solve for display. Never change measured samples or the source mesh.

The native solve provides one row per retained lattice vertex. Check this relationship
against the actual input. A nearby second surface is an ambiguity even if an ink
model would paint a convincing stroke across the gap. Use scan and geometry only.
"""
from pathlib import Path
import json, os
import numpy as np
from scipy import ndimage as nd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from trailfill_guard import Surface, MESH, need, sha

VERSION='trailfill-surface-v1'
SIDE=('.vmesh','_chart.i32','_attr.u8','_nrm.f32','_report.json')
CUT_SIDE=('_banks.u8','_trail.u8','_cuts.csv','_doubled.csv')
MIN_CLEARANCE=3.
def source_grid(source,out,ev,shape,origin):
    x0,y0,h=origin
    need(np.all(np.isfinite(origin)) and h>0 and np.prod(shape)<2**31,'grid size')
    src=np.full(shape,-1,'<i4')
    for i in range(0,source.nv,262144):
        pos=(source.uv[i:i+262144]-[x0,y0])/h
        ij=np.rint(pos).astype('i8')
        need(np.isfinite(pos).all() and np.max(np.abs(pos-ij))<1.e-3 and (ij>=0).all() and
             ij[:,0].max()<shape[1] and ij[:,1].max()<shape[0],'source is not on this lattice')
        src[ij[:,1],ij[:,0]]=np.arange(i,i+len(ij),dtype='i4')
    need(np.count_nonzero(src>=0)==source.nv,'duplicate source position')
    kind=out.side('_trail.u8','u1')
    measured=kind==1
    need(measured.sum()==np.sum(source.attr!=2)>0 and np.array_equal(measured,out.attr!=2),'measured coverage')
    ref=src.ravel()[ev['slot']]
    for i in range(0,out.nv,262144):
        rows=np.flatnonzero(measured[i:i+262144])+i
        cols=ref[rows]
        need((cols>=0).all() and np.array_equal(out.chart[rows],source.chart[cols]) and
             np.array_equal(out.attr[rows],source.attr[cols]) and
             np.array_equal(out.xyz[rows].view('<u4'),source.xyz[cols].view('<u4')),'changed measured point')
    return src,ref,measured

def select(source,s,flags,distance):
    """No open edge invention, collision, doubled wall or unsupported island.

    The two adjacent layers have to bracket the solution. A clearly located
    local face can support a fit where the material estimate is noisy. Couple
    this criterion over a small disk to avoid checkerboards in noisy scans.
    Never smooth away a physical veto.
    """
    e,shape,origin=s.proof()
    src,ref,fixed=source_grid(source,s,e,shape,origin)
    k=s.side('_trail.u8','u1')
    need(np.all((k>=1)&(k<=4)) and flags.shape==distance.shape==(s.nv,) and
         np.all(distance>=0) and not flags[fixed].any(),'collision length or data')
    sample=e['material'][fixed]
    sample=sample[np.isfinite(sample)&(sample>0)]
    typical=float(np.median(sample)) if len(sample) else 0.
    # If the rim has no calibration, only the explicit face test can qualify.
    m=e['material'];d=e['offset'];margin=np.minimum(e['up']-d,d-e['dn'])
    contact=(flags!=0)|(distance<MIN_CLEARANCE)
    physical=(k==2)&~contact&(margin>=2.)&np.isfinite(e['target'])&np.isfinite(d)&np.isfinite(m)
    boundary=(e['clear']>=.55)&(np.abs(e['face']-d)<2.25)
    good_thickness=(m>=.45*typical)&(m<=2.10*typical)&(typical>0)
    angle=(e['along']>=.80)
    depth=(np.abs(e['face']-d)<=2.5)|(np.abs(e['target']-d)<=2.5)
    anchor=physical&((boundary&(m>=.26*typical))|(good_thickness&angle&depth))
    # Count a small diameter of neighbours on the original lattice. The
    # 4-connectivity is only a shape test. Mesh edges decide final connectivity.
    ids=e['slot']
    def grid(vals):
        a=np.zeros(shape,bool);a.ravel()[ids]=vals;return a
    layout=grid(fixed)
    signal=grid(anchor|fixed)
    g=grid(physical)
    count=nd.uniform_filter(signal.astype('f4'),size=5,mode='constant')
    agree=count.ravel()[ids]
    confident=physical&((agree>=.48)|(anchor&(agree>=.24)))
    safe=grid(confident)
    kernel=nd.generate_binary_structure(2,1)
    # Preserve small repairs ringed by measured cells, remove lone appendages.
    body=nd.binary_opening(safe|layout,kernel)
    ring=nd.binary_dilation(layout,kernel)&(nd.convolve(layout.astype('u1'),kernel.astype('u1'))>=2)
    solid=(body|(safe&ring))&g
    # Close single-pixel divots only within physically supported material.
    solid|=nd.binary_closing(solid|layout,kernel)&g&(count>=.32)
    chosen=solid.ravel()[ids]&physical
    audit=dict(measured=int(fixed.sum()),proposed=int((~fixed).sum()),
               source_nodes=source.nv,source_faces=source.nf,proposed_nodes=s.nv,proposed_faces=s.nf,
               material_rim_median=typical,clearance_vox=MIN_CLEARANCE,
               too_close=int(np.sum((~fixed)&(distance<MIN_CLEARANCE))),
               self_contact=int(np.sum((flags&1)>0)),foreign_contact=int(np.sum((flags&2)>0)),
               degenerate=int(np.sum((flags&4)>0)),bracketed_clear=int(physical.sum()),
               direct_support=int(anchor.sum()),shape_supported=int(chosen.sum()))
    return fixed,chosen,ref,src,ids,audit

def anchored(s,fixed,chosen):
    """Keep only new triangles joined by an actual face path to the measured surface."""
    need(s.tri.max()<s.nv and s.nv<2**31,'indices')
    mapping=np.zeros(s.nv,'i4')
    m=int(chosen.sum())
    mapping[chosen]=np.arange(1,m+1,dtype='i4')
    a=fixed|chosen
    links=[]
    for i in range(0,s.nf,262144):
        f=s.tri[i:i+262144]
        faces=f[a[f].all(1)&chosen[f].any(1)]
        if len(faces):links.append(mapping[faces])
    if links:
        faces=np.concatenate(links);del links
        ids=np.concatenate([faces[:,0],faces[:,1]])
        dst=np.concatenate([faces[:,1],faces[:,2]])
        adj=csr_matrix((np.ones(len(ids),'i4'),(ids,dst)),shape=(m+1,m+1))
        _,components=connected_components(adj,directed=False)
        return chosen&(components[mapping]==components[0])
    return np.zeros_like(chosen)

def materialize(source,s,target,flags,distance,*,display=False):
    """Write a derived surface with separate display and independent-evidence decisions.

    A coincident chart is not part of this close-up's geometry. It can be an
    alternative measurement of the same physical material, or a different
    winding at a tear. The reviewer sees that inference, but the independently
    supported subset always excludes coincident geometry. Never create a
    self-intersection or close an explicit cut in either surface.
    """
    fixed,chosen,ref,src,slots,audit=select(source,s,flags,distance)
    clear=anchored(s,fixed,chosen)
    visible=(~fixed)&((flags&5)==0)&(s.side('_trail.u8','u1')!=4)
    proposed=anchored(s,fixed,visible) if display else clear
    need(not (clear&~proposed).any(),'independent support missing in view')
    # 1 measured, 2 independently supported, 3 disputed depth, 4 other sheet nearby.
    # Kept outside the original attr file so synthesis never looks like adoption.
    support=np.zeros(s.nv,'u1')
    support[fixed]=1;support[proposed]=3
    support[proposed&(((flags&2)!=0)|(distance<MIN_CLEARANCE))]=4
    support[clear]=2
    audit.update(display=display,supported=int(clear.sum()),inferred=int(np.sum(support==3)),
                 shared=int(np.sum(support==4)),removed_self_or_degenerate=int(np.sum((flags&5)>0)))
    keep=fixed|proposed
    banks=s.side('_banks.u8','u1').copy()
    nrm=np.memmap(s.file('_nrm.f32'),'<f4','r',shape=(s.nv,3))
    need(s.file('_nrm.f32').stat().st_size==12*s.nv,'normal length')
    used=np.zeros(s.nv,bool); nf=nm=0
    for i in range(0,s.nf,262144):
        f=s.tri[i:i+262144]
        ok=keep[f].all(1)
        banks[f[~ok]]=1
        used[f[ok]]=True; nf+=int(ok.sum());nm+=int(fixed[f].all(1).sum())
    need(not np.any(proposed&~used),'unanchored repair')
    need(np.all(flags[clear]==0) and np.all(distance[clear]>=MIN_CLEARANCE),'geometric veto')
    need(not (flags[keep]&5).any(),'self contact in display')
    n=int(keep.sum())
    need(nf>0 and nm>0 and n==int(fixed.sum()+proposed.sum()),'empty or invalid outcome')
    # Distinguish closing an actual hole from re-fitting prior interpolation.
    internal=nd.binary_fill_holes(src>=0)&(src<0)
    holes,n_holes=nd.label(internal)
    total=np.bincount(holes.ravel())
    closed=np.bincount(holes.ravel()[slots[proposed]],minlength=n_holes+1)
    audit.update(accepted=int(proposed.sum()),new=int(np.sum(proposed&(ref<0))),
                 replaced_interpolation=int(np.sum(proposed&(ref>=0))),
                 measured_faces=nm,output_nodes=n,output_faces=nf,
                 untouched_positions=int(fixed.sum()),unreferenced_measured=int(np.sum(fixed&~used)),
                 bank_vertices=int(banks[keep].sum()),interior_holes=n_holes,
                 fully_closed=int(np.sum(total[1:]==closed[1:])),partially_closed=int(np.sum((closed[1:]>0)&(closed[1:]<total[1:]))),
                 new_interior_nodes=int(closed[1:].sum()),input_interior_missing=int(total[1:].sum()))
    target=Path(target)
    target.parent.mkdir(exist_ok=True,parents=True)
    def file(suff):return Path(str(target)+'_surface'+suff)
    ids=np.full(s.nv,-1,'i4');ids[keep]=np.arange(n,dtype='i4')
    def write(f,arr):
        for i in range(0,s.nv,262144):
            a=arr[i:i+262144][keep[i:i+262144]]
            need(np.isfinite(a).all(),'nonfinite retained values')
            a.tofile(f)
    with file('.vmesh').open('xb') as f:
        f.write(MESH.pack(b'VESMESH1',1,0x01020304,3,64,n,nf,64,64+12*n,64+28*n))
        write(f,s.xyz);write(f,s.uv)
        for i in range(0,s.nf,262144):
            faces=s.tri[i:i+262144]
            ids[faces[keep[faces].all(1)]].tofile(f)
        need(f.tell()==64+28*n+12*nf,'mesh length')
    for name,data in [('_chart.i32',s.chart),('_attr.u8',s.attr),('_nrm.f32',nrm),('_banks.u8',banks),
                      ('_trail.u8',s.side('_trail.u8','u1')),('_support.u8',support)]:
        with file(name).open('xb') as f:write(f,data)
    # Preserve full trial statistics on the proposal, never claim them on the filtered mesh.
    details=dict(schema=VERSION,id=target.name,surface_source=str(source.stem),
                 evidence_source=str(s.stem),measured_geometry='kept bit for bit',
                 surface=dict(verts=n,faces=nf),screen=audit)
    with file('_report.json').open('x',encoding='utf-8') as f:json.dump(details,f,indent=1,allow_nan=False)
    result=Surface(target)
    need(np.array_equal(result.xyz[result.attr!=2].view('u4'),s.xyz[fixed].view('u4'))
         and np.array_equal(result.chart[result.attr!=2],s.chart[fixed]) and
         result.tri.max()<n,'saved identity')
    return audit
