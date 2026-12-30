"""Sparse physical samples along short reader gaps. Keep every original address immutable."""
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage
import hashlib
from functools import lru_cache

from sheet_trail_grid import need, read, sha, ssd
from sheet_trail_guard import LIMIT_VOX


def unit(vec):
    return vec / np.maximum(np.linalg.norm(vec,axis=-1,keepdims=True),1.e-12)


def dot(a,b):
    return np.sum(a*b,axis=-1)


def tif_nodes(path,x,y):
    """Read only strips that contain requested TIFXYZ nodes."""
    result=np.empty(len(x),'f4')
    with tifffile.TiffFile(ssd(path)) as tf:
        page=tf.pages[0]
        need(not page.is_tiled and page.dtype==np.float32 and page.ndim==2 and len(tf.pages)==1,'unsupported XYZ')
        need(((x>=0)&(y>=0)&(x<page.shape[1])&(y<page.shape[0])).all(),'node address')
        row=y//page.rowsperstrip
        order=np.argsort(row,kind='stable')
        for ids in np.split(order,np.flatnonzero(np.diff(row[order]))+1):
            if not len(ids):continue
            k=int(row[ids[0]])
            tf.filehandle.seek(page.dataoffsets[k])
            data,_,_=page.decode(tf.filehandle.read(page.databytecounts[k]),k)
            result[ids]=data[0,y[ids]-k*page.rowsperstrip,x[ids],0]
    return result


def lift_columns(blocks,geometry,parent,u,v):
    """Recover scanner ZYX point and inward direction using the exact six-node reader stencil."""
    start=np.asarray([b['col0'] for b in blocks])
    block=np.searchsorted(start,u,side='right')-1
    out=np.zeros((len(u),2,3),'f4')
    stamps={}
    for i in np.unique(block):
        i=int(i)
        need(i>=0,'negative block')
        ids=np.flatnonzero(block==i)
        src=ssd(blocks[i]['ledger'])
        ledger=read(src)
        root=ssd(ledger['segment'])
        stamp=read(geometry/f'b{i:05d}.json')['inputs']
        need(stamp['ledger']==sha(src) and stamp['campaign']==parent and
             ledger['node_grid']['origin_uv']==[int(start[i]),0] and ledger['render']['flip_normals'],
             'changed geometry')
        stamps[i]=stamp
        x=u[ids]-start[i]
        y=v[ids]
        # The reflected cell convention differs by one from the reflected node convention.
        mirrors=np.array([[l,h] for l,h,*_,flip in ledger['pieces'] if flip],'i8').reshape(-1,2)
        for l,h in mirrors:
            need(not ((x>=l-1)&(x<h)).any(),'unsupported reflected seam')
        width=ledger['node_grid']['shape_hw'][1]
        addr=(y.astype('i8')*width+x)[:,None]+[0,1,width,width+1,width+2,2*width+1]
        need(np.all(x+2<width),'stencil overflow')
        unique,inv=np.unique(addr,return_inverse=True)
        yy,xx=np.divmod(unique,width)
        nodes=np.empty((len(xx),3),'f4')
        for j,axis in enumerate('zyx'):
            path=ssd(root/(axis+'.tif'))
            stat=path.stat()
            need([stat.st_size,stat.st_mtime_ns]==stamp['nodes'][j],'TIFXYZ changed')
            nodes[:,j]=tif_nodes(path,xx,yy)
        z=nodes[inv.reshape(addr.shape)]
        a,up,left,center,right,down=z.transpose(1,0,2)
        normal=np.cross(right-left,down-up)
        good=np.isfinite(z).all((1,2))&(z>0).all((1,2))&(np.linalg.norm(normal,axis=1)>1.e-6)
        for first,last in [(a,up),(a,left),(up,center),(left,center),(center,right),(center,down)]:
            good&=dot(first-last,first-last)<=LIMIT_VOX**2
        out[ids[good],0]=((a+up+left+center)*.25)[good]
        out[ids[good],1]=unit(normal[good])
    return out,stamps


class Scan:
    """Trilinear samples of the input acquisition. Unverified voxels remain missing."""
    def __init__(self,root,index,verified):
        self.root=ssd(root)
        info=read(self.root/'.zarray')
        self.shape=np.array(info['shape'])
        need(info['chunks']==[128]*3 and info['dimension_separator']=='/' and info['order']=='C'
             and info['dtype']=='|u1' and info['compressor'] is None and not info['filters'],'CT layout')
        self.digest=sha(index)
        need(self.digest==read(verified)['index'],'CT index changed')
        self.hashes=read(index)
        self.chunk=lru_cache(maxsize=192)(self._chunk)
        self.checked=set()

    def _chunk(self,z,y,x):
        key=f'{z}/{y}/{x}'
        if key not in self.hashes:return None
        data=ssd(self.root/key).read_bytes()
        need(len(data)==128**3 and hashlib.md5(data).hexdigest()==self.hashes[key],('CT input changed',key))
        self.checked.add(key)
        return np.frombuffer(data,'u1').reshape(128,128,128)

    def sample(self,xyz):
        """Group by the containing cube. Read the one-voxel halo only if required."""
        p=xyz.reshape(-1,3)
        vals=np.full(len(p),np.nan,'f4')
        good=np.flatnonzero(np.isfinite(p).all(1)&(p>=0).all(1)&(p<self.shape-1).all(1))
        if len(good):
            z,y,x=(p[good].astype('i4')//128).T
            key=z*1048576+y*1024+x
            perm=np.argsort(key,kind='stable')
            for ids in np.split(perm,np.flatnonzero(np.diff(key[perm]))+1):
                i=ids[0]
                a,b,c=map(int,(z[i],y[i],x[i]))
                cube=self.chunk(a,b,c)
                if cube is None:continue
                j=good[ids]
                local=p[j]-np.array([a,b,c],'f4')*128
                border=(local.max(0)>=127).astype(int)
                if border.any():
                    buf=np.zeros(128+border,'u1')
                    buf[:128,:128,:128]=cube
                    for offset in np.ndindex(tuple(border+1)):
                        if not any(offset):continue
                        if not np.any((local[:,np.asarray(offset,bool)]>=127).all(1)):continue
                        other=self.chunk(a+offset[0],b+offset[1],c+offset[2])
                        if other is None:
                            local[(local[:,np.asarray(offset,bool)]>=127).all(1)]=-1
                            continue
                        dst=tuple(slice(128,129) if bit else slice(128) for bit in offset)
                        src=tuple(slice(1) if bit else slice(128) for bit in offset)
                        buf[dst]=other[src]
                    cube=buf
                vals[j]=ndimage.map_coordinates(cube,local.T,order=1,output='f4',mode='constant',cval=np.nan)
        return vals.reshape(xyz.shape[:-1])

    def columns(self,points,normals,depth=None):
        depth=np.arange(-10,11,dtype='f4') if depth is None else np.asarray(depth,'f4')
        return self.sample(points[:,None,:]+normals[:,None,:]*depth[:,None])


def brackets(valid,forbidden,maximum=8):
    """Find complete, unbroken runs between opposing banks. Never hop a rejected address."""
    h,w=valid.shape
    need(forbidden.shape==valid.shape and not (valid&forbidden).any(),'overlapping claims')
    packed=[]
    for dy,dx in ((0,1),(1,0),(1,1),(1,-1)):
        stride=dy*w+dx
        y,x=np.nonzero(valid & ~np.roll(valid,(-dy,-dx),axis=(0,1)))
        if not len(x):continue
        for distance in range(1,maximum+2):
            a,b=x+dx*distance,y+dy*distance
            ok=(a>=0)&(a<w)&(b<h)
            a,b,x,y=(v[ok] for v in (a,b,x,y))
            end=valid[b,a]
            if distance>=2 and end.any():
                left=y[end]*w+x[end]
                packed.append(np.column_stack((left,left+stride*distance,
                    np.full_like(left,distance),np.full_like(left,stride))))
            go=~end&~forbidden[b,a]
            x,y=x[go],y[go]
            if not len(x):break
    return np.concatenate(packed) if packed else np.empty((0,4),'i8')


def bridge_metrics(pairs,pn):
    left,right,distance,stride=pairs.T
    bank=pn.reshape(-1,2,3)
    p,n=bank[left].transpose(1,0,2)
    q,m=bank[right].transpose(1,0,2)
    d=q-p
    step=np.where((stride==1)|(stride==pn.shape[1]),1.,np.sqrt(2))
    length=np.linalg.norm(d,axis=1)
    return (length/(step*distance),np.maximum(abs(dot(d,n)),abs(dot(d,m))),dot(n,m),length)


def normalized(z):
    values=z.astype('f4')
    return unit(values-values.mean(axis=1,keepdims=True))


def line_indices(pairs):
    left,right,distance,stride=pairs.T
    which=np.repeat(np.arange(len(distance)),distance-1)
    start=np.cumsum(distance-1)-(distance-1)
    offset=np.arange(len(which))-start[which]+1
    return start,which,offset,left[which]+offset*stride[which]


def test_lines(scan,pairs,pn,ct,grade,mark,surface):
    """Test a fixed path in scanner space. Rejected runs contribute no cells.

    Use the retained triangle where one exists. Else interpolate position
    and inward normal only, with CT fetched from the original acquisition.
    """
    banks=pn.reshape(-1,2,3)
    raw=ct.reshape(-1,21)
    left,right,distance,stride=pairs.T
    stretch,step,align,length=bridge_metrics(pairs,pn)
    a,b=raw[left],raw[right]
    corr=dot(normalized(a),normalized(b))
    ok=(stretch>=.45)&(stretch<=1.75)&(step<=1.5)&(align>=.91)&(length<=10)
    ok&=(corr>=.50)&(np.minimum(a.std(1),b.std(1))>=6)
    ok&=(grade.flat[left]!=4)&(grade.flat[right]!=4)
    pairs=pairs[ok]
    if not len(pairs):return None
    left,right,distance,stride=pairs.T
    # Every endpoint must reproduce its existing stack on the same depth convention.
    ids,idx=np.unique(pairs[:,:2],return_inverse=True)
    observed=scan.columns(banks[ids,0],banks[ids,1])
    agree=np.isfinite(observed).all(1)&(np.abs(np.floor(observed)-raw[ids]).max(1)<=1)
    bank_ok=agree[idx.reshape(-1,2)].all(1)
    start,which,offset,dest=line_indices(pairs)
    mix=(offset/distance[which]).astype('f4')[:,None,None]
    pred=banks[left[which]]*(1-mix)+banks[right[which]]*mix
    pred[:,1]=unit(pred[:,1])
    direct=mark.flat[dest]!=0
    tri=surface.reshape(-1,2,3)[dest]
    gap=np.linalg.norm(pred[:,0]-tri[:,0],axis=1)
    match=~direct|((gap<=1.5)&(dot(pred[:,1],tri[:,1])>=.90))
    pred[direct]=tri[direct]
    # Shift the entire depth profile in both directions for the wrong-layer controls.
    samples=scan.columns(pred[:,0],pred[:,1],np.arange(-16,17))
    z=samples[:,6:27]
    live=np.isfinite(samples).all(1)&(samples>0).all(1)&(z.std(1)>=6)
    zn=normalized(z)
    before=np.roll(zn,1,axis=0)
    before[start]=normalized(raw[left])
    after=np.roll(zn,-1,axis=0)
    after[start+distance-2]=normalized(raw[right])
    real=np.minimum(dot(zn,before),dot(zn,after))
    wrong=np.maximum.reduce([dot(normalized(s),q) for s in (samples[:,:21],samples[:,12:]) for q in (before,after)])
    support=(real>=.60)&(real>wrong+.06)
    valid=match&live&support
    weakest=np.minimum.reduceat(real,start)
    passed=bank_ok&np.logical_and.reduceat(valid,start)
    report=dict(bracketed=len(ok),geometry=len(pairs),anchors=len(ids),verified=int(agree.sum()),
                positions=int(match.sum()),probes=len(dest),ct=int(support.sum()),passed=int(passed.sum()))
    take=passed[which]
    return dict(index=dest[take],point=pred[take,0],normal=pred[take,1],z=np.floor(z[take]).astype('u1'),
                left=left[which[take]],right=right[which[take]],width=distance[which[take]]-1,
                real=real[take],wrong=wrong[take],direct=mark.flat[dest[take]],quality=weakest[which[take]],
                span=length[ok][which[take]]),report


def consistent_neighbors(data,pn):
    """Veto disagreement among alternative fits and at any occupied four-neighbour."""
    points=data['point']
    normals=data['normal']
    dest=data['index']
    priority=np.lexsort((-data['quality'],data['span'],data['width'],dest))
    unique,first,inv=np.unique(dest[priority],return_index=True,return_inverse=True)
    best=priority[first]
    ref=best[inv.ravel()]
    close=(np.linalg.norm(points[priority]-points[ref],axis=1)<=1.75)&(dot(normals[priority],normals[ref])>=.91)
    take=np.logical_and.reduceat(close,first)
    h,w=pn.shape[:2]
    flat=pn.reshape(-1,2,3).copy()
    flat[unique[take],0]=points[best[take]]
    flat[unique[take],1]=normals[best[take]]
    p=points[best];n=normals[best]
    y,x=np.divmod(unique,w)
    for dy,dx in ((0,1),(1,0),(-1,0),(0,-1)):
        near=flat[(y+dy).clip(0,h-1)*w+(x+dx).clip(0,w-1)]
        d=p-near[:,0]
        m=near[:,1]
        take&=(near[:,0,0]==0)|((dot(d,d)<=LIMIT_VOX**2)&(abs(dot(d,n))<=1.5)&
                                 (abs(dot(d,m))<=1.5)&(dot(n,m)>=.86))
    flat[unique[~take]]=0.
    # A close pair can still place one side behind its neighbours in
    # the tangent plane. Reject every new corner that folds a unit cell.
    # Check all four possible triples even when the new cell is not the pivot.
    take&=oriented(flat.reshape(pn.shape),unique)
    return {key:v[best[take]] for key,v in data.items()}


def oriented(pn,targets):
    y,x=np.divmod(targets,pn.shape[1])
    padded=np.pad(pn,((1,1),(1,1),(0,0),(0,0)))
    keep=np.ones(len(y),bool)
    # Each 2x2 neighbourhood has three triples containing the new point.
    for dy,dx in [(1,1),(1,-1),(-1,1),(-1,-1)]:
        p=padded[y+1,x+1]
        h=padded[y+1,x+1+dx]
        v=padded[y+1+dy,x+1]
        d=padded[y+1+dy,x+1+dx]
        for first,last in ((h,v),(h,d),(d,v)):
            both=(first[:,0,0]>0)&(last[:,0,0]>0)
            edge=np.cross(first[:,0]-p[:,0],last[:,0]-p[:,0])*(dx*dy)
            for norm in (p[:,1],first[:,1],last[:,1]):
                keep&=~both|(dot(edge,norm)>.01)
    return keep


def measured_faces(grade,pn,mark,surface,withheld,rows,cols,xyz,normals):
    """Prefer a unique measured face to an inferred surface at the same reader cell.

    Input triangle winding may differ per chart. Orient each normal into the
    sheet using the closest existing reader stencil, never the CT intensities.
    """
    select=(grade[rows,cols]==0)&~withheld[rows,cols]
    y,x=rows[select],cols[select]
    p,n=xyz[select],normals[select]
    near=ndimage.distance_transform_edt(grade==0,return_distances=False,return_indices=True)
    neighbor=pn[near[0,y,x],near[1,y,x],1]
    n=np.where((dot(neighbor,n)<0)[:,None],-n,n)
    old=surface[y,x]
    conflict=(mark[y,x]>0)&((np.linalg.norm(old[:,0]-p,axis=1)>1.5)|(dot(old[:,1],n)<.90))
    veto=np.zeros(grade.shape,bool)
    veto[y[conflict],x[conflict]]=True
    mark[y,x]=5
    surface[y,x,0]=p
    surface[y,x,1]=n
    return veto


def face_columns(scan,targets,ct,grade,pn,mark,surface):
    """Read a known triangle even where the sixth node for the old renderer is missing.

    Require two separated witnesses from the unmodified eight-neighbour ring.
    Neither witness can use a previously added crack cell or a shared-depth sample.
    """
    if not len(targets):return None
    h,w=grade.shape
    grid=pn.reshape(-1,2,3)
    xyz,n=surface.reshape(-1,2,3)[targets].transpose(1,0,2)
    profile=scan.columns(xyz,n,np.arange(-16,17))
    samples=profile[:,6:27]
    good=(np.isfinite(profile).all(1)&(profile>0).all(1)&(samples.std(1)>=6))
    delta=np.array([(dy,dx) for dy in (-1,0,1) for dx in (-1,0,1) if dx or dy])
    y,x=np.divmod(targets,w)
    j=y[:,None]+delta[:,0]
    i=x[:,None]+delta[:,1]
    nearby=(j>=0)&(i>=0)&(j<h)&(i<w)
    flat=(j*w+i).clip(0,h*w-1)
    nearby&=np.isin(grade.flat[flat],[1,2,3,5])
    other,ind=np.unique(flat[nearby],return_inverse=True)
    if not len(other):return None
    raw=ct.reshape(-1,21)[other]
    check=scan.columns(grid[other,0],grid[other,1])
    verified=(np.abs(np.floor(check)-raw).max(1)<=1)&(raw.std(1)>=6)
    nearby[nearby]=verified[ind.ravel()]
    p=grid[flat,0]
    m=grid[flat,1]
    vec=p-xyz[:,None]
    d=np.linalg.norm(vec,axis=-1)
    nearby&=(d<=2.5)&(d>=.15)&(dot(n[:,None],m)>=.91)&(abs(dot(n[:,None],vec))<=1.)&(abs(dot(m,vec))<=1.)
    ref=unit(ct.reshape(-1,21)[flat].astype('f4')-ct.reshape(-1,21)[flat].mean(2,keepdims=True))
    true=dot(normalized(samples)[:,None],ref)
    wrong=np.maximum(dot(normalized(profile[:,:21])[:,None],ref),dot(normalized(profile[:,12:])[:,None],ref))
    nearby&=good[:,None]&(true>=.60)&(true>wrong+.06)
    a,b=np.triu_indices(len(delta),1)
    take=dot(delta[a],delta[b])<=0
    a,b=a[take],b[take]
    # In 3-D the two constraints must come from different directions too.
    accepted=nearby[:,a]&nearby[:,b]&(dot(unit(vec[:,a]),unit(vec[:,b]))<.25)
    merit=np.where(accepted,np.minimum(true[:,a],true[:,b]),-1.)
    selected=merit.argmax(1)
    idx=np.flatnonzero(accepted.any(1))
    a,b=a[selected[idx]],b[selected[idx]]
    lo,hi=flat[idx,a],flat[idx,b]
    quality=np.minimum(true[idx,a],true[idx,b])
    return dict(index=targets[idx],point=xyz[idx],normal=n[idx],z=np.floor(samples[idx]).astype('u1'),
                left=lo,right=hi,width=np.zeros_like(idx),real=quality,wrong=np.maximum(wrong[idx,a],wrong[idx,b]),
                direct=mark.flat[targets[idx]],quality=quality,span=np.linalg.norm(grid[lo,0]-grid[hi,0],axis=1))


def refit_boundary(scan, face, accepted, pn, grade, ct, forbidden):
    """Retry a retained face rejected at the transition into the original reader.

    Only a one-cell gap between opposite source and fully supported fill
    stencils can qualify. The independent retained triangle has already
    passed its own CT test. An offset between the stencils can make one
    step too steep even when the two sides describe the same layer. Centre
    the ray between those witnesses and compare all three profiles on one
    tangent plane. Never seed a fit from a newly accepted column.
    """
    if face is None or not len(face['index']):
        return None
    cells = face['index']
    keep = (face['direct'] == 2) & ~np.isin(cells, accepted['index'])
    keep &= ~forbidden.flat[cells] & (grade.flat[cells] == 0)
    if not keep.any():
        return None

    ids = cells[keep]
    p = face['point'][keep]
    n = face['normal'][keep]
    h, w = grade.shape
    y, x = np.divmod(ids, w)
    strides = np.array([1, w])
    ends = ids[:, None, None] + strides[None, :, None] * np.array([-1, 1])
    inside = np.column_stack(((x > 0) & (x < w-1), (y > 0) & (y < h-1)))
    kinds = grade.ravel()[ends.clip(0, grade.size-1)]
    usable = inside & (kinds.min(2) == 2) & (kinds.max(2) == 5)
    # Multiple competing axes require a separate decision.
    rows = np.flatnonzero(usable.sum(1) == 1)
    if not len(rows):
        return None
    edges = ends[rows, usable[rows].argmax(1)]
    left, right = edges.T
    a, na = pn.reshape(-1, 2, 3)[left].transpose(1, 0, 2)
    b, nb = pn.reshape(-1, 2, 3)[right].transpose(1, 0, 2)
    old, normal = p[rows], n[rows]
    # Require the original rejection to include a depth step to the
    # measured bank, not a missing witness or a reversed sheet.
    measured = grade.flat[left] == 5
    delta = np.where(measured[:, None], a, b) - old
    bank_normal = np.where(measured[:, None], na, nb)
    depth = np.maximum(abs(dot(delta, normal)), abs(dot(delta, bank_normal)))
    mid, axis = (a+b)*.5, unit(na+nb)
    move = np.linalg.norm(mid-old, axis=1)
    span = np.linalg.norm(a-b, axis=1)
    along = dot((a-b)*.5, axis)
    valid = ((depth > 1.5) & (move > 0.) & (move <= 1.) & (span >= 1.) & (span <= 3.) &
             (abs(along) <= 1.) & (dot(na, nb) >= .91) & (dot(axis, normal) >= .95))
    if not valid.any():
        return None
    left, right, mid, axis, along, move, span, rows = (
        value[valid] for value in (left, right, mid, axis, along, move, span, rows))
    banks = np.column_stack((left, right))
    base, inverse = np.unique(banks, return_inverse=True)
    geom = pn.reshape(-1, 2, 3)[base]
    measured_ct = ct.reshape(-1, 21)[base]
    checked = scan.columns(geom[:, 0], geom[:, 1])
    verified = (np.abs(np.floor(checked)-measured_ct).max(1) <= 1) & (measured_ct.std(1) >= 6)
    ok = verified[inverse.reshape(-1, 2)].all(1)

    # The two extra rays are determined by geometry alone. Do not search
    # neighbouring depths for a better CT match. Only the middle ray is stored.
    shift = along[:, None]*axis
    pts = np.stack((a[valid]-shift, mid, b[valid]+shift), axis=1)
    samples = scan.columns(pts.reshape(-1, 3), np.repeat(axis, 3, axis=0),
                           np.arange(-16, 17))
    z = samples[:, 6:27]
    live = np.isfinite(samples).all(1) & (samples > 0).all(1) & (z.std(1) >= 6)
    ok &= live.reshape(-1, 3).all(1)
    common = normalized(z).reshape(-1, 3, 21)
    raw = normalized(measured_ct)[inverse.reshape(-1, 2)]
    references = np.concatenate((raw, common[:, [0, 2]]), axis=1)
    real = dot(common[:, 1, None], references).min(1)
    cross = dot(common[:, 0], common[:, 2])
    wrong = np.maximum.reduce([
        dot(normalized(s[1::3])[:, None], references).max(1)
        for s in (samples[:, :21], samples[:, 12:])])
    ok &= (cross >= .60) & (real >= .60) & (real > wrong+.06)
    if not ok.any():
        return None
    proposals = dict(index=ids[rows], point=mid, normal=axis, z=np.floor(z[1::3]).astype('u1'),
                     left=left, right=right, width=np.ones(len(rows), 'i8'),
                     real=real, wrong=wrong, direct=np.zeros(len(rows), 'u1'),
                     quality=real, span=span, refit_vox=move, refit_corr=cross)
    # Original acceptances are immutable. Test every new step and every
    # triangle against those, the source and other simultaneous proposals.
    fixed = pn.copy()
    flat = fixed.reshape(-1, 2, 3)
    flat[accepted['index'], 0] = accepted['point']
    flat[accepted['index'], 1] = accepted['normal']
    return consistent_neighbors({k:v[ok] for k,v in proposals.items()}, fixed)


def close_cracks(scan,ct,grade,flags,pn,mark,surface,withheld,maximum=6):
    """One pass over the frozen input. Generated samples can never seed another run."""
    need(1<=maximum<=8 and ct.shape==(*grade.shape,21) and ct.dtype==np.uint8 and
         pn.shape==(*grade.shape,2,3) and surface.shape==pn.shape,'invalid reader geometry')
    valid=grade>0
    forbidden=(flags>0)|(withheld&(mark==0)&~valid)
    pairs=brackets(valid,forbidden,maximum)
    outcome=test_lines(scan,pairs,pn,ct,grade,mark,surface)
    targets=np.unique(line_indices(pairs)[3])
    targets=targets[mark.flat[targets]>0]
    extra=face_columns(scan,targets,ct,grade,pn,mark,surface)
    if outcome is None:
        if extra is None:return None,dict(bracketed=len(pairs),added=0)
        data,report=extra,dict(bracketed=len(pairs))
    else:
        data,report=outcome
        if extra is not None:
            data={k:np.concatenate([v,extra[k]]) for k,v in data.items()}
    result=consistent_neighbors(data,pn)
    refit=refit_boundary(scan,extra,result,pn,grade,ct,forbidden|withheld)
    for key in ('refit_vox','refit_corr'):
        result[key]=np.zeros(len(result['index']),'f4')
    if refit is not None:
        result={k:np.concatenate((v,refit[k])) for k,v in result.items()}
    report['refitted']=int(np.count_nonzero(result['refit_vox']))
    targets=result['index']
    need(not (forbidden|valid).flat[targets].any() and len(np.unique(targets))==len(targets),
         'invalid crack ownership')
    report.update(added=len(targets),supported=len(np.unique(data['index'])),
                  retained_face=int(np.isin(result['direct'],[2,3,4]).sum()),
                  measured_face=int((result['direct']==5).sum()))
    return result,report
