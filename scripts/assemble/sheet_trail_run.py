"""Apply the two-round record to bounded pieces of a completed joined layout.
The native fit uses its relaxed parameterization. Correspondence to original
reader addresses is carried by the solver's evidence slot, never a nearest UV.
"""
from sheet_trail_plan import *
import time,subprocess,tempfile,zipfile
import trailfill_qualify as quality
import traceback

def write_mesh(path,pos,uv,faces):
    v=len(pos);n=len(faces)
    need(pos.shape==(v,3) and uv.shape==(v,2) and faces.shape==(n,3) and n>0 and
         faces.min()>=0 and faces.max()<v and np.isfinite(pos).all() and np.isfinite(uv).all(),'invalid mesh')
    with Path(path).open('xb') as f:
        f.write(guard.MESH.pack(b'VESMESH1',1,0x01020304,3,64,v,n,64,64+v*12,64+v*28))
        pos.astype('<f4',copy=False).tofile(f)
        uv.astype('<f8',copy=False).tofile(f)
        faces.astype('<u4',copy=False).tofile(f)
        need(f.tell()==64+28*v+12*n,'mesh write')

def sample(index,x,y,sources,ends):
    # Barycentric source points and normals using the UV-oriented ZYX cross product.
    n=len(x)
    points=np.empty((n,3),'<f4');normals=np.empty_like(points)
    ids=np.full(n,-1,'<i4');kind=np.where(index<=ends[0],1,2).astype('u1')
    for k,s in enumerate(sources):
        low=ends[k-1] if k else 0
        which=np.flatnonzero((index>low)&(index<=ends[k]))
        for a in range(0,len(which),131072):
            j=which[a:a+131072];f=s.f[index[j].astype('i8')-low-1]
            tri=s.uv[f];p=s.v[f].astype('f8')
            du=tri[:,1]-tri[:,0];dv=tri[:,2]-tri[:,0]
            det=du[:,0]*dv[:,1]-du[:,1]*dv[:,0]
            u=x[j]-tri[:,0,0];v=y[j]-tri[:,0,1]
            b=(u*dv[:,1]-v*dv[:,0])/det
            c=(v*du[:,0]-u*du[:,1])/det
            need(np.all((b>=-1.1e-9)&(c>=-1.1e-9)&(b+c<=1.0000000011)),'wrong raster owner')
            h=p[:,1]-p[:,0];l=p[:,2]-p[:,0]
            points[j]=p[:,0]+b[:,None]*h+c[:,None]*l
            cross=np.cross(h,l)
            lens=np.linalg.norm(cross,axis=1)
            normals[j]=cross*(np.sign(det)/np.maximum(lens,1.e-15))[:,None]
            ids[j]=s.id[f[:,0]]
    need(np.isfinite(points).all() and np.isfinite(normals).all() and np.all(ids[kind==1]>=0),'invalid seed')
    return points,normals,ids,kind

def make_seed(stem,g,origin,sources,ends,registered=None):
    yy,xx=np.nonzero(g)
    if len(xx)<3 or not ((g>0)&(g<=ends[0])).any():return None
    u,v=2*xx+origin[0],2*yy+origin[1]
    vid=np.full(g.shape,-1,'<i4')
    vid[yy,xx]=np.arange(len(xx),dtype='i4')
    donors=None
    if registered is not None and len(registered):
        # The receiving site sets the 2-D seed position only. Lift each donor
        # through its own face in the original pre-registration UV frame.
        rows=vid.ravel()[registered[:,0]]
        need(np.all(rows>=0) and np.array_equal(g[yy[rows],xx[rows]],registered[:,3]),'unbound donor face')
        u[rows],v[rows]=registered[:,1],registered[:,2]
        donors=np.zeros(len(xx),'i4')
        donors[rows]=registered[:,4]+1
    pos,nrm,ids,kind=sample(g[yy,xx],u,v,sources,ends)
    a=vid[:-1,:-1];b=vid[:-1,1:];c=vid[1:,:-1];d=vid[1:,1:]
    fs=[]
    for first,second,last,mask in [(a,b,d,None),(a,d,c,None),(a,b,c,d<0),(b,d,c,a<0)]:
        m=(first>=0)&(second>=0)&(last>=0)
        if mask is not None:m &= mask
        face=np.column_stack((first[m],second[m],last[m]))
        for part in range(0,len(face),131072):
            f=face[part:part+131072];p=pos[f];e=p-np.roll(p,1,axis=1)
            ok=(np.einsum('nkj,nkj->nk',e,e)<64).all(1)
            if donors is not None:
                from sheet_trail_registered import compatible
                ok &= compatible(f,donors,pos,nrm)
            fs.append(f[ok])
    if not fs or not any(len(f) and (kind[f]==1).all(1).any() for f in fs):return None
    faces=np.concatenate(fs)
    write_mesh(guard.companion(stem,'.vmesh'),pos,np.column_stack((2*xx,2*yy)),faces)
    for suf,arr in [('_nrm.f32',nrm),('_attr.u8',kind),('_chart.i32',ids)]:arr.tofile(guard.companion(stem,suf))
    return guard.Surface(storage.surface_reads(stem))

def identity(src,trial):
    # A wall re-solve may demote a real point. Fail closed and retry with measurements locked.
    ev,shape,origin=trial.proof()
    try:quality.source_grid(src,trial,ev,shape,origin)
    except ValueError as ex:
        if str(ex) not in ('measured coverage','changed measured point'):raise
        return False
    return True

def fit_rejection(code,output,holes):
    # Only classify a known native diagnostic from this invocation. A window
    # with several requested sites may still have useful, recoverable areas.
    lines=output.strip().splitlines()
    errors=[s for s in lines if s.startswith('ERROR:')]
    if (holes==1 and code==1 and errors==['ERROR: trail fill: the frames have no solution']
            and lines[-1]==errors[0] and lines[0].startswith('[ink_closeup] fill trails ')):
        return 'single_site_frame_solve'
    if 'SLIM flattening failed' in output:return 'flattening'
    return None

def native(run,src,srcbox,tmp,trace,lock,note):
    recipe=run['policy']; target=tmp/('locked' if lock else 'trial')
    target.mkdir()
    settings=dict(recipe['params'],sheets=run['paths'][4])
    if lock:settings['walls']=0
    job=dict(run['config'],seed_box=srcbox,id='joined',out_dir=str(target),complete_gaps=True,surface_source=str(src.stem),fill_trails=settings)
    f=target/'config.json';save(f,job)
    tool=run['tools']['closeup_trailfill']
    env=dict(os.environ,VESUVIUS_TRAIL_EVIDENCE='1',VESUVIUS_CLOSEUP_CUDA_FIT='0',OMP_NUM_THREADS='2',OMP_THREAD_LIMIT='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    with trace.open('ab') as fp:
        start=fp.tell()
        r=subprocess.run([tool['path'],str(f),'--fill-trails'],cwd=tmp,stdin=subprocess.DEVNULL,stdout=fp,stderr=subprocess.STDOUT,env=env)
    if r.returncode:
        with trace.open('rb') as f:
            f.seek(start)
            output=f.read()
        reason=fit_rejection(r.returncode,output.decode(errors='replace'),note['holes'])
        if reason:
            note.setdefault('fit_rejections',[]).append(dict(locked=lock,reason=reason,exit=r.returncode,
                log_start=start,log_bytes=len(output),log_sha256=hashlib.sha256(output).hexdigest()))
            return None
        raise RuntimeError(('native failure',r.returncode,trace))
    return guard.Surface(storage.surface_reads(target/'joined'))

class Campaign:
    def __init__(self,root):
        self.root=ssd(root)
        run=self.run=read(root/'campaign.json')
        need(sha(POLICY)==run['policy_sha256'] and run['policy']==read(POLICY),'recipe changed')
        self.key=sha(root/'campaign.json')
        for name,pin in run['hashes'].items():need(sha(root/name)==pin,name)
        for t in run['tools'].values():need(sha(ssd(t['path']))==t['sha256'],'engine identity')
        self.doc,self.regions,self.index=loadgrid(root)
        self.sources=meshes(Path(self.doc['review']))
        need(json.loads(json.dumps([s.stamp() for s in self.sources]))==self.doc['inputs'],'review identity')
        self.jobs=np.load(root/'tasks.npy')
        self.totals=np.load(root/'census.npy')
        self.packed=np.memmap(root/'interior.bits','u1','r')
        self.layout=Path(run['config']['layout'])
        self.folder=root/'pieces';self.folder.mkdir(exist_ok=True)
    def interior(self,i,box):
        _,_,_,w,h,_=map(int,self.regions[i]);offset=int(self.totals[i,3])
        x,y,u,v=box
        pos=y*w+x
        start=pos//8;end=((v-1)*w+u+7)//8
        data=np.unpackbits(self.packed[offset+start:offset+end])
        answer=np.lib.stride_tricks.as_strided(data[pos%8:],shape=(v-y,u-x),strides=(w,1),writeable=False)
        return answer.astype(bool)
    def seed_grid(self,i,box):
        l,t,r,b=box
        return slab(self.regions[i],self.index)[t:b,l:r],None
    def window(self,k,scratch):
        i,x,y,u,v,l,t,r,b,n=map(int,self.jobs[k])
        rid,x0,y0,w,h,base=map(int,self.regions[i])
        dest=self.folder/f'{k//1000:04d}';dest.mkdir(exist_ok=True)
        stem=dest/f'{k:07d}'; marker=stem.with_suffix('.json')
        if marker.exists():
            d=read(marker)
            need(d['campaign']==self.key and d['k']==k and ('patch' not in d or sha(stem.with_suffix('.npz'))==d['patch']),'stale receipt')
            return d
        space(scratch,4)
        g,registered=self.seed_grid(i,(l,t,r,b))
        inside=self.interior(i,[l,t,r,b])
        need(not (inside & (g!=0)).any(),'hole overlaps a seed')
        ox,oy=x0+2*l,y0+2*t
        sbox=[max(0,ox),max(0,oy),ox+2*(r-l),oy+2*(b-t)]
        note=dict(k=k,campaign=self.key,region=rid,source=sbox,origin=[ox,oy],core=[x0+2*x,y0+2*y,x0+2*u,y0+2*v],holes=n)
        if registered is not None:note['registered_nodes']=len(registered)
        start=time.time()
        trace=stem.with_suffix('.log')
        with tempfile.TemporaryDirectory(dir=scratch,prefix=f't{k:07d}_',ignore_cleanup_errors=True) as tmp:
            tmp=Path(tmp);src=make_seed(tmp/'seed',g,[ox,oy],self.sources,self.doc['face_ends'],registered)
            if src is None:
                note.update(status='no_measured_face',retained=0)
            else:
                note.update(seed=src.nv,measured=int(np.sum(src.attr==1)),locked=False)
                trial=native(self.run,src,sbox,tmp,trace,False,note)
                if trial is None or not identity(src,trial):
                    note['locked']=True
                    trial=native(self.run,src,sbox,tmp,trace,True,note)
                if trial is None:
                    frame=note['fit_rejections'][-1]['reason']=='single_site_frame_solve'
                    note.update(status='withheld' if frame else 'flattening_rejected',retained=0)
                else:
                    need(identity(src,trial),'measurement change after locked retry')
                    note['native']=read(trial.file('_report.json'))
                    self.patch(src,trial,note,stem,inside,[x-l,y-t,u-l,v-t])
                del trial,src
        note['seconds']=round(time.time()-start,2)
        save(marker,note)
        return note
    def patch(self,src,s,note,stem,inside,core):
        ev,shape,origin=s.proof()
        oy,ox=origin[1]/2,origin[0]/2
        need(origin[2]==2 and ox==int(ox) and oy==int(oy),'lost lattice')
        y,x=np.divmod(ev['slot'].astype('i4'),shape[1]);y+=int(oy);x+=int(ox)
        x0,y0,x1,y1=core
        ok=(y>=0)&(y<inside.shape[0])&(x>=0)&(x<inside.shape[1])
        elig=np.zeros(s.nv,bool)
        elig[ok]=inside[y[ok],x[ok]]
        requested=elig&(y>=y0)&(y<y1)&(x>=x0)&(x<x1)
        need(not np.any(elig&(s.attr!=2)) and requested.sum()<=note['holes'],'unexpected ownership')
        note.update(retained=0,status='no_proposal',attempted=int(requested.sum()))
        if not requested.any():return
        lib=self.run['tools']['contact']
        flags,distance,info=guard.clearance(s,self.layout,lib['path'],lib['sha256'],lambda *a:None)
        fixed,chosen,ref,_,slots,audit=quality.select(src,s,flags,distance)
        safe=quality.anchored(s,fixed,chosen)
        visible=quality.anchored(s,fixed,(~fixed)&((flags&5)==0)&(s.side('_trail.u8','u1')!=4))
        if not self.run['policy']['display_repaired']:visible=safe
        bank=s.side('_banks.u8','u1')
        support=np.where(fixed,1,np.where(safe,2,np.where(((flags&2)>0)|(distance<quality.MIN_CLEARANCE),4,3))).astype('u1')
        # Entire source mesh stays installed. Do not import a generated face across
        # any cut, external gap, rejected site or beyond its unique tile.
        accepted=visible&elig
        keep=(fixed|visible)&(bank==0)
        parts=[]
        for a in range(0,s.nf,131072):
            f=s.tri[a:a+131072]
            active=keep[f].all(1)&(accepted[f].any(1))
            f=f[active]
            if not len(f):continue
            j=x[f].min(1);i=y[f].min(1)
            f=f[(j>=x0)&(j<x1)&(i>=y0)&(i<y1)]
            if len(f):parts.append(f)
        note.update(status='withheld',clearance=info,audit=audit)
        if not parts:return
        f=np.concatenate(parts)
        ids,inv=np.unique(f.ravel(),return_inverse=True)
        faces=inv.reshape(-1,3).astype('i4')
        n=int((accepted[ids]&requested[ids]).sum())
        pos=s.xyz[ids]
        uv=np.column_stack((2*x[ids],2*y[ids])).astype('<i4')
        need(not bank[ids].any() and not (flags[ids]&5).any() and np.isfinite(pos).all(),'invalid retained faces')
        part=stem.with_suffix('.pending.npz')
        np.savez(part,xyz=pos,uv=uv,relaxed=s.uv[ids],faces=faces,support=support[ids],interior=accepted[ids],banks=bank[ids])
        with np.load(part) as d:
            for key in ('xyz','uv','relaxed','faces','support','interior','banks'):need(len(d[key])>0,key)
        digest=sha(part);part.replace(stem.with_suffix('.npz'))
        note.update(status='patch',patch=digest,triangles=len(faces),retained=n,
                    classes=np.bincount(support[ids][requested[ids]&accepted[ids]],minlength=5).tolist())

def order(jobs):
    size=(jobs[:,7]-jobs[:,5])*(jobs[:,8]-jobs[:,6])
    return np.argsort(-size,kind='stable')

def run_windows(root,selection):
    if (root/'registered.json').is_file():
        from sheet_trail_registered import Registered
        c=Registered(root)
    else:c=Campaign(root)
    scratch=root/'scratch'
    scratch.mkdir(exist_ok=True)
    if '/' in selection:
        k,s=map(int,selection.split('/'))
        need(0<=k<s,'shard')
        ids=order(c.jobs)[k::s]
    else:ids=list(map(int,selection.split(',')))
    log('Starting',len(ids),'windows',selection)
    held=0;unresolved=[]
    for i,k in enumerate(ids):
        k=int(k)
        if (root/'STOP').exists():raise RuntimeError('stop requested')
        if i<4 or i%10==0 or c.jobs[k,9]>5000:
            log(selection,i+1,'of',len(ids),'window',k,'sheet',int(c.regions[c.jobs[k,0],0]),'missing',int(c.jobs[k,9]))
        try:
            a=c.window(k,scratch)
        except (RuntimeError,ValueError) as ex:
            log('Unresolved window',k,repr(ex));traceback.print_exc()
            unresolved.append(k)
            if len(unresolved)>=12 and len(unresolved)>(i+1)*.1:raise
            continue
        held+=a['retained']
        if i<4 or i%10==0 or a['holes']>5000:
            log(selection,'window',k,a['status'],a['retained'],'retained',a['seconds'],'s, accumulated',held)
    need(not unresolved,('replay unresolved windows before import',unresolved))
    log('Complete',selection,len(ids),'windows',held,'retained')
if __name__=='__main__':run_windows(Path(sys.argv[1]),sys.argv[2])
