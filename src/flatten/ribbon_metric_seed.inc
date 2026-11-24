/* A source-derived initialization, independent of a damaged transferred UV.
 * A projection is useful only when all original faces agree with its normal.
 * Do not cut faces, blend incompatible projections, or force a full curl into
 * one plane. The subsequent solver owns the boundary/injectivity check. */
static double rm_seed_dot(const double a[3],const double b[3])
{
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}

static double rm_seed_normal(const float *xyz,const int32_t *face,double normal[3])
{
    double a[3],b[3];
    for(size_t d=0;d<3;d++){
        a[d]=(double)xyz[3*(size_t)face[1]+d]-xyz[3*(size_t)face[0]+d];
        b[d]=(double)xyz[3*(size_t)face[2]+d]-xyz[3*(size_t)face[0]+d];
    }
    normal[0]=a[1]*b[2]-a[2]*b[1];
    normal[1]=a[2]*b[0]-a[0]*b[2];
    normal[2]=a[0]*b[1]-a[1]*b[0];
    return sqrt(rm_seed_dot(normal,normal));
}

static int rm_project_seed(Arena_T arena,const MeshBinData *m,float *uv,double *uv64,
                            RibbonMetricSeedReport *report)
{
    RibbonMetricSeedReport local={0};
    if(!report)report=&local;
    memset(report,0,sizeof *report);report->minimum_normal_cosine=1;
    if(!arena || !m || !m->verts || !m->faces || (!m->uv && !m->uv64) || (m->uv && m->uv64) ||
       (!uv && !uv64) || (m->uv64 && !uv64) ||
       m->nv<3 || m->nv>INT_MAX || m->nv>SIZE_MAX/(3*sizeof(double)) ||
       !m->nf || m->nf>SIZE_MAX/(3*sizeof(int32_t)))return -1;
    for(size_t i=0;i<3*m->nv;i++)if(!isfinite(m->verts[i]))return -1;
    for(size_t i=0;i<2*m->nv;i++)if(!isfinite(MeshBin_uv(m,i)))return -1;
    for(size_t i=0;i<3*m->nf;i++)if(m->faces[i]<0 || (size_t)m->faces[i]>=m->nv)return -1;
    Arena_Mark mark=Arena_save(arena);int rc=-1;
    UnionFind components=UF_new(arena,(int32_t)m->nv);
    for(size_t f=0;f<m->nf;f++){
        uf_union(&components,m->faces[3*f],m->faces[3*f+1]);
        uf_union(&components,m->faces[3*f],m->faces[3*f+2]);
    }
    size_t *root=ARENA_ALLOC(arena,m->nv*sizeof *root);
    for(size_t i=0;i<m->nv;i++)root[i]=(size_t)uf_find(&components,(int32_t)i);
    double *mass=ARENA_CALLOC(arena,m->nv,sizeof *mass);
    double *weight=ARENA_CALLOC(arena,m->nv,sizeof *weight);
    double *normal=ARENA_CALLOC(arena,3*m->nv,sizeof *normal);
    double *center=ARENA_CALLOC(arena,3*m->nv,sizeof *center);
    double *origin=ARENA_CALLOC(arena,2*m->nv,sizeof *origin);
    double *basis_u=ARENA_CALLOC(arena,3*m->nv,sizeof *basis_u);
    double *basis_v=ARENA_CALLOC(arena,3*m->nv,sizeof *basis_v);
    double *rotation=ARENA_CALLOC(arena,2*m->nv,sizeof *rotation);
    double *seed=ARENA_ALLOC(arena,2*m->nv*sizeof *seed);
    float *encoded=uv?ARENA_ALLOC(arena,2*m->nv*sizeof *encoded):NULL;
    for(size_t f=0;f<m->nf;f++){
        const int32_t *face=m->faces+3*f;double n[3];
        double twice=rm_seed_normal(m->verts,face,n);
        if(!(twice>0) || !isfinite(twice)){report->degenerate_faces++;continue;}
        size_t r=root[(size_t)face[0]];
        for(size_t d=0;d<3;d++)normal[3*r+d]+=n[d];
        for(int k=0;k<3;k++)weight[(size_t)face[k]]+=twice/6;
    }
    if(report->degenerate_faces)goto done;
    for(size_t i=0;i<m->nv;i++){
        size_t r=root[i];double w=weight[i];
        if(w==0){report->isolated_vertices++;continue;}
        mass[r]+=w;
        /* Center differences from a component vertex, not absolute world
         * coordinates. A constant collapsed reference must contribute exact
         * zero to the rotation fit even after a million-voxel translation. */
        for(size_t d=0;d<3;d++)center[3*r+d]+=w*((double)m->verts[3*i+d]-m->verts[3*r+d]);
        for(size_t d=0;d<2;d++)origin[2*r+d]+=w*(MeshBin_uv(m,2*i+d)-MeshBin_uv(m,2*r+d));
    }
    for(size_t r=0;r<m->nv;r++)if(mass[r]>0){
        report->components++;
        double *n=normal+3*r,*u=basis_u+3*r,*v=basis_v+3*r;
        double length=sqrt(rm_seed_dot(n,n));
        if(!isfinite(length) || length<=128*DBL_EPSILON*mass[r]){
            report->unsupported_components++;continue;
        }
        for(size_t d=0;d<3;d++){n[d]/=length;center[3*r+d]/=mass[r];}
        for(size_t d=0;d<2;d++)origin[2*r+d]/=mass[r];
        size_t axis=0;
        for(size_t d=1;d<3;d++)if(fabs(n[d])<fabs(n[axis]))axis=d;
        for(size_t d=0;d<3;d++)u[d]=(d==axis?1.0:0.0)-n[axis]*n[d];
        double ul=sqrt(rm_seed_dot(u,u));
        for(size_t d=0;d<3;d++)u[d]/=ul;
        v[0]=n[1]*u[2]-n[2]*u[1];v[1]=n[2]*u[0]-n[0]*u[2];v[2]=n[0]*u[1]-n[1]*u[0];
    }
    if(report->unsupported_components)goto done;
    for(size_t f=0;f<m->nf;f++){
        const int32_t *face=m->faces+3*f;double n[3];
        double length=rm_seed_normal(m->verts,face,n);
        double cosine=rm_seed_dot(n,normal+3*root[(size_t)face[0]])/length;
        report->minimum_normal_cosine=fmin(report->minimum_normal_cosine,cosine);
        if(!(cosine>0))report->opposed_faces++;
    }
    if(report->opposed_faces)goto done;
    for(size_t i=0;i<m->nv;i++){
        size_t r=root[i];double delta[3];
        if(weight[i]==0){seed[2*i]=MeshBin_uv(m,2*i);seed[2*i+1]=MeshBin_uv(m,2*i+1);continue;}
        for(size_t d=0;d<3;d++)delta[d]=((double)m->verts[3*i+d]-m->verts[3*r+d])-center[3*r+d];
        double u=rm_seed_dot(delta,basis_u+3*r),v=rm_seed_dot(delta,basis_v+3*r);
        double old_u=(MeshBin_uv(m,2*i)-MeshBin_uv(m,2*r))-origin[2*r];
        double old_v=(MeshBin_uv(m,2*i+1)-MeshBin_uv(m,2*r+1))-origin[2*r+1];
        seed[2*i]=u;seed[2*i+1]=v;
        rotation[2*r]+=weight[i]*(u*old_u+v*old_v);
        rotation[2*r+1]+=weight[i]*(u*old_v-v*old_u);
    }
    for(size_t r=0;r<m->nv;r++)if(mass[r]>0){
        double length=hypot(rotation[2*r],rotation[2*r+1]);
        if(!isfinite(length))goto done;
        rotation[2*r]=length>0?rotation[2*r]/length:1;
        rotation[2*r+1]=length>0?rotation[2*r+1]/length:0;
    }
    for(size_t i=0;i<m->nv;i++){
        size_t r=root[i];
        if(weight[i]>0){
            double u=seed[2*i],v=seed[2*i+1],c=rotation[2*r],s=rotation[2*r+1];
            seed[2*i]=MeshBin_uv(m,2*r)+origin[2*r]+c*u-s*v;
            seed[2*i+1]=MeshBin_uv(m,2*r+1)+origin[2*r+1]+s*u+c*v;
        }
        for(size_t d=0;d<2;d++){
            if(encoded){encoded[2*i+d]=(float)seed[2*i+d];seed[2*i+d]=(double)encoded[2*i+d];}
            if(!isfinite(seed[2*i+d]))goto done;
        }
    }
    for(size_t f=0;f<m->nf;f++)if(!UvGuard_positive(seed,m->faces+3*f))report->rounded_faces++;
    if(report->rounded_faces)goto done;
    if(uv64)memcpy(uv64,seed,2*m->nv*sizeof *uv64);
    else memcpy(uv,encoded,2*m->nv*sizeof *uv);
    rc=0;
done:
    Arena_restore(arena,mark);return rc;
}

int RibbonMetric_project_seed(Arena_T arena,const MeshBinData *m,float *uv,
                              RibbonMetricSeedReport *report)
{
    return rm_project_seed(arena,m,uv,NULL,report);
}

int RibbonMetric_project_seed_uv64(Arena_T arena,const MeshBinData *m,double *uv,
                                   RibbonMetricSeedReport *report)
{
    return rm_project_seed(arena,m,NULL,uv,report);
}
