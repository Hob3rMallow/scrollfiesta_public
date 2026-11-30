/* Opt-in material classification, before inventory/assembly. A local smooth
 * sheet needs observed CT plate profiles over at least 80% of its area and an
 * existing holder-mask seed. Fitting never creates or moves mesh geometry. */
typedef struct HmsSample {
    size_t face;double p[3],normal[3],area;int observed,plate,seed;
} HmsSample;
typedef struct HmsModel { double origin[3],frame[3][3],coefficient[6]; } HmsModel;

static double hms_dot(const double a[3],const double b[3])
{return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
static int hms_raw(const uint8_t *raw,const long origin[3],const int dim[3],const double point[3],double *value)
{
    int lo[3],hi[3];double fraction[3];
    for(int d=0;d<3;d++){
        double p=point[d]-origin[d];if(!isfinite(p) || p<0 || p>dim[d]-1)return 0;
        lo[d]=(int)floor(p);hi[d]=lo[d]+1<dim[d]?lo[d]+1:lo[d];fraction[d]=p-lo[d];
    }
    *value=0;
    for(int z=0;z<2;z++)for(int y=0;y<2;y++)for(int x=0;x<2;x++){
        size_t at=((size_t)(z?hi[0]:lo[0])*(size_t)dim[1]+(size_t)(y?hi[1]:lo[1]))*(size_t)dim[2]+(size_t)(x?hi[2]:lo[2]);
        *value+=raw[at]*(z?fraction[0]:1-fraction[0])*(y?fraction[1]:1-fraction[1])*(x?fraction[2]:1-fraction[2]);
    }
    return 1;
}
static double hms_width(const double profile[HOLDER_SHEET_PROFILE_SAMPLES],double threshold)
{
    int lo=HOLDER_SHEET_PROFILE_CENTER,hi=HOLDER_SHEET_PROFILE_CENTER;if(profile[HOLDER_SHEET_PROFILE_CENTER]<threshold)return 0;
    while(lo && profile[lo-1]>=threshold)lo--;
    while(hi<HOLDER_SHEET_PROFILE_SAMPLES-1 && profile[hi+1]>=threshold)hi++;
    return HOLDER_SHEET_PROFILE_STEP*(hi-lo+1);
}
static int hms_geometry(const MeshBinData *mesh,size_t face,HmsSample *sample)
{
    const int32_t *f=mesh->faces+3*face;const float *a=mesh->verts+3*(size_t)f[0];
    const float *b=mesh->verts+3*(size_t)f[1],*c=mesh->verts+3*(size_t)f[2];double ab[3],ac[3];
    memset(sample,0,sizeof *sample);sample->face=face;
    for(int d=0;d<3;d++){sample->p[d]=((double)a[d]+b[d]+c[d])/3;ab[d]=(double)b[d]-a[d];ac[d]=(double)c[d]-a[d];}
    sample->normal[0]=ab[1]*ac[2]-ab[2]*ac[1];sample->normal[1]=ab[2]*ac[0]-ab[0]*ac[2];sample->normal[2]=ab[0]*ac[1]-ab[1]*ac[0];
    double length=sqrt(hms_dot(sample->normal,sample->normal));if(!(length>1e-10))return 0;
    sample->area=.5*length;for(int d=0;d<3;d++)sample->normal[d]/=length;return 1;
}
static void hms_sample(const MeshBinData *mesh,size_t face,const uint8_t *raw,const uint8_t *mask,
                        const long origin[3],const int dim[3],HmsSample *sample)
{
    if(!hms_geometry(mesh,face,sample))return;
    double profile[HOLDER_SHEET_PROFILE_SAMPLES];
    for(int k=0;k<HOLDER_SHEET_PROFILE_SAMPLES;k++){
        double p[3];for(int d=0;d<3;d++)p[d]=sample->p[d]+HOLDER_SHEET_PROFILE_STEP*(k-HOLDER_SHEET_PROFILE_CENTER)*sample->normal[d];
        if(!hms_raw(raw,origin,dim,p,profile+k))return;
    }
    sample->observed=1;double w80=hms_width(profile,HOLDER_SHEET_RAW_LOW),w100=hms_width(profile,HOLDER_SHEET_RAW_HIGH);
    sample->plate=w80>=HOLDER_SHEET_WIDTH_LOW_MIN && w80<=HOLDER_SHEET_WIDTH_LOW_MAX && w100>=HOLDER_SHEET_WIDTH_HIGH_MIN && w100<=HOLDER_SHEET_WIDTH_HIGH_MAX && w80-w100<HOLDER_SHEET_WIDTH_DIFFERENCE;
    float p[3];for(int d=0;d<3;d++)p[d]=(float)sample->p[d];sample->seed=sample->plate && hm_sample(mask,origin,dim,p)==1;
}
static void hms_basis(double u,double v,double row[6])
{row[0]=1;row[1]=u;row[2]=v;row[3]=u*u;row[4]=u*v;row[5]=v*v;}
static void hms_local(const HmsModel *model,const double p[3],double q[3])
{
    double delta[3];for(int d=0;d<3;d++)delta[d]=p[d]-model->origin[d];
    for(int d=0;d<3;d++)q[d]=hms_dot(delta,model->frame[d]);
}
static double hms_residual(const HmsModel *model,const double p[3])
{
    double q[3],row[6],height=0;hms_local(model,p,q);hms_basis(q[0]/HOLDER_SHEET_FIT_SCALE,q[1]/HOLDER_SHEET_FIT_SCALE,row);
    for(int k=0;k<6;k++)height+=model->coefficient[k]*row[k];return fabs(height-q[2]);
}
/* Symmetric 3x3 Jacobi eigensystem; frame axes are ordered by decreasing variance. */
static int hms_frame(const HmsSample *sample,size_t n,const uint8_t *keep,HmsModel *model)
{
    double sum=0,cov[3][3]={{0}},vectors[3][3]={{1,0,0},{0,1,0},{0,0,1}};
    memset(model,0,sizeof *model);
    for(size_t i=0;i<n;i++)if(keep[i]){sum+=sample[i].area;for(int d=0;d<3;d++)model->origin[d]+=sample[i].area*sample[i].p[d];}
    if(!(sum>0))return 0;for(int d=0;d<3;d++)model->origin[d]/=sum;
    for(size_t i=0;i<n;i++)if(keep[i]){
        double q[3];for(int d=0;d<3;d++)q[d]=sample[i].p[d]-model->origin[d];
        for(int a=0;a<3;a++)for(int b=0;b<3;b++)cov[a][b]+=sample[i].area*q[a]*q[b]/sum;
    }
    for(int sweep=0;sweep<24;sweep++){
        int p=0,q=1;for(int a=0;a<3;a++)for(int b=a+1;b<3;b++)if(fabs(cov[a][b])>fabs(cov[p][q])){p=a;q=b;}
        if(fabs(cov[p][q])<1e-12)break;
        double angle=.5*atan2(2*cov[p][q],cov[q][q]-cov[p][p]),cs=cos(angle),sn=sin(angle);
        double pp=cov[p][p],qq=cov[q][q],pq=cov[p][q];
        for(int k=0;k<3;k++)if(k!=p && k!=q){double a=cov[k][p],b=cov[k][q];cov[k][p]=cov[p][k]=cs*a-sn*b;cov[k][q]=cov[q][k]=sn*a+cs*b;}
        cov[p][p]=cs*cs*pp-2*sn*cs*pq+sn*sn*qq;cov[q][q]=sn*sn*pp+2*sn*cs*pq+cs*cs*qq;cov[p][q]=cov[q][p]=0;
        for(int k=0;k<3;k++){double a=vectors[k][p],b=vectors[k][q];vectors[k][p]=cs*a-sn*b;vectors[k][q]=sn*a+cs*b;}
    }
    int order[3]={0,1,2};for(int i=0;i<3;i++)for(int j=i+1;j<3;j++)if(cov[order[j]][order[j]]>cov[order[i]][order[i]]){int t=order[i];order[i]=order[j];order[j]=t;}
    if(!(cov[order[1]][order[1]]>1e-6))return 0;
    for(int d=0;d<3;d++)for(int k=0;k<3;k++)model->frame[d][k]=vectors[k][order[d]];return 1;
}
static int hms_fit(const HmsSample *sample,size_t n,const uint8_t *keep,HmsModel *model)
{
    double system[6][7]={{0}};
    for(size_t i=0;i<n;i++)if(keep[i]){
        double q[3],row[6];hms_local(model,sample[i].p,q);hms_basis(q[0]/HOLDER_SHEET_FIT_SCALE,q[1]/HOLDER_SHEET_FIT_SCALE,row);
        for(int a=0;a<6;a++){for(int b=0;b<6;b++)system[a][b]+=sample[i].area*row[a]*row[b];system[a][6]+=sample[i].area*row[a]*q[2];}
    }
    int rows[21]={0},cols[21]={0},nt=0;double values[21]={0},rhs[6]={0},answer[6]={0};
    for(int a=0;a<6;a++){
        rhs[a]=system[a][6];
        for(int b=0;b<=a;b++){rows[nt]=a;cols[nt]=b;values[nt++]=system[a][b];}
    }
    if(Sparse_solve_sym(6,nt,rows,cols,values,rhs,answer,SPARSE_SPD))return 0;
    for(int a=0;a<6;a++){
        double residual=-rhs[a],bound=fabs(rhs[a]);
        if(!isfinite(answer[a]))return 0;
        for(int b=0;b<6;b++){residual+=system[a][b]*answer[b];bound+=fabs(system[a][b]*answer[b]);}
        if(!isfinite(residual) || fabs(residual)>1e-8*fmax(1,bound))return 0;
    }
    memcpy(model->coefficient,answer,sizeof answer);return 1;
}
static int hms_face_fits(const MeshBinData *mesh,size_t face,const HmsModel *model,const HmsSample *seed,double reach,
                         const long origin[3],const int dim[3])
{
    HmsSample sample;if(!hms_geometry(mesh,face,&sample))return 0;double delta[3];
    for(int d=0;d<3;d++)delta[d]=sample.p[d]-seed->p[d];if(hms_dot(delta,delta)>reach*reach)return 0;
    for(int k=0;k<3;k++){
        const float *point=mesh->verts+3*(size_t)mesh->faces[3*face+(size_t)k];double p[3];
        for(int d=0;d<3;d++){
            p[d]=point[d];double extent=HOLDER_SHEET_PROFILE_EXTENT*fabs(sample.normal[d]);
            if(p[d]-extent<origin[d] || p[d]+extent>origin[d]+dim[d]-1)return 0;
        }
        if(hms_residual(model,p)>HOLDER_SHEET_RESIDUAL_VOX)return 0;
    }
    double q[3],normal[3];hms_local(model,sample.p,q);double u=q[0]/HOLDER_SHEET_FIT_SCALE,v=q[1]/HOLDER_SHEET_FIT_SCALE;
    const double *c=model->coefficient;double du=(c[1]+2*c[3]*u+c[4]*v)/HOLDER_SHEET_FIT_SCALE,dv=(c[2]+c[4]*u+2*c[5]*v)/HOLDER_SHEET_FIT_SCALE;
    for(int d=0;d<3;d++)normal[d]=model->frame[2][d]-du*model->frame[0][d]-dv*model->frame[1][d];
    return fabs(hms_dot(normal,sample.normal))>=HOLDER_SHEET_NORMAL_COSINE*sqrt(hms_dot(normal,normal));
}
static int hm_sheet_apply(Arena_T arena,const MeshBinData *mesh,const uint8_t *mask,const uint8_t *raw,
                          const long origin[3],const int dim[3],UnionFind *original,const int32_t *label,
                          const HolderMeshResult *source,const MeshBinData *target,const size_t *target_face,
                          size_t ntarget,HolderMeshResult *out)
{
    if(!ntarget)return 0;
    size_t *offset=ARENA_CALLOC(arena,source->components+1,sizeof *offset),*cursor=ARENA_ALLOC(arena,source->components*sizeof *cursor);
    size_t *face=ARENA_ALLOC(arena,mesh->nf*sizeof *face);
    for(size_t c=0;c<source->components;c++)offset[c+1]=offset[c]+source->component[c].faces;
    memcpy(cursor,offset,source->components*sizeof *cursor);
    for(size_t f=0;f<mesh->nf;f++)face[cursor[label[uf_find(original,mesh->faces[3*f])]]++]=f;
    for(size_t c=0;c<source->components;c++){
        const HolderMeshComponent *component=source->component+c;
        /* A neighbouring component may extend outside the loaded CT slab.
         * Only fully observed profiles can seed or fit its local model;
         * unobserved samples count against the required support fraction.
         * The target's own incomplete components remain ineligible. */
        if(!component->excluded_vertices || (mesh==target && component->unknown_vertices) ||
           component->faces<HOLDER_SHEET_MIN_COMPONENT_FACES)continue;
        Arena_Mark mark=Arena_save(arena);size_t nf=component->faces,n=nf<HOLDER_SHEET_MAX_SAMPLES?nf:HOLDER_SHEET_MAX_SAMPLES;
        HmsSample *sample=ARENA_CALLOC(arena,n,sizeof *sample);uint8_t *near=ARENA_ALLOC(arena,n),*keep=ARENA_ALLOC(arena,n),*next_seed=ARENA_CALLOC(arena,n,1);
        long (*cells)[3]=ARENA_ALLOC(arena,n*sizeof *cells);
        for(size_t i=0;i<n;i++)hms_sample(mesh,face[offset[c]+i*(nf-1)/(n-1)],raw,mask,origin,dim,sample+i);
        const double radii[]=HOLDER_SHEET_RADII,reaches[]=HOLDER_SHEET_REACH;const size_t minimums[]=HOLDER_SHEET_MIN_FACES;
        for(int round=0;round<HOLDER_SHEET_SEED_ROUNDS;round++){
        size_t extended=0;
        for(size_t scale=0;scale<sizeof radii/sizeof radii[0];scale++){
            double radius=radii[scale],reach=reaches[scale];
            size_t minimum=minimums[scale],ncells=0;
            for(size_t seed=0;seed<n;seed++)if(sample[seed].seed){
                long cell[3];for(int d=0;d<3;d++)cell[d]=(long)floor(sample[seed].p[d]/(HOLDER_SHEET_SEED_CELL_FRACTION*radius));
                int seen=0;for(size_t j=0;j<ncells && !seen;j++)seen=!memcmp(cells[j],cell,sizeof cell);
                if(seen)continue;memcpy(cells[ncells++],cell,sizeof cell);
                /* The first face in source order can sit at a cell corner.
                 * Choose its central observed seed so the model covers the
                 * opposite end of a complete holder strip without a gap. */
                size_t representative=seed;double best=HUGE_VAL;
                for(size_t j=seed;j<n;j++)if(sample[j].seed){
                    int same=1;double distance=0;
                    for(int d=0;d<3;d++){
                        same&=(long)floor(sample[j].p[d]/(HOLDER_SHEET_SEED_CELL_FRACTION*radius))==cell[d];
                        double delta=sample[j].p[d]-(cell[d]+.5)*(HOLDER_SHEET_SEED_CELL_FRACTION*radius);distance+=delta*delta;
                    }
                    if(same && distance<best){best=distance;representative=j;}
                }
                const HmsSample *anchor=sample+representative;
                double area=0,plate=0;size_t good=0;
                for(size_t i=0;i<n;i++){
                    double delta[3];for(int d=0;d<3;d++)delta[d]=sample[i].p[d]-anchor->p[d];
                    near[i]=(uint8_t)(hms_dot(delta,delta)<=radius*radius);keep[i]=(uint8_t)(near[i] && sample[i].plate);
                    if(near[i])area+=sample[i].area;if(keep[i]){plate+=sample[i].area;good++;}
                }
                if(good<minimum || plate<HOLDER_SHEET_MIN_AREA || plate<HOLDER_SHEET_PLATE_AREA_FRACTION*area)continue;
                HmsModel model;if(!hms_frame(sample,n,keep,&model))continue;int fitted=1;
                for(int iteration=0;iteration<HOLDER_SHEET_REFIT_ROUNDS;iteration++){
                    if(!hms_fit(sample,n,keep,&model)){fitted=0;break;}good=0;plate=0;
                    for(size_t i=0;i<n;i++){
                        keep[i]=(uint8_t)(near[i] && sample[i].plate && hms_residual(&model,sample[i].p)<=HOLDER_SHEET_RESIDUAL_VOX);
                        if(keep[i]){good++;plate+=sample[i].area;}
                    }
                    if(good<minimum){fitted=0;break;}
                }
                if(!fitted || plate<HOLDER_SHEET_MIN_AREA || plate<HOLDER_SHEET_PLATE_AREA_FRACTION*area)continue;
                /* Only an observed plate face certified by this model can
                 * carry the external-mask seed into the next fitting round.
                 * A thicker foam contact cannot seed a model; nor can an
                 * unobserved face. Delayed publication makes the rounds
                 * independent of sample and model visitation order. */
                for(size_t i=0;i<n;i++)if(sample[i].plate && !sample[i].seed && !next_seed[i] &&
                    hms_face_fits(mesh,sample[i].face,&model,anchor,reach,origin,dim)){
                    next_seed[i]=1;extended++;
                }
                for(size_t k=0;k<ntarget;k++){
                    size_t f=target_face[k];
                    if(!out->face_rejection[f] && hms_face_fits(target,f,&model,anchor,reach,origin,dim))out->face_rejection[f]=3;
                }
            }
        }
        if(!extended)break;
        for(size_t i=0;i<n;i++)if(next_seed[i])sample[i].seed=1;
        }
        Arena_restore(arena,mark);
    }
    return 0;
}

/* Neighbour meshes supply observed holder models only. Their vertices and
 * faces never enter the target output or its original-face rejection ledger. */
static int hms_context_apply(Arena_T arena,const MeshBinData *context,const MeshBinData *target,
                              const size_t *target_face,size_t ntarget,const uint8_t *mask,const uint8_t *raw,
                              const long origin[3],const int dim[3],HolderMeshResult *out)
{
    if(!context || !context->nf || !ntarget)return 0;
    Arena_Mark mark=Arena_save(arena);HolderMeshResult source={0};int rc=-1;
    if(HolderMesh_filter(arena,context,mask,origin,dim,&source))goto done;
    UnionFind original=UF_new(arena,(int32_t)context->nv);
    uint8_t *used=ARENA_CALLOC(arena,context->nv,1);
    int32_t *label=ARENA_ALLOC(arena,context->nv*sizeof *label);
    for(size_t v=0;v<context->nv;v++)label[v]=-1;
    for(size_t f=0;f<context->nf;f++){
        const int32_t *t=context->faces+3*f;
        for(int k=0;k<3;k++)used[t[k]]=1;
        uf_union(&original,t[0],t[1]);uf_union(&original,t[0],t[2]);
    }
    size_t count=0;
    for(size_t v=0;v<context->nv;v++)if(used[v]){
        int32_t root=uf_find(&original,(int32_t)v);
        if(label[root]<0){
            if(count>=source.components || source.component[count].first_vertex!=v)goto done;
            label[root]=(int32_t)count++;
        }
    }
    if(count!=source.components)goto done;
    rc=hm_sheet_apply(arena,context,mask,raw,origin,dim,&original,label,&source,target,target_face,ntarget,out);
done:
    Arena_restore(arena,mark);return rc;
}

static int hms_selftest(Arena_T arena)
{
    /* The far end is 90 voxels beyond the mask seed, outside every initial
     * model's reach. It needs observed, model-certified plate continuation. */
    enum { K=49,NV=2*K*K,NF=4*(K-1)*(K-1),Z=160,Y=160,X=160 };
    const long origin[3]={0};const int dim[3]={Z,Y,X};int fail=0;
    uint8_t *raw=ARENA_ALLOC(arena,(size_t)Z*Y*X),*mask=ARENA_ALLOC(arena,(size_t)Z*Y*X);
    for(int z=0;z<Z;z++)for(int y=0;y<Y;y++)for(int x=0;x<X;x++){
        size_t at=((size_t)z*Y+y)*X+x;double signal=50+80*fmax(0,1-fabs(x-112.0)/12);
        raw[at]=(uint8_t)(x>=60 && x<=68?130:signal);mask[at]=(uint8_t)(y<40);
    }
    float *xyz=ARENA_ALLOC(arena,3*NV*sizeof *xyz);int32_t *faces=ARENA_ALLOC(arena,3*NF*sizeof *faces);size_t nf=0;
    for(int part=0;part<2;part++)for(int z=0;z<K;z++)for(int y=0;y<K;y++){
        size_t v=(size_t)part*K*K+(size_t)z*K+y;xyz[3*v]=(float)(32+2*z);xyz[3*v+1]=(float)(32+2*y);xyz[3*v+2]=(float)(part?112:64);
        if(z<K-1 && y<K-1){int32_t t[6]={(int32_t)v,(int32_t)v+1,(int32_t)v+K,(int32_t)v+1,(int32_t)v+K+1,(int32_t)v+K};memcpy(faces+3*nf,t,sizeof t);nf+=2;}
    }
    MeshBinData mesh={0};mesh.nv=NV;mesh.nf=nf;mesh.verts=xyz;mesh.faces=faces;HolderMeshResult result;
    fail+=HolderMesh_filter_ct_sheet(arena,&mesh,mask,raw,origin,dim,80,3,&result)!=0;
    fprintf(stderr,"[selftest] smooth holder fixture: %zu/%d holder faces rejected, %zu faces kept, %zu air faces\n",result.sheet_faces,NF/2,result.kept_faces,result.air_faces);
    fail+=result.kept_faces!=NF/2 || result.sheet_faces!=NF/2 || memcmp(result.faces,faces+3*(NF/2),3*(NF/2)*sizeof *faces)!=0;
    /* A small boundary fragment has too little local support to fit a sheet.
     * A separate observed source mesh can certify the holder, while the
     * equally small nearby papyrus remains byte-identical. */
    enum { Q=5,TV=2*Q*Q,TF=4*(Q-1)*(Q-1) };
    float tiny_xyz[3*TV]={0};int32_t tiny_faces[3*TF]={0};size_t tiny_nf=0;
    for(int part=0;part<2;part++)for(int z=0;z<Q;z++)for(int y=0;y<Q;y++){
        size_t v=(size_t)part*Q*Q+(size_t)z*Q+y;
        tiny_xyz[3*v]=(float)(56+2*z);tiny_xyz[3*v+1]=(float)(36+2*y);tiny_xyz[3*v+2]=(float)(part?112:64);
        if(z<Q-1 && y<Q-1){int32_t t[6]={(int32_t)v,(int32_t)v+1,(int32_t)v+Q,(int32_t)v+1,(int32_t)v+Q+1,(int32_t)v+Q};memcpy(tiny_faces+3*tiny_nf,t,sizeof t);tiny_nf+=2;}
    }
    MeshBinData tiny={0};tiny.nv=TV;tiny.nf=tiny_nf;tiny.verts=tiny_xyz;tiny.faces=tiny_faces;
    fail+=HolderMesh_filter_ct_sheet(arena,&tiny,mask,raw,origin,dim,80,3,&result)!=0 || result.removed_faces;
    fail+=HolderMesh_filter_ct_sheet_context(arena,&tiny,&mesh,mask,raw,origin,dim,80,3,&result)!=0;
    fail+=result.sheet_faces!=TF/2 || result.kept_faces!=TF/2 || memcmp(result.faces,tiny_faces+3*(TF/2),3*(TF/2)*sizeof *tiny_faces)!=0;
    const int partial_context[3]={80,Y,X},unknown_target[3]={60,Y,X};
    fail+=HolderMesh_filter_ct_sheet_context(arena,&tiny,&mesh,mask,raw,origin,partial_context,80,3,&result)!=0;
    fail+=result.sheet_faces!=TF/2 || result.kept_faces!=TF/2 || memcmp(result.faces,tiny_faces+3*(TF/2),3*(TF/2)*sizeof *tiny_faces)!=0;
    fail+=HolderMesh_filter_ct_sheet_context(arena,&tiny,&mesh,mask,raw,origin,unknown_target,80,3,&result)!=0 || result.sheet_faces;
    memset(mask,0,(size_t)Z*Y*X);
    fail+=HolderMesh_filter_ct_sheet_context(arena,&tiny,&mesh,mask,raw,origin,dim,80,3,&result)!=0 || result.removed_faces;
    fail+=HolderMesh_filter_ct_sheet(arena,&mesh,mask,raw,origin,dim,80,3,&result)!=0 || result.removed_faces;
    memset(mask,1,(size_t)Z*Y*X);const int unknown[3]={50,Y,X};
    fail+=HolderMesh_filter_ct_sheet(arena,&mesh,mask,raw,origin,unknown,80,3,&result)!=0 || result.sheet_faces;
    fprintf(stderr,"[selftest] smooth holder sheets: plate versus papyrus profile, original faces, external seed and unknown context: %d failures\n",fail);
    return fail;
}
