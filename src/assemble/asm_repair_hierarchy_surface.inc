/* An optional pose proposal from the CURRENT close-up surface/adoption code.
 * It has no authority to accept a merge. Every proposal goes back through the
 * assembler's complete fine-mesh seam/contact/metric and layer certificates.
 * An anchor's measured observations provide the surface; the core contributes
 * no evidence to the surface against which it is fitted. Bounded patches keep
 * a failed proposal cheaper than the dense correction it precedes. */
static int ahb_surface_enabled(void)
{const char *p=getenv("VES_ASSEMBLY_SURFACE_PROPOSAL");return p && !strcmp(p,"1");}

static int ahb_surface_pose(const AhbState *s,const AhbPlan *p,const size_t *end,size_t ends,AhbMotion *motion)
{
    enum {MAX_FACES=200000,MAX_NODES=65536,MAX_PIXELS=262144};
    if(ends>16 || !ends)return 0;
    size_t nv=0,nf=0,total_faces=0;double lo[2]={DBL_MAX,DBL_MAX},hi[2]={-DBL_MAX,-DBL_MAX};
    for(size_t k=0;k<ends;k++){
        size_t c=end[k];const AsmChart *ch=s->run->charts+c;total_faces+=ch->nf;
        if(s->owner[c]==p->core){nv+=ch->nv;nf+=ch->nf;continue;}
        const double *b=s->box+4*c;
        for(int d=0;d<2;d++){lo[d]=fmin(lo[d],b[d]);hi[d]=fmax(hi[d],b[d+2]);}
    }
    if(!nv || !nf || nv>INT32_MAX || total_faces>MAX_FACES || !(hi[0]>lo[0]) || !(hi[1]>lo[1]) ||
        (hi[0]-lo[0])*(hi[1]-lo[1])>MAX_PIXELS)return 0;
    CloseupFitOpts fit;CloseupFitOpts_default(&fit);
    /* Only a small supported extension is needed to bridge the trim gap.
     * Far extrapolation cannot serve as evidence in CloseupAdopt. */
    fit.fill_px=8;
    double margin=fit.fill_px+2,h=2;
    double ni=ceil((hi[0]-lo[0]+2*margin)/h)+1,nj=ceil((hi[1]-lo[1]+2*margin)/h)+1;
    if(!isfinite(ni*nj) || ni*nj>MAX_NODES)return 0;
    int okay=0;CloseupObs obs={0};CloseupGrid grid={0};CloseupPlacement *placed=NULL;size_t count=0;
    Arena_T arena=Arena_new();CloseupObsGate gate;CloseupObsGate_default(&gate);
    for(size_t k=0;k<ends;k++)if(s->owner[end[k]]==p->anchor){
        AsmChart current;if(ahb_read_current(arena,s,end[k],&current))goto done;
        const AsmChart *ch=&current;size_t used=0,gated=0;
        if(CloseupObs_add_faces(&obs,ch->xyz,ch->placed_uv,ch->faces,ch->nf,NULL,NULL,&gate,&used,&gated))goto done;
        if(obs.n>MAX_PIXELS)goto done;
    }
    if(!obs.n || CloseupGrid_alloc(&grid,lo[0]-margin,hi[0]+margin,lo[1]-margin,hi[1]+margin,h))goto done;
    CloseupFitStats fs={0};if(CloseupSurface_fit(&grid,&obs,&fit,&fs))goto done;
    float *xyz=ARENA_ALLOC(arena,3*nv*sizeof *xyz),*normal=ARENA_CALLOC(arena,3*nv,sizeof *normal),
          *inward=ARENA_ALLOC(arena,3*nv*sizeof *inward);
    double *uv=ARENA_ALLOC(arena,2*nv*sizeof *uv);int32_t *faces=ARENA_ALLOC(arena,3*nf*sizeof *faces);
    size_t at=0,ft=0;
    for(size_t k=0;k<ends;k++)if(s->owner[end[k]]==p->core){
        AsmChart placed;if(ahb_read_current(arena,s,end[k],&placed))goto done;
        const AsmChart *ch=&placed;double vote=0;
        double *current=ch->placed_uv;
        memcpy(xyz+3*at,ch->xyz,3*ch->nv*sizeof *xyz);memcpy(uv+2*at,current,2*ch->nv*sizeof *uv);
        for(size_t f=0;f<ch->nf;f++){
            size_t a=(size_t)ch->faces[3*f],b=(size_t)ch->faces[3*f+1],c=(size_t)ch->faces[3*f+2];
            double x[3],y[3],n[3];for(int d=0;d<3;d++){x[d]=ch->xyz[3*b+d]-ch->xyz[3*a+d];y[d]=ch->xyz[3*c+d]-ch->xyz[3*a+d];}
            n[0]=x[1]*y[2]-x[2]*y[1];n[1]=x[2]*y[0]-x[0]*y[2];n[2]=x[0]*y[1]-x[1]*y[0];
            const double *q=current;
            vote+=(q[2*b]-q[2*a])*(q[2*c+1]-q[2*a+1])-(q[2*b+1]-q[2*a+1])*(q[2*c]-q[2*a]);
            for(int v=0;v<3;v++){
                size_t local=(size_t)ch->faces[3*f+v],id=at+local;faces[3*(ft+f)+v]=(int32_t)id;
                for(int d=0;d<3;d++)normal[3*id+d]+=(float)n[d];
            }
        }
        /* Adoption chooses handedness using inward normals. Here the source
         * interface parity already fixes it; encode that same gauge instead
         * of inferring a scroll axis or imposing a reading orientation. */
        double sign=(vote<0?-1.:1.)*(p->motion.reflect?-1.:1.);
        for(size_t v=at;v<at+ch->nv;v++){
            double len=sqrt((double)normal[3*v]*normal[3*v]+(double)normal[3*v+1]*normal[3*v+1]+(double)normal[3*v+2]*normal[3*v+2]);
            if(!(len>0))goto done;
            for(int d=0;d<3;d++){normal[3*v+d]=(float)(normal[3*v+d]/len);inward[3*v+d]=(float)(sign*normal[3*v+d]);}
        }
        at+=ch->nv;ft+=ch->nf;
    }
    size_t vofs[2]={0,nv},fofs[2]={0,nf};CloseupPool pool={nv,nf,1,xyz,normal,inward,uv,faces,vofs,fofs};
    CloseupAdoptOpts opts;CloseupAdoptOpts_default(&opts);CloseupAdoptStats st={0};
    if(CloseupAdopt_round(&grid,&pool,NULL,&opts,&placed,&count,&st) || count!=1 || placed[0].reflect!=p->motion.reflect)goto done;
    memset(motion,0,sizeof *motion);motion->reflect=placed[0].reflect;motion->rigid=1;
    motion->pose.cosine=placed[0].c;motion->pose.sine=placed[0].s;
    motion->pose.target[0]=placed[0].tx;motion->pose.target[1]=placed[0].ty;motion->pose.rows=placed[0].corr;
    okay=1;
done:
    free(placed);CloseupGrid_free(&grid);CloseupObs_free(&obs);Arena_dispose(&arena);return okay;
}
