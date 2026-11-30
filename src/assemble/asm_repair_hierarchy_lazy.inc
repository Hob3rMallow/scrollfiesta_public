/* Rigid placement composition, kept separate from dense chart coordinates.
 * Workers read these records; only serial commits change them. The reference
 * UV buffer stays unchanged across arbitrarily many rigid parents. Corrections
 * replace just their affected buffers. Original-face checks materialize only
 * the charts in the local field. This is an opt-in step toward persistent
 * child references, not yet an out-of-core geometry store. */
static void ahb_lazy_enable(AhbState *s)
{
    if(!s->lazy)s->lazy=ARENA_CALLOC(s->arena,s->run->n_charts,sizeof *s->lazy);
}

static void ahb_lazy_point(const AhbLazyPose *p,const double in[2],double out[2])
{
    double x=in[0]-p->origin[0],y=in[1]-p->origin[1];
    out[0]=p->target[0]+p->matrix[0]*x+p->matrix[1]*y;
    out[1]=p->target[1]+p->matrix[2]*x+p->matrix[3]*y;
}

static void ahb_current_point(const AhbState *s,size_t c,size_t v,double out[2])
{
    const double *in=s->run->charts[c].placed_uv+2*v;
    if(s->lazy && s->lazy[c].pending)ahb_lazy_point(s->lazy+c,in,out);
    else{out[0]=in[0];out[1]=in[1];}
}

/* Reads only the geometry of the requested chart. A staged correction is its
 * new reference UV; otherwise the provider resolves an immutable base/patch.
 * The returned arrays live in the caller's local field arena. */
static int ahb_read_current(Arena_T arena,const AhbState *s,size_t c,AsmChart *out)
{
    const AsmChart *metadata=s->run->charts+c;*out=*metadata;
    if(s->geometry_reader){
        AsmChart source;
        if(s->geometry_reader(s->geometry_context,c,arena,&source) || source.nv!=metadata->nv || source.nf!=metadata->nf)return -1;
        out->vid=source.vid;out->xyz=source.xyz;out->nrm=source.nrm;out->uv=source.uv;
        out->faces=source.faces;out->boundary=source.boundary;out->repaired=source.repaired;
        out->placed_uv=metadata->placed_uv?metadata->placed_uv:source.placed_uv;
        if(!s->has_placed[c])out->placed_uv=NULL;
        if((s->has_uv[c] && !out->uv) || (s->has_placed[c] && !out->placed_uv))return -1;
    }
    if(s->lazy && s->lazy[c].pending){
        if(!out->placed_uv)return -1;
        double *uv=ARENA_ALLOC(arena,2*out->nv*sizeof *uv);
        for(size_t v=0;v<out->nv;v++)ahb_lazy_point(s->lazy+c,out->placed_uv+2*v,uv+2*v);
        out->placed_uv=uv;
    }
    return 0;
}

static double *ahb_current_uv(Arena_T arena,const AhbState *s,size_t c)
{
    AsmChart ch;return ahb_read_current(arena,s,c,&ch)?NULL:ch.placed_uv;
}

static void ahb_chart_replace(AhbState *s,size_t c,const double *uv)
{
    AsmChart *ch=s->run->charts+c;
    if(!ch->placed_uv)ch->placed_uv=ARENA_ALLOC(s->arena,2*ch->nv*sizeof(double));
    memcpy(ch->placed_uv,uv,2*ch->nv*sizeof(double));ahb_chart_box(s,c);
}

static void ahb_lazy_box(AhbState *s,size_t c)
{
    const AhbLazyPose *p=s->lazy+c;double *b=s->box+4*c;
    b[0]=b[1]=DBL_MAX;b[2]=b[3]=-DBL_MAX;
    for(int k=0;k<4;k++){
        double in[2]={p->box[(k&1)?2:0],p->box[(k&2)?3:1]},out[2];ahb_lazy_point(p,in,out);
        for(int d=0;d<2;d++){b[d]=fmin(b[d],out[d]);b[2+d]=fmax(b[2+d],out[d]);}
    }
    /* The box is conservative; a broadphase may load extra charts but must
     * never omit a true contact through rounding of a transformed corner. */
    for(int d=0;d<2;d++){
        double margin=64*DBL_EPSILON*fmax(1,fmax(fabs(b[d]),fabs(b[2+d])));
        b[d]-=margin;b[2+d]+=margin;
    }
}

static void ahb_chart_move(AhbState *s,size_t c,const AhbMotion *motion)
{
    AsmChart *ch=s->run->charts+c;
    if(!s->lazy || !ch->nv){
        for(size_t v=0;v<ch->nv;v++){double q[2];ahb_move(motion,ch->placed_uv+2*v,q);memcpy(ch->placed_uv+2*v,q,sizeof q);}
        ahb_chart_box(s,c);return;
    }
    AhbLazyPose *p=s->lazy+c;
    if(!p->pending){
        if(ch->placed_uv){p->origin[0]=ch->placed_uv[0];p->origin[1]=ch->placed_uv[1];}
        p->target[0]=p->origin[0];p->target[1]=p->origin[1];
        p->matrix[0]=p->matrix[3]=1;p->matrix[1]=p->matrix[2]=0;
        memcpy(p->box,s->box+4*c,sizeof p->box);p->pending=1;
    }
    double sign=motion->reflect?-1:1,ct=motion->pose.cosine,sn=motion->pose.sine;
    double m[4]={sign*ct,-sn,sign*sn,ct},a[4];memcpy(a,p->matrix,sizeof a);
    p->matrix[0]=m[0]*a[0]+m[1]*a[2];p->matrix[1]=m[0]*a[1]+m[1]*a[3];
    p->matrix[2]=m[2]*a[0]+m[3]*a[2];p->matrix[3]=m[2]*a[1]+m[3]*a[3];
    ahb_move(motion,p->target,p->target);ahb_lazy_box(s,c);
    s->lazy_moves++;s->lazy_vertices+=ch->nv;
}

static void ahb_lazy_flush(AhbState *s)
{
    if(!s->lazy || s->geometry_reader)return; /* reference reducers persist poses directly */
    for(size_t c=0;c<s->run->n_charts;c++)if(s->lazy[c].pending){
        AsmChart *ch=s->run->charts+c;
        for(size_t v=0;v<ch->nv;v++)ahb_lazy_point(s->lazy+c,ch->placed_uv+2*v,ch->placed_uv+2*v);
        s->lazy_flushed+=ch->nv;ahb_chart_box(s,c);
    }
}
