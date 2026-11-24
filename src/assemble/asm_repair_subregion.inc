/* ---- subregions: test every finished piece, tighten and straighten where it pays ----------
 *
 * User, 2026-10-06, after the PHerc1203 z-tall centroid strip: "put something in
 * the script that tests each subregion if it can and should be tightened or
 * straightened (big sprawly messes, or things with both sides of the same edge
 * in them but dislocated, or other obvious candidates: yes; individual sheets
 * or kibble, no)".
 *
 * A piece is a frame of the finished run: its registered charts sharing a
 * placement group (the bottom-up root they were packed with). Each is measured:
 *   size        source area and charts; kibble is under the minimum piece, an
 *               individual sheet has fewer than ASM_SUBREGION_MIN_CHARTS charts;
 *   shape       AsmLevel_measure: how far its charts' axial directions spread
 *               and how far its axial lines bend (both blind to turning the
 *               whole piece, which the reading layout does anyway);
 *   dislocated  relations whose two charts are both in the piece but whose
 *               correspondences lie apart in the layout (both sides of one
 *               edge, dislocated: a slit);
 *   neighbours  relate's cross-wrap vetoes to other pieces (the soft seams the
 *               approved tightener takes back), and unplaced charts sharing a
 *               seam with the piece (reported; they join a candidate's group).
 * A BIG piece's sprawl is STRAIGHTENED; dislocated edges in any piece, or a big
 * piece's soft neighbours, are TIGHTENED. On the PHerc1203 z-tall run (980
 * pieces) neighbour triggers at every size flagged 742 pieces, nearly every small
 * piece there borders a cross-wrap veto or an unplaced chart, and made the pass
 * a re-assembly of the whole run; the user's words were "big sprawly messes"
 * and "individual sheets ... no". Small neighbours still join a big
 * candidate's group and can merge into it.
 *
 * TIGHTEN is the tightener the user approved on subbox_ztall_c700 (2026-10-06:
 * cross-wrap vetoes as obligations under the stacked-layer certificate, with
 * duplicated surfaces ejected), applied to groups instead of the whole run: a
 * candidate with its soft neighbours and the unplaced charts beside it. The
 * candidates' charts and those unplaced charts are certified again as leaves
 * (kept shapes) and reduced, with the group's cross-wrap vetoes required and the
 * neighbours entering as finished roots; every other piece is a finished root
 * that no plan touches. A group's result stays only when it is no worse (area
 * in pieces of the minimum, the largest piece) and better (fewer pieces, or
 * fewer dislocated correspondences); otherwise its pieces are restored exactly.
 *
 * STRAIGHTEN is asm_level (approved on region 700), applied to every candidate
 * piece of the result and kept only when every required seam that passed in the
 * piece still passes, the piece stays free of contact and its bend shrinks.
 *
 * The finisher (ahb_finish: selection at the minimum piece, reading
 * handedness, packing, store, audit) writes the result; subregions.csv holds
 * every piece's measures, verdict and outcome. */

enum { AHS_TIGHTEN=1u, AHS_STRAIGHTEN=2u };
enum { AHS_WHY_SPRAWL=1u, AHS_WHY_DISLOCATED=2u, AHS_WHY_SOFT=4u };

typedef struct AhsOpts {
    double minimum;                       /* kibble: a piece under this source area, vox^2 */
    size_t min_charts;                    /* an individual sheet: fewer charts */
    size_t min_corr;                      /* a relation counts with this many correspondences */
    size_t min_fitted;                    /* the shape needs this many charts with an axial fit */
    double big_area;                      /* a big piece: sprawl and soft neighbours count from this source area, vox^2 */
    double spread_deg,arch_px,arch_share; /* a sprawl */
    double dislocated_corr;               /* dislocated edges: correspondences on them */
    double soft_share;                    /* soft neighbours: their area against the piece's (and at least the minimum) */
    double area_loss;                     /* a tightened group may lose this share of its area in pieces of the minimum */
} AhsOpts;

static void ahs_defaults(AhsOpts *o,double minimum)
{
    memset(o,0,sizeof *o);o->minimum=minimum;o->min_charts=ASM_SUBREGION_MIN_CHARTS;o->min_corr=ASM_SUBREGION_MIN_CORR;
    o->min_fitted=ASM_SUBREGION_MIN_FITTED;o->big_area=ASM_SUBREGION_BIG_AREA;o->spread_deg=ASM_SUBREGION_SPREAD_DEG;
    o->arch_px=ASM_SUBREGION_ARCH_PX;o->arch_share=ASM_SUBREGION_ARCH_SHARE;o->dislocated_corr=ASM_SUBREGION_DISLOCATED_CORR;
    o->soft_share=ASM_SUBREGION_SOFT_SHARE;o->area_loss=ASM_SUBREGION_AREA_LOSS;
}

typedef struct AhsPiece {
    size_t charts,fitted,faces;
    double area,spread_deg,arch,extent;
    size_t dislocated,dislocated_corr;double dislocated_px; /* in-piece relations apart in the layout; median distance */
    size_t soft,soft_pieces;double soft_area;               /* cross-wrap vetoes to other pieces; those pieces */
    size_t unplaced;double unplaced_area;                   /* unregistered charts sharing a seam with the piece */
    unsigned why,decision;
    size_t group;                                           /* tighten group, SIZE_MAX = none */
    int tightened,straightened;                             /* outcome: its group kept; its final piece levelled */
} AhsPiece;

typedef struct AhsGroup {
    size_t pieces_before,pieces_after,disloc_before,disloc_after,charts,leaves,unplaced,placed_new;
    double area_before,area_after,largest_before,largest_after;
    int accepted;
} AhsGroup;

typedef struct AhsResult {
    size_t pieces,kibble,individual,clean,straighten,tighten,groups,groups_kept,group_charts;
    size_t straightened,straighten_refused,merges,attempts;
    double area,seconds,reduce_seconds,straighten_seconds;
    int certificate;
    AhbFinish finish;
} AhsResult;

/* The verdict on one measured piece: AHS_* decisions, reasons in *why. */
static unsigned ahs_classify(const AhsPiece *p,const AhsOpts *o,unsigned *why)
{
    *why=0;
    if(!(p->area>=o->minimum) || p->charts<o->min_charts)return 0;
    int big=p->area>=o->big_area;
    if(big && p->fitted>=o->min_fitted && (p->spread_deg>=o->spread_deg || (p->arch>=o->arch_px && p->arch>=o->arch_share*p->extent)))
        *why|=AHS_WHY_SPRAWL;
    if((double)p->dislocated_corr>=o->dislocated_corr)*why|=AHS_WHY_DISLOCATED;
    if(big && p->soft && p->soft_area>=fmax(o->minimum,o->soft_share*p->area))*why|=AHS_WHY_SOFT;
    return ((*why&AHS_WHY_SPRAWL)?(unsigned)AHS_STRAIGHTEN:0u)|
           ((*why&(AHS_WHY_DISLOCATED|AHS_WHY_SOFT))?(unsigned)AHS_TIGHTEN:0u);
}

static const char *ahs_class(const AhsPiece *p,const AhsOpts *o)
{
    if(!(p->area>=o->minimum))return "kibble";
    if(p->charts<o->min_charts)return "individual_sheet";
    return p->decision?"candidate":"clean_sheet";
}

static int ahs_cmp_double(const void *x,const void *y)
{
    double a=*(const double *)x,b=*(const double *)y;return (a>b)-(a<b);
}

static int ahs_cmp_i64(const void *x,const void *y)
{
    int64_t a=*(const int64_t *)x,b=*(const int64_t *)y;return (a>b)-(a<b);
}

static int ahs_cmp_pair(const void *x,const void *y)
{
    const size_t *a=x,*b=y;
    if(a[0]!=b[0])return a[0]<b[0]?-1:1;
    return a[1]<b[1]?-1:a[1]>b[1];
}

/* Each placed chart's layout frame against its intrinsic map: the orthogonal
 * part of the least-squares map from uv to placed_uv (2x2 Procrustes, a
 * reflection when the chart is mirrored), frame[4c..4c+3] row-major;
 * identity for a chart without both maps. */
static void ahs_frames(const AsmRun *run,double *frame)
{
    for(size_t c=0;c<run->n_charts;c++){
        const AsmChart *ch=run->charts+c;double *f=frame+4*c;
        f[0]=f[3]=1;f[1]=f[2]=0;
        if(!ch->placed_uv || !ch->uv || !ch->nv)continue;
        double q0=0,q1=0,p0=0,p1=0,m00=0,m01=0,m10=0,m11=0,n=(double)ch->nv;
        for(size_t v=0;v<ch->nv;v++){q0+=ch->uv[2*v];q1+=ch->uv[2*v+1];p0+=ch->placed_uv[2*v];p1+=ch->placed_uv[2*v+1];}
        q0/=n;q1/=n;p0/=n;p1/=n;
        for(size_t v=0;v<ch->nv;v++){
            double a=ch->placed_uv[2*v]-p0,b=ch->placed_uv[2*v+1]-p1,u=ch->uv[2*v]-q0,w=ch->uv[2*v+1]-q1;
            m00+=a*u;m01+=a*w;m10+=b*u;m11+=b*w;
        }
        double rot=hypot(m00+m11,m10-m01),ref=hypot(m00-m11,m01+m10);
        if(!(rot>0) && !(ref>0))continue;
        if(rot>=ref){double t=atan2(m10-m01,m00+m11);f[0]=cos(t);f[1]=-sin(t);f[2]=sin(t);f[3]=cos(t);}
        else{double t=atan2(m01+m10,m00-m11);f[0]=cos(t);f[1]=sin(t);f[2]=sin(t);f[3]=-cos(t);}
    }
}

/* How far a relation's two sides lie apart in the layout beyond what its
 * correspondences measured (each one's B-A gap in an intrinsic map, turned
 * into the layout by that chart's frame): the median over the
 * correspondences; *n_out = those measured. A closed seam reads about 0, a
 * slit its dislocation. buf holds corr_count doubles. */
static double ahs_gap(const AsmRun *run,const double *frame,const AsmRelation *r,double *buf,size_t *n_out)
{
    *n_out=0;
    if(r->a<0 || r->b<0 || (size_t)r->a>=run->n_charts || (size_t)r->b>=run->n_charts || r->corr_first<0 || r->corr_count<=0 ||
       (size_t)r->corr_first+(size_t)r->corr_count>run->n_corr)return 0;
    const AsmChart *a=run->charts+r->a,*b=run->charts+r->b;
    if(!a->placed_uv || !b->placed_uv)return 0;
    const double *fa=frame+4*(size_t)r->a,*fb=frame+4*(size_t)r->b;
    size_t n=0;
    for(int32_t k=0;k<r->corr_count;k++){
        const AsmCorr *w=run->corr+(size_t)r->corr_first+(size_t)k;
        if(w->va<0 || w->vb<0 || (size_t)w->va>=a->nv || (size_t)w->vb>=b->nv)continue;
        size_t va=(size_t)w->va,vb=(size_t)w->vb;
        double du=b->placed_uv[2*vb]-a->placed_uv[2*va],dv=b->placed_uv[2*vb+1]-a->placed_uv[2*va+1];
        if(w->valid&1u){du-=fa[0]*w->gap_a[0]+fa[1]*w->gap_a[1];dv-=fa[2]*w->gap_a[0]+fa[3]*w->gap_a[1];}
        else if(w->valid&2u){du-=fb[0]*w->gap_b[0]+fb[1]*w->gap_b[1];dv-=fb[2]*w->gap_b[0]+fb[3]*w->gap_b[1];}
        buf[n++]=hypot(du,dv);
    }
    *n_out=n;if(!n)return 0;
    qsort(buf,n,sizeof *buf,ahs_cmp_double);
    return n%2?buf[n/2]:.5*(buf[n/2-1]+buf[n/2]);
}

static size_t ahs_max_corr(const AsmRun *run)
{
    size_t m=1;
    for(size_t i=0;i<run->n_rels;i++)if(run->rels[i].corr_count>0 && (size_t)run->rels[i].corr_count>m)m=(size_t)run->rels[i].corr_count;
    return m;
}

/* A relation that stands for one edge seen from both sides (not a contact). */
static int ahs_seam(const AsmRelation *r,size_t nc)
{
    return r->a>=0 && r->b>=0 && r->a!=r->b && (size_t)r->a<nc && (size_t)r->b<nc && !(r->flags&ASM_REL_CONTACT);
}

/* Pieces: the frames of the registered charts (their placement groups; a
 * chart without one is a piece of its own). piece_of[c] = dense piece id,
 * SIZE_MAX for an unregistered chart; returns the count. */
static size_t ahs_pieces(Arena_T arena,const AsmRun *run,size_t *piece_of)
{
    size_t nc=run->n_charts,n=0,np=0;Arena_Mark mark=Arena_save(arena);
    int64_t *key=ARENA_ALLOC(arena,(nc?nc:1)*sizeof *key),*own=ARENA_ALLOC(arena,(nc?nc:1)*sizeof *own);
    for(size_t c=0;c<nc;c++){
        piece_of[c]=SIZE_MAX;own[c]=0;
        if(!AsmChart_registered(run->charts+c))continue;
        own[c]=run->charts[c].placement_group>=0?(int64_t)run->charts[c].placement_group:-(int64_t)c-1;
        key[n++]=own[c];
    }
    qsort(key,n,sizeof *key,ahs_cmp_i64);
    for(size_t i=0;i<n;i++)if(!i || key[i]!=key[i-1])key[np++]=key[i];
    for(size_t c=0;c<nc;c++){
        if(!AsmChart_registered(run->charts+c))continue;
        const int64_t *hit=bsearch(own+c,key,np,sizeof *key,ahs_cmp_i64);
        piece_of[c]=(size_t)(hit-key);
    }
    Arena_restore(arena,mark);return np;
}

/* charts of each piece, CSR: list[first[p] .. first[p+1]) in chart order */
static void ahs_piece_lists(Arena_T arena,const size_t *piece_of,size_t nc,size_t np,size_t **first_out,size_t **list_out)
{
    size_t *first=ARENA_CALLOC(arena,np+1,sizeof *first);
    for(size_t c=0;c<nc;c++)if(piece_of[c]!=SIZE_MAX)first[piece_of[c]+1]++;
    for(size_t p=0;p<np;p++)first[p+1]+=first[p];
    size_t *list=ARENA_ALLOC(arena,(first[np]?first[np]:1)*sizeof *list),*fill=ARENA_ALLOC(arena,(np?np:1)*sizeof *fill);
    if(np)memcpy(fill,first,np*sizeof *fill);
    for(size_t c=0;c<nc;c++)if(piece_of[c]!=SIZE_MAX)list[fill[piece_of[c]]++]=c;
    *first_out=first;*list_out=list;
}

/* The shape of the charts list[0..n) in their placed coordinates. */
static int ahs_shape(Arena_T arena,const AsmRun *run,const size_t *list,size_t n,const AsmAxis *axis,AsmLevelShape *shape)
{
    memset(shape,0,sizeof *shape);
    size_t nv=0;for(size_t k=0;k<n;k++)nv+=run->charts[list[k]].nv;
    if(!nv || nv>=(size_t)UINT32_MAX)return nv?-1:0;
    Arena_Mark mark=Arena_save(arena);
    float *xyz=ARENA_ALLOC(arena,3*nv*sizeof *xyz);double *uv=ARENA_ALLOC(arena,2*nv*sizeof *uv);
    int32_t *chart=ARENA_ALLOC(arena,nv*sizeof *chart);size_t v=0;
    for(size_t k=0;k<n;k++){
        const AsmChart *ch=run->charts+list[k];
        memcpy(xyz+3*v,ch->xyz,3*ch->nv*sizeof *xyz);memcpy(uv+2*v,ch->placed_uv,2*ch->nv*sizeof *uv);
        for(size_t i=0;i<ch->nv;i++)chart[v+i]=(int32_t)k;
        v+=ch->nv;
    }
    AsmLevelOpts lo;AsmLevel_defaults(&lo);
    int rc=AsmLevel_measure(arena,xyz,uv,nv,chart,axis,&lo,shape);
    Arena_restore(arena,mark);return rc;
}

/* Every piece's measures and verdict. */
static int ahs_measure(Arena_T arena,const AsmRun *run,const AsmAxis *axis,const size_t *piece_of,size_t np,const AhsOpts *o,AhsPiece *pc)
{
    size_t nc=run->n_charts,nr=run->n_rels;Arena_Mark mark=Arena_save(arena);int rc=-1;
    size_t *first=NULL,*list=NULL;ahs_piece_lists(arena,piece_of,nc,np,&first,&list);
    for(size_t p=0;p<np;p++){
        AhsPiece *q=pc+p;memset(q,0,sizeof *q);q->group=SIZE_MAX;q->charts=first[p+1]-first[p];
        for(size_t k=first[p];k<first[p+1];k++){q->area+=run->charts[list[k]].area3d;q->faces+=run->charts[list[k]].nf;}
        if(!(q->area>=o->minimum) || q->charts<o->min_charts)continue;
        AsmLevelShape shape;
        if(ahs_shape(arena,run,list+first[p],q->charts,axis,&shape))goto done;
        q->fitted=shape.fitted;q->spread_deg=shape.spread_deg;q->arch=shape.arch;q->extent=shape.extent;
    }
    double *buf=ARENA_ALLOC(arena,ahs_max_corr(run)*sizeof *buf),*frame=ARENA_ALLOC(arena,4*nc*sizeof *frame);ahs_frames(run,frame);
    size_t *gap_piece=ARENA_ALLOC(arena,(nr?nr:1)*sizeof *gap_piece),n_gap=0;double *gap=ARENA_ALLOC(arena,(nr?nr:1)*sizeof *gap);
    size_t (*soft)[2]=ARENA_ALLOC(arena,2*(nr?nr:1)*sizeof *soft),n_soft=0;
    size_t (*unplaced)[2]=ARENA_ALLOC(arena,(nr?nr:1)*sizeof *unplaced),n_unplaced=0;
    for(size_t i=0;i<nr;i++){
        const AsmRelation *r=run->rels+i;
        if(!ahs_seam(r,nc) || r->corr_count<0 || (size_t)r->corr_count<o->min_corr)continue;
        size_t a=(size_t)r->a,b=(size_t)r->b,pa=piece_of[a],pb=piece_of[b];
        if(pa!=SIZE_MAX && pb!=SIZE_MAX){
            if(pa==pb){
                size_t n=0;double d=ahs_gap(run,frame,r,buf,&n);
                if(n<o->min_corr || !(d>ASM_SEAM_TOLERANCE_VOX))continue;
                pc[pa].dislocated++;pc[pa].dislocated_corr+=n;gap_piece[n_gap]=pa;gap[n_gap++]=d;
            }
            else if(ahb_rejoinable_crosswrap(r)){
                pc[pa].soft++;pc[pb].soft++;
                soft[n_soft][0]=pa;soft[n_soft++][1]=pb;soft[n_soft][0]=pb;soft[n_soft++][1]=pa;
            }
        }
        else if((pa!=SIZE_MAX)!=(pb!=SIZE_MAX)){
            size_t p=pa!=SIZE_MAX?pa:pb,u=pa!=SIZE_MAX?b:a;
            if(!AsmChart_in_layout(run->charts+u))continue;
            unplaced[n_unplaced][0]=p;unplaced[n_unplaced++][1]=u;
        }
    }
    /* the median dislocation of each piece */
    {
        size_t *order=ARENA_ALLOC(arena,(n_gap?n_gap:1)*2*sizeof *order);
        for(size_t k=0;k<n_gap;k++){order[2*k]=gap_piece[k];order[2*k+1]=k;}
        qsort(order,n_gap,2*sizeof *order,ahs_cmp_pair);
        double *g=ARENA_ALLOC(arena,(n_gap?n_gap:1)*sizeof *g);
        for(size_t k=0;k<n_gap;){
            size_t j=k,p=order[2*k];
            while(j<n_gap && order[2*j]==p){g[j-k]=gap[order[2*j+1]];j++;}
            qsort(g,j-k,sizeof *g,ahs_cmp_double);
            pc[p].dislocated_px=(j-k)%2?g[(j-k)/2]:.5*(g[(j-k)/2-1]+g[(j-k)/2]);
            k=j;
        }
    }
    qsort(soft,n_soft,sizeof *soft,ahs_cmp_pair);
    for(size_t k=0;k<n_soft;k++)if(!k || soft[k][0]!=soft[k-1][0] || soft[k][1]!=soft[k-1][1]){
        pc[soft[k][0]].soft_pieces++;pc[soft[k][0]].soft_area+=pc[soft[k][1]].area;
    }
    qsort(unplaced,n_unplaced,sizeof *unplaced,ahs_cmp_pair);
    for(size_t k=0;k<n_unplaced;k++)if(!k || unplaced[k][0]!=unplaced[k-1][0] || unplaced[k][1]!=unplaced[k-1][1]){
        pc[unplaced[k][0]].unplaced++;pc[unplaced[k][0]].unplaced_area+=run->charts[unplaced[k][1]].area3d;
    }
    for(size_t p=0;p<np;p++)pc[p].decision=ahs_classify(pc+p,o,&pc[p].why);
    rc=0;
done:
    Arena_restore(arena,mark);return rc;
}

static void ahs_why_text(unsigned why,char *out,size_t cap)
{
    out[0]=0;
    static const char *const name[3]={"sprawl","dislocated_edges","soft_neighbours"};
    for(int k=0;k<3;k++)if(why&(1u<<k)){
        size_t n=strlen(out);
        snprintf(out+n,cap-n,"%s%s",n?"+":"",name[k]);
    }
}

static int ahs_write_pieces(const char *dir,const AhsPiece *pc,size_t np,const AhsOpts *o)
{
    char path[2048];snprintf(path,sizeof path,"%s/subregions.csv",dir);
    FILE *fp=fopen(path,"wb");if(!fp)return -1;
    int okay=fputs("piece,charts,faces,area,class,straighten,tighten,why,fitted,spread_deg,arch_px,extent_px,dislocated,dislocated_corr,"
                   "dislocated_px,soft,soft_pieces,soft_area,unplaced,unplaced_area,group,tightened,straightened\n",fp)>=0;
    for(size_t p=0;p<np && okay;p++){
        const AhsPiece *q=pc+p;char why[96];ahs_why_text(q->why,why,sizeof why);
        okay=fprintf(fp,"%zu,%zu,%zu,%.17g,%s,%d,%d,%s,%zu,%.6g,%.6g,%.6g,%zu,%zu,%.6g,%zu,%zu,%.17g,%zu,%.17g,%lld,%d,%d\n",
            p,q->charts,q->faces,q->area,ahs_class(q,o),!!(q->decision&AHS_STRAIGHTEN),!!(q->decision&AHS_TIGHTEN),why[0]?why:"-",
            q->fitted,q->spread_deg,q->arch,q->extent,q->dislocated,q->dislocated_corr,q->dislocated_px,q->soft,q->soft_pieces,q->soft_area,
            q->unplaced,q->unplaced_area,q->group==SIZE_MAX?-1LL:(long long)q->group,q->tightened,q->straightened)>=0;
    }
    if(fclose(fp))okay=0;
    return okay?0:-1;
}

static void ahs_tally(const AhsPiece *pc,size_t np,const AhsOpts *o,AhsResult *res)
{
    for(size_t p=0;p<np;p++){
        const char *cls=ahs_class(pc+p,o);res->pieces++;res->area+=pc[p].area;
        if(!strcmp(cls,"kibble"))res->kibble++;else if(!strcmp(cls,"individual_sheet"))res->individual++;
        else if(!strcmp(cls,"clean_sheet"))res->clean++;
        res->straighten+=!!(pc[p].decision&AHS_STRAIGHTEN);res->tighten+=!!(pc[p].decision&AHS_TIGHTEN);
    }
}

/* One finished piece as a root with its charts unmoved: a leaf node per chart
 * linked under one parent (the leaf alone for a single chart). uv[k], when
 * given, replaces chart list[k]'s coordinates (a copy a plan may move). */
static size_t ahs_fold(AhbState *s,const size_t *list,size_t n,double *const *uv)
{
    AsmRun *run=s->run;
    for(size_t k=0;k<n;k++)ahb_leaf_register(s,list[k],uv && uv[k]?uv[k]:run->charts[list[k]].placed_uv);
    if(n==1)return list[0];
    if(ahb_reserve(s,s->nodes+1))return SIZE_MAX;
    size_t p=s->nodes++,faces=0;double area=0;
    for(size_t k=0;k<n;k++){faces+=run->charts[list[k]].nf;area+=run->charts[list[k]].area3d;}
    s->node[p]=(AhbNode){{list[0],list[1]},SIZE_MAX,list[0],list[n-1],n,faces,1,s->attempts,AHB_PARENT,area};
    s->frame[p]=s->frame[list[0]];s->refused_frame[p]=SIZE_MAX;
    for(size_t k=0;k<n;k++){
        size_t c=list[k];s->owner[c]=p;s->next[c]=k+1<n?list[k+1]:SIZE_MAX;s->node[c].parent=p;
        run->charts[c].placement_group=(int32_t)p;
    }
    s->roots-=n-1;
    return p;
}

/* The reduction's relations: inside one group, never between two neighbour
 * roots (a plan there would retry what the first run refused). */
static int ahs_edge(const AsmRelation *r,const size_t *group_of,const uint8_t *kind,const size_t *piece_of)
{
    size_t a=(size_t)r->a,b=(size_t)r->b;
    if(group_of[a]==SIZE_MAX || group_of[a]!=group_of[b])return 0;
    return kind[a]==1 || kind[b]==1 || piece_of[a]==piece_of[b];
}

static void ahs_index(AhbState *s,const size_t *group_of,const uint8_t *kind,const size_t *piece_of)
{
    ahb_index(s);
    const AsmRun *run=s->run;size_t nc=run->n_charts,w=0;
    size_t *first=ARENA_ALLOC(s->arena,(nc+1)*sizeof *first);first[0]=0;
    for(size_t c=0;c<nc;c++){
        for(size_t j=s->rel_first[c];j<s->rel_first[c+1];j++)
            if(ahs_edge(run->rels+s->rel_list[j],group_of,kind,piece_of))s->rel_list[w++]=s->rel_list[j];
        first[c+1]=w;
    }
    s->rel_first=first;
}

/* After the reduction: a group's pieces (roots reaching the minimum), their
 * area, the largest and the correspondences left dislocated inside roots. */
static void ahs_group_after(const AhbState *s,Arena_T arena,const size_t *group_of,size_t ng,double minimum,size_t min_corr,AhsGroup *g)
{
    const AsmRun *run=s->run;size_t nc=run->n_charts;Arena_Mark mark=Arena_save(arena);
    double *root_area=ARENA_CALLOC(arena,s->nodes?s->nodes:1,sizeof *root_area);
    for(size_t c=0;c<nc;c++)if(group_of[c]!=SIZE_MAX && s->owner[c]!=SIZE_MAX)root_area[s->owner[c]]+=run->charts[c].area3d;
    for(size_t k=0;k<ng;k++){g[k].pieces_after=g[k].disloc_after=0;g[k].area_after=g[k].largest_after=0;}
    for(size_t n=0;n<s->nodes;n++){
        if(!ahb_active(s,n) || !(root_area[n]>=minimum))continue;
        size_t k=group_of[s->node[n].head];if(k==SIZE_MAX)continue;
        g[k].pieces_after++;g[k].area_after+=root_area[n];if(root_area[n]>g[k].largest_after)g[k].largest_after=root_area[n];
    }
    double *buf=ARENA_ALLOC(arena,ahs_max_corr(run)*sizeof *buf),*frame=ARENA_ALLOC(arena,4*nc*sizeof *frame);ahs_frames(run,frame);
    for(size_t i=0;i<run->n_rels;i++){
        const AsmRelation *r=run->rels+i;
        if(!ahs_seam(r,nc) || r->corr_count<0 || (size_t)r->corr_count<min_corr)continue;
        size_t a=(size_t)r->a,b=(size_t)r->b;
        if(group_of[a]==SIZE_MAX || group_of[a]!=group_of[b] || s->owner[a]==SIZE_MAX || s->owner[a]!=s->owner[b])continue;
        size_t n=0;double d=ahs_gap(run,frame,r,buf,&n);
        if(n>=min_corr && d>ASM_SEAM_TOLERANCE_VOX)g[group_of[a]].disloc_after+=n;
    }
    Arena_restore(arena,mark);
}

/* Levels one root in place when it pays: kept only when every required seam
 * that passed in it still passes, it stays free of contact and its bend
 * shrinks. Returns 1 levelled, 0 refused or nothing to do, -1 on error. */
static int ahs_straighten(Arena_T arena,AsmRun *run,const size_t *list,size_t n,const AsmAxis *axis,double *arch_before,double *arch_after)
{
    size_t nc=run->n_charts,nv=0,nf=0;*arch_before=*arch_after=0;
    for(size_t k=0;k<n;k++){nv+=run->charts[list[k]].nv;nf+=run->charts[list[k]].nf;}
    if(!nv || !nf || nv>=(size_t)INT32_MAX || 3*nf>=(size_t)INT32_MAX)return 0;
    Arena_Mark mark=Arena_save(arena);int rc=-1;
    uint8_t *member=ARENA_CALLOC(arena,nc,1);for(size_t k=0;k<n;k++)member[list[k]]=1;
    AsmField *f0=AsmField_new_local(arena,run,member,NULL);if(!f0)goto done;
    uint8_t *passed=ARENA_CALLOC(arena,f0->n_seams?f0->n_seams:1,1);size_t n_seams=f0->n_seams;
    for(size_t i=0;i<f0->n_seams;i++)if(f0->seams[i].required){AsmSeamMeasure m;AsmField_seam(f0,i,f0->uv,&m);passed[i]=(uint8_t)!!m.pass;}
    if(AsmField_build_contacts(f0))goto done;
    AsmContactStats c0={0};if(AsmContacts_measure(f0->contacts,f0->uv,NULL,NULL,NULL,&c0) || !c0.complete)goto done;
    float *xyz=ARENA_ALLOC(arena,3*nv*sizeof *xyz);double *uv=ARENA_ALLOC(arena,2*nv*sizeof *uv),*keep=ARENA_ALLOC(arena,2*nv*sizeof *keep);
    int32_t *faces=ARENA_ALLOC(arena,3*nf*sizeof *faces),*chart=ARENA_ALLOC(arena,nv*sizeof *chart);
    size_t v=0,t=0;
    for(size_t k=0;k<n;k++){
        const AsmChart *ch=run->charts+list[k];
        memcpy(xyz+3*v,ch->xyz,3*ch->nv*sizeof *xyz);memcpy(uv+2*v,ch->placed_uv,2*ch->nv*sizeof *uv);
        for(size_t i=0;i<ch->nv;i++)chart[v+i]=(int32_t)k;
        for(size_t i=0;i<3*ch->nf;i++)faces[t+i]=ch->faces[i]+(int32_t)v;
        v+=ch->nv;t+=3*ch->nf;
    }
    memcpy(keep,uv,2*nv*sizeof *keep);
    AsmLevelOpts lo;AsmLevel_defaults(&lo);AsmLevelStats st;
    if(AsmLevel_piece(arena,xyz,uv,nv,faces,nf,chart,axis,&lo,&st))goto done;
    *arch_before=st.arch_before;*arch_after=st.arch_after;
    if(!st.fitted || !(st.arch_after<st.arch_before)){rc=0;goto done;}
    v=0;for(size_t k=0;k<n;k++){AsmChart *ch=run->charts+list[k];memcpy(ch->placed_uv,uv+2*v,2*ch->nv*sizeof *uv);v+=ch->nv;}
    int okay=1;
    AsmField *f1=AsmField_new_local(arena,run,member,NULL);
    if(!f1 || f1->n_seams!=n_seams)okay=0;
    for(size_t i=0;okay && i<n_seams;i++)if(passed[i]){AsmSeamMeasure m;AsmField_seam(f1,i,f1->uv,&m);if(!m.pass)okay=0;}
    if(okay && AsmField_build_contacts(f1))okay=0;
    AsmContactStats c1={0};
    if(okay && (AsmContacts_measure(f1->contacts,f1->uv,NULL,NULL,NULL,&c1) || !c1.complete || c1.pairs>c0.pairs))okay=0;
    if(!okay){
        v=0;for(size_t k=0;k<n;k++){AsmChart *ch=run->charts+list[k];memcpy(ch->placed_uv,keep+2*v,2*ch->nv*sizeof *keep);v+=ch->nv;}
        rc=0;goto done;
    }
    rc=1;
done:
    Arena_restore(arena,mark);return rc;
}

/* The pass over a finished run in memory (see the head of this file). winding
 * NULL: no stacked-layer certificate, so nothing is tightened. */
static int ahs_run(AsmRun *run,const AsmAxis *axis,const AsmWinding *winding,const char *dir,double seconds,int workers,
                   const AhsOpts *o,AhsResult *res)
{
    double started=ves_clock_sec();memset(res,0,sizeof *res);res->certificate=winding!=NULL;
    size_t nc=run->n_charts,nr=run->n_rels;if(!nc)return -1;
    Arena_T arena=Arena_new(),scratch=Arena_new();int rc=-1,okay=1;AhbState state;memset(&state,0,sizeof state);
    size_t *piece_of=ARENA_ALLOC(arena,nc*sizeof *piece_of),np=ahs_pieces(scratch,run,piece_of);
    AhsPiece *pc=ARENA_CALLOC(arena,np?np:1,sizeof *pc);
    if(ahs_measure(scratch,run,axis,piece_of,np,o,pc))goto done;
    ahs_tally(pc,np,o,res);
    size_t *first=NULL,*list=NULL;ahs_piece_lists(arena,piece_of,nc,np,&first,&list);
    /* groups: each tighten candidate with its soft neighbours (union-find over pieces) */
    size_t *root=ARENA_ALLOC(arena,(np?np:1)*sizeof *root);uint8_t *in_group=ARENA_CALLOC(arena,np?np:1,1);
    for(size_t p=0;p<np;p++){root[p]=p;if(winding && (pc[p].decision&AHS_TIGHTEN))in_group[p]=1;}
    if(winding)for(size_t i=0;i<nr;i++){
        const AsmRelation *r=run->rels+i;
        if(!ahs_seam(r,nc) || !ahb_rejoinable_crosswrap(r))continue;
        size_t pa=piece_of[r->a],pb=piece_of[r->b];
        if(pa==SIZE_MAX || pb==SIZE_MAX || pa==pb || !((pc[pa].decision|pc[pb].decision)&AHS_TIGHTEN))continue;
        in_group[pa]=in_group[pb]=1;
        size_t x=apr_root(root,pa),y=apr_root(root,pb);if(x!=y)root[x>y?x:y]=x<y?x:y;
    }
    size_t ng=0,*group_id=ARENA_ALLOC(arena,(np?np:1)*sizeof *group_id);
    for(size_t p=0;p<np;p++)group_id[p]=SIZE_MAX;
    for(size_t p=0;p<np;p++)if(in_group[p]){size_t x=apr_root(root,p);if(group_id[x]==SIZE_MAX)group_id[x]=ng++;pc[p].group=group_id[x];}
    res->groups=ng;
    /* kind 1: re-certified as leaves (candidates' charts, unplaced charts beside them); kind 2: a neighbour root */
    uint8_t *kind=ARENA_CALLOC(arena,nc,1);size_t *group_of=ARENA_ALLOC(arena,nc*sizeof *group_of);
    for(size_t c=0;c<nc;c++){
        group_of[c]=SIZE_MAX;size_t p=piece_of[c];
        if(p==SIZE_MAX || pc[p].group==SIZE_MAX)continue;
        group_of[c]=pc[p].group;kind[c]=(uint8_t)((pc[p].decision&AHS_TIGHTEN)?1:2);
    }
    AhsGroup *g=ARENA_CALLOC(arena,ng?ng:1,sizeof *g);
    for(size_t i=0;i<nr && ng;i++){
        const AsmRelation *r=run->rels+i;
        if(!ahs_seam(r,nc) || r->corr_count<0 || (size_t)r->corr_count<o->min_corr)continue;
        size_t a=(size_t)r->a,b=(size_t)r->b;
        /* one ring: only the candidates' own charts reach out */
        size_t from=kind[a]==1 && piece_of[a]!=SIZE_MAX?a:kind[b]==1 && piece_of[b]!=SIZE_MAX?b:SIZE_MAX,u=from==a?b:a;
        if(from==SIZE_MAX || piece_of[u]!=SIZE_MAX || group_of[u]!=SIZE_MAX || !AsmChart_in_layout(run->charts+u))continue;
        group_of[u]=group_of[from];kind[u]=1;g[group_of[from]].unplaced++;
    }
    /* before: as after (ahs_group_after), pieces reaching the minimum; dislocations in every piece */
    for(size_t p=0;p<np;p++)if(pc[p].group!=SIZE_MAX){
        AhsGroup *G=g+pc[p].group;G->disloc_before+=pc[p].dislocated_corr;
        if(!(pc[p].area>=o->minimum))continue;
        G->pieces_before++;G->area_before+=pc[p].area;if(pc[p].area>G->largest_before)G->largest_before=pc[p].area;
    }
    for(size_t c=0;c<nc;c++)if(group_of[c]!=SIZE_MAX){g[group_of[c]].charts++;res->group_charts++;}
    /* snapshots: every chart's placement and every relation, for restoring a refused group and for the finisher */
    AsmChart *chart_before=ARENA_ALLOC(arena,nc*sizeof *chart_before);memcpy(chart_before,run->charts,nc*sizeof *chart_before);
    AsmRelation *base=ARENA_ALLOC(arena,(nr?nr:1)*sizeof *base);if(nr)memcpy(base,run->rels,nr*sizeof *base);
    double mfaces=0;for(size_t c=0;c<nc;c++)mfaces+=(double)run->charts[c].nf/1e6;
    double straighten_faces=0;
    for(size_t p=0;p<np;p++)if(pc[p].decision&(AHS_STRAIGHTEN|AHS_TIGHTEN))straighten_faces+=(double)pc[p].faces/1e6;
    double reserve=ASM_SUBREGION_STRAIGHTEN_SEC_PER_MFACE*straighten_faces,reduce_deadline=started,join_deadline=started;
    ahb_deadlines(started,fmax(seconds-reserve,ASM_REPAIR_SEQUENCE_FINALIZE_SEC+1),mfaces,&reduce_deadline,&join_deadline);
    if(ahb_init(&state,run,arena))goto done;
    state.workers=(size_t)workers;state.winding=winding;state.duplicates=ASM_SUBREGION_TIGHTEN_DUPLICATES;
    /* leaves: kind 1 certified on `workers` threads (kept shapes), registered in chart order */
    double **leaf_uv=ARENA_CALLOC(arena,nc,sizeof *leaf_uv);uint8_t *kept=ARENA_CALLOC(arena,nc,1);
    {
        Arena_T *pool=ARENA_ALLOC(scratch,(size_t)workers*sizeof *pool);
        for(int t=0;t<workers;t++)pool[t]=Arena_new_sized((size_t)1<<22);
        for(size_t c=0;c<nc;c++)if(kind[c]==1 && AsmChart_in_layout(run->charts+c))leaf_uv[c]=ARENA_ALLOC(arena,2*(run->charts[c].nv?run->charts[c].nv:1)*sizeof **leaf_uv);
        int total=(int)nc,i=0;
#pragma omp parallel for schedule(dynamic,8) num_threads(workers)
        for(i=0;i<total;i++){
            int t=0;
#ifdef _OPENMP
            t=omp_get_thread_num();
#endif
            size_t c=(size_t)i;if(!leaf_uv[c])continue;
            Arena_Mark mark=Arena_save(pool[t]);const char *why="";
            kept[c]=(uint8_t)ahb_leaf_certify(&state,pool[t],c,leaf_uv[c],&why);
            Arena_restore(pool[t],mark);
        }
        for(int t=0;t<workers;t++)Arena_dispose(pool+t);
    }
    for(size_t c=0;c<nc;c++){
        if(kind[c]!=1)continue;
        if(kept[c]){ahb_leaf_register(&state,c,leaf_uv[c]);state.incumbent[c]=(uint8_t)AsmChart_registered(chart_before+c);g[group_of[c]].leaves++;}
        else ahb_unregister(run->charts+c);
    }
    /* every other piece is a finished root; a neighbour root moves on a copy of its coordinates */
    for(size_t p=0;p<np;p++){
        size_t n=first[p+1]-first[p];const size_t *l=list+first[p];
        if(!n || kind[l[0]]==1)continue;
        double **copy=NULL;
        if(kind[l[0]]==2){
            copy=ARENA_ALLOC(scratch,n*sizeof *copy);
            for(size_t k=0;k<n;k++){
                const AsmChart *ch=run->charts+l[k];copy[k]=ARENA_ALLOC(arena,2*(ch->nv?ch->nv:1)*sizeof **copy);
                memcpy(copy[k],ch->placed_uv,2*ch->nv*sizeof **copy);state.incumbent[l[k]]=1;
            }
        }
        if(ahs_fold(&state,l,n,copy)==SIZE_MAX)goto done;
    }
    /* the group's cross-wrap vetoes become obligations; the reduction sees only the groups */
    size_t soft_required=0;
    for(size_t i=0;i<nr;i++){
        AsmRelation *r=run->rels+i;
        if(!ahs_seam(r,nc) || AsmField_relation_required(r) || !ahb_rejoinable_crosswrap(r) || !ahs_edge(r,group_of,kind,piece_of))continue;
        r->continuity|=ASM_CONT_REQUIRED;soft_required+=AsmField_relation_required(r)!=0;
    }
    ahs_index(&state,group_of,kind,piece_of);
    size_t recertified=0;for(size_t k=0;k<ng;k++)recertified+=g[k].leaves;
    fprintf(stderr,"[subregion] %zu pieces: %zu kibble, %zu individual sheets, %zu clean sheets; %zu to straighten, %zu to tighten "
        "in %zu groups (%zu charts, %zu re-certified leaves); %zu cross-wrap vetoes required; certificate %s\n",
        res->pieces,res->kibble,res->individual,res->clean,res->straighten,res->tighten,ng,res->group_charts,
        recertified,soft_required,winding?"on":"off (nothing is tightened)");
    double reduce_started=ves_clock_sec();
    if(ng){
        if(ahb_open_ledgers(&state,dir))goto done;
        state.no_escalate=ASM_REPAIR_HIERARCHY_JOIN_PHASE;
        if(ahb_reduce(&state,reduce_deadline))goto done;
        if(ASM_REPAIR_HIERARCHY_JOIN_PHASE && !ahb_stop_requested()){
            size_t sole=0;ahb_join_prepare(&state,&sole);ahs_index(&state,group_of,kind,piece_of);
            if(ahb_reduce(&state,join_deadline))goto done;
        }
        ahb_close_ledgers(&state,&okay);if(!okay || ahb_write_ledgers(&state,dir))goto done;
    }
    res->reduce_seconds=ves_clock_sec()-reduce_started;res->merges=state.merges;res->attempts=state.attempts;
    /* judge each group; a refused one gets its pieces back exactly */
    if(ng){
        ahs_group_after(&state,scratch,group_of,ng,o->minimum,o->min_corr,g);
        for(size_t c=0;c<nc;c++)if(group_of[c]!=SIZE_MAX && !AsmChart_registered(chart_before+c) && state.owner[c]!=SIZE_MAX)g[group_of[c]].placed_new++;
        for(size_t k=0;k<ng;k++){
            AhsGroup *G=g+k;
            G->accepted=G->area_after>=(1-o->area_loss)*G->area_before && G->largest_after>=G->largest_before*(1-1e-9) &&
                        (G->pieces_after<G->pieces_before || G->disloc_after<G->disloc_before);
            res->groups_kept+=(size_t)G->accepted;
        }
        for(size_t c=0;c<nc;c++){
            size_t k=group_of[c];if(k==SIZE_MAX || g[k].accepted)continue;
            run->charts[c]=chart_before[c];state.owner[c]=SIZE_MAX;
        }
        for(size_t i=0;i<nr;i++){
            AsmRelation *r=run->rels+i;
            if(r->a<0 || r->b<0 || (size_t)r->a>=nc || (size_t)r->b>=nc)continue;
            size_t ka=group_of[r->a],kb=group_of[r->b];
            if((ka!=SIZE_MAX && !g[ka].accepted) || (kb!=SIZE_MAX && !g[kb].accepted)){r->flags=base[i].flags;r->continuity=base[i].continuity;}
        }
        for(size_t p=0;p<np;p++){
            if(pc[p].group==SIZE_MAX)continue;
            if(g[pc[p].group].accepted){pc[p].tightened=1;continue;}
            if(ahs_fold(&state,list+first[p],first[p+1]-first[p],NULL)==SIZE_MAX)goto done;
        }
        char path[2048];snprintf(path,sizeof path,"%s/subregion_groups.csv",dir);
        FILE *fp=fopen(path,"wb");if(!fp)goto done;
        okay=fputs("group,charts,leaves,unplaced,placed_new,pieces_before,pieces_after,area_before,area_after,largest_before,largest_after,"
                   "dislocated_corr_before,dislocated_corr_after,kept\n",fp)>=0;
        for(size_t k=0;k<ng && okay;k++){
            const AhsGroup *G=g+k;
            okay=fprintf(fp,"%zu,%zu,%zu,%zu,%zu,%zu,%zu,%.17g,%.17g,%.17g,%.17g,%zu,%zu,%d\n",k,G->charts,G->leaves,G->unplaced,G->placed_new,
                G->pieces_before,G->pieces_after,G->area_before,G->area_after,G->largest_before,G->largest_after,G->disloc_before,G->disloc_after,G->accepted)>=0;
        }
        if(fclose(fp))okay=0;if(!okay)goto done;
        fprintf(stderr,"[subregion] tightening: %zu of %zu groups kept, %zu merges in %zu attempts, %.1f s\n",
            res->groups_kept,ng,state.merges,state.attempts,res->reduce_seconds);
    }
    /* straighten every candidate piece of the result: a kept group's roots are measured again */
    double straighten_started=ves_clock_sec();
    {
        size_t *members=ARENA_ALLOC(arena,nc*sizeof *members);
        for(size_t n=0;n<state.nodes;n++){
            if(!ahb_active(&state,n) || state.node[n].charts<o->min_charts || !(state.node[n].area>=o->minimum))continue;
            size_t k=ahb_node_charts(&state,n,members),head=state.node[n].head,p=piece_of[head];
            int fresh=group_of[head]!=SIZE_MAX && g[group_of[head]].accepted;
            unsigned decision=0;
            if(fresh || p==SIZE_MAX){
                AhsPiece q;memset(&q,0,sizeof q);q.charts=k;q.area=state.node[n].area;
                AsmLevelShape shape;if(ahs_shape(scratch,run,members,k,axis,&shape))goto done;
                q.fitted=shape.fitted;q.spread_deg=shape.spread_deg;q.arch=shape.arch;q.extent=shape.extent;
                unsigned why=0;decision=ahs_classify(&q,o,&why)&AHS_STRAIGHTEN;
            }
            else decision=pc[p].decision&AHS_STRAIGHTEN;
            if(!decision)continue;
            double before=0,after=0;int lv=ahs_straighten(scratch,run,members,k,axis,&before,&after);
            if(lv<0)goto done;
            if(lv){res->straightened++;for(size_t i=0;i<k;i++)if(piece_of[members[i]]!=SIZE_MAX)pc[piece_of[members[i]]].straightened=1;}
            else res->straighten_refused++;
        }
    }
    res->straighten_seconds=ves_clock_sec()-straighten_started;
    fprintf(stderr,"[subregion] straightening: %zu pieces levelled, %zu refused, %.1f s\n",res->straightened,res->straighten_refused,res->straighten_seconds);
    if(ahs_write_pieces(dir,pc,np,o))goto done;
    if(ahb_finish(&state,dir,join_deadline,base,0,o->minimum,0,&res->finish))goto done;
    res->seconds=ves_clock_sec()-started;rc=0;
done:
    Arena_dispose(&scratch);Arena_dispose(&arena);return rc;
}

static int ahs_write_summary(const char *dir,const char *name,const AhsResult *res,const AhsOpts *o,int tested_only)
{
    char path[2048];snprintf(path,sizeof path,"%s/%s",dir,name);
    FILE *fp=fopen(path,"wb");if(!fp)return -1;
    int okay=fprintf(fp,"{\"schema\":\"native-subregion-v1\",\"tested_only\":%s,\"minimum_piece_area\":%.17g,\"pieces\":%zu,\"area\":%.17g,"
        "\"kibble\":%zu,\"individual_sheets\":%zu,\"clean_sheets\":%zu,\"to_straighten\":%zu,\"to_tighten\":%zu,\"certificate\":%s,"
        "\"groups\":%zu,\"groups_kept\":%zu,\"group_charts\":%zu,\"merges\":%zu,\"attempts\":%zu,\"straightened\":%zu,\"straighten_refused\":%zu,"
        "\"kept_charts\":%zu,\"kept_area\":%.17g,\"kept_components\":%zu,\"torn_seams\":%zu,\"geometry_qualified\":%s,"
        "\"reduce_seconds\":%.17g,\"straighten_seconds\":%.17g,\"seconds\":%.17g,"
        "\"rules\":{\"min_charts\":%zu,\"min_corr\":%zu,\"min_fitted\":%zu,\"spread_deg\":%.17g,\"arch_px\":%.17g,\"arch_share\":%.17g,"
        "\"dislocated_corr\":%.17g,\"soft_share\":%.17g,\"big_area\":%.17g,\"area_loss\":%.17g}}\n",
        tested_only?"true":"false",o->minimum,res->pieces,res->area,res->kibble,res->individual,res->clean,res->straighten,res->tighten,
        res->certificate?"true":"false",res->groups,res->groups_kept,res->group_charts,res->merges,res->attempts,res->straightened,
        res->straighten_refused,res->finish.kept_charts,res->finish.kept_area,res->finish.kept_components,res->finish.torn_seams,
        res->finish.geometry_qualified?"true":"false",res->reduce_seconds,res->straighten_seconds,res->seconds,
        o->min_charts,o->min_corr,o->min_fitted,o->spread_deg,o->arch_px,o->arch_share,o->dislocated_corr,o->soft_share,o->big_area,o->area_loss)>=0;
    if(fclose(fp))okay=0;
    return okay?0:-1;
}

/* The verdicts alone (nothing moves): subregions.csv and subregion_test.json. */
int AsmRepair_subregion_test_case(const char *input,const char *axis_csv,const char *dir,double minimum)
{
    if(!input || !axis_csv || !dir || !(minimum>0) || !isfinite(minimum))return -1;
    Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};run.arena=arena;int rc=-1;
    if(AsmStore_read_run(input,&run) || !run.n_charts)goto done;
    const AsmAxis *axis=AsmAxis_load(arena,axis_csv);if(!axis){fprintf(stderr,"[subregion] cannot read the axis %s\n",axis_csv);goto done;}
    AhsOpts o;ahs_defaults(&o,minimum);AhsResult res;memset(&res,0,sizeof res);
    size_t *piece_of=ARENA_ALLOC(arena,run.n_charts*sizeof *piece_of),np=ahs_pieces(scratch,&run,piece_of);
    AhsPiece *pc=ARENA_CALLOC(arena,np?np:1,sizeof *pc);
    if(ahs_measure(scratch,&run,axis,piece_of,np,&o,pc))goto done;
    ahs_tally(pc,np,&o,&res);ves_mkdir(dir);
    if(ahs_write_pieces(dir,pc,np,&o) || ahs_write_summary(dir,"subregion_test.json",&res,&o,1))goto done;
    fprintf(stderr,"[subregion test] %zu pieces: %zu kibble, %zu individual sheets, %zu clean sheets; %zu to straighten, %zu to tighten\n",
        res.pieces,res.kibble,res.individual,res.clean,res.straighten,res.tighten);
    rc=0;
done:
    Arena_dispose(&scratch);Arena_dispose(&arena);return rc;
}

int AsmRepair_subregion_case(const char *input,const char *inventory,const char *axis_csv,const char *dir,double seconds,double minimum,int workers)
{
    if(!input || !inventory || !axis_csv || !dir || !(seconds>ASM_REPAIR_SEQUENCE_FINALIZE_SEC) || !isfinite(seconds) ||
       !(minimum>0) || !isfinite(minimum) || workers<1 || workers>64)return -1;
    ahb_stop_arm(dir);
    Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;int rc=-1,threads=1;
    if(AsmStore_read_run(input,&run) || !run.continuity_ready || !run.n_charts)goto done;
    const AsmAxis *axis=AsmAxis_load(arena,axis_csv);if(!axis){fprintf(stderr,"[subregion] cannot read the axis %s\n",axis_csv);goto done;}
    AsmWinding winding;memset(&winding,0,sizeof winding);AsmWindingStats wstats;memset(&wstats,0,sizeof wstats);char hits[2048];
    int found=AsmWinding_hits_resolve(inventory,hits,sizeof hits);   /* (2026-11-05) beside the inventory, or its record */
    if(found!=0 && !AsmWinding_hits_missing_allowed("subregion",inventory))goto done;
    int status=found!=0?1:AsmWinding_build(arena,&run,hits,&winding,&wstats);
    if(status<0)goto done;
    const AsmWinding *w=!status && wstats.pairs_valid && ASM_WINDING_EJECT?&winding:NULL;
    ves_mkdir(dir);if(AsmWinding_hits_record(dir,found==0?hits:NULL))goto done;threads=AsmField_threads(ASM_REGION_REFINE_CONTACT_THREADS);
    AhsOpts o;ahs_defaults(&o,minimum);AhsResult res;
    if(ahs_run(&run,axis,w,dir,seconds,workers,&o,&res))goto done;
    if(ahs_write_summary(dir,"subregion.json",&res,&o,0))goto done;
    fprintf(stderr,"[subregion] done: %zu pieces kept (%.1f vox^2), %zu groups tightened, %zu pieces straightened, qualified %s, %.1f s\n",
        res.finish.kept_components,res.finish.kept_area,res.groups_kept,res.straightened,res.finish.geometry_qualified?"yes":"no",res.seconds);
    rc=0;
done:
    AsmField_threads(threads);Arena_dispose(&arena);return rc;
}
