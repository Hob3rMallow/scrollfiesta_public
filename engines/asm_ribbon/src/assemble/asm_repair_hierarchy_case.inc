/* A partial tree is a work checkpoint, not a qualified sheet. The candidate
 * deliverable joins roots with the incumbent's own finalize primitive, keeps
 * one certified component per original required-source region and is
 * audited independently. Every other root stays in hierarchy_state.asr. */

static int ahb_write_ledgers(const AhbState *s,const char *dir)
{
    char path[2048];FILE *fp=NULL;int okay=1;
    snprintf(path,sizeof path,"%s/hierarchy_nodes.csv",dir);fp=fopen(path,"wb");if(!fp)return -1;
    okay=fputs("node,kind,attempt,parent,left,right,head,tail,charts,faces,level,source_area,active\n",fp)>=0;
    for(size_t n=0;n<s->nodes && okay;n++)if(s->node[n].charts){
        const AhbNode *p=s->node+n;
        okay=fprintf(fp,"%zu,%s,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%.17g,%d\n",n,ahb_kind_name[p->kind],p->attempt,p->parent,
            p->child[0],p->child[1],p->head,p->tail,p->charts,p->faces,p->level,p->area,ahb_active(s,n))>=0;
    }
    if(fclose(fp))okay=0;if(!okay)return -1;
    snprintf(path,sizeof path,"%s/hierarchy_refused.csv",dir);fp=fopen(path,"wb");if(!fp)return -1;
    okay=fputs("left,right,attempt,terminal,reason,seconds,conflicts,ejectable,violation,parent_area,larger_child_area\n",fp)>=0;
    for(size_t k=0;k<s->refusals && okay;k++){
        const AhbRefusal *r=s->refusal+k;
        okay=fprintf(fp,"%llu,%llu,%llu,%llu,%s,%.17g,%llu,%llu,%.17g,%.17g,%.17g\n",(unsigned long long)r->a,(unsigned long long)r->b,
            (unsigned long long)r->attempt,(unsigned long long)r->terminal,r->reason,r->seconds,(unsigned long long)r->conflicts,
            (unsigned long long)r->ejectable,r->violation,r->parent_area,r->larger_area)>=0;
    }
    if(fclose(fp))okay=0;return okay?0:-1;
}

/* The seam re-closure before selection (ahb_reclose): roots with a failing internal required seam, their outcomes,
 * and the tears / kept area of the accepted roots by their own selection before and after. */
typedef struct AhbRecloseTotals {
    int enabled;
    size_t roots,solved,accepted,no_gain,not_better,contacts,failed,deadline,tears_before,tears_after;
    double kept_area_before,kept_area_after,seconds;
} AhbRecloseTotals;

typedef struct AhbFinish {
    size_t roots,registered,join_attempts,joins,join_clusters,joins_reverted,cover_unregistered,region_unregistered,kept_charts,kept_components;
    size_t reflected_components,torn_seams;
    double kept_area,reflected_area,join_seconds,finalize_seconds;
    int geometry_qualified;
    AhbRecloseTotals reclose;
} AhbFinish;

/* A component's reflection is a free gauge: every internal seam keeps its
 * parity and every face its metric. Bottom-up merges inherit whichever
 * anchor leaf survived, so present each kept component in the handedness
 * its input charts carried over the larger part of its area: the same
 * convention the source inventory or checkpoint gave the incumbent. */
static void ahb_orient_deferred(Arena_T arena,AsmRun *cand,const uint8_t *input_mirror,const uint8_t *keep,const size_t *label,
                                uint8_t *reflection,AhbFinish *out)
{
    size_t nc=cand->n_charts;Arena_Mark mark=Arena_save(arena);
    double *flip=ARENA_CALLOC(arena,nc,sizeof *flip),*total=ARENA_CALLOC(arena,nc,sizeof *total);
    for(size_t c=0;c<nc;c++)if(keep[c]){
        const AsmChart *ch=cand->charts+c;size_t r=label[c];total[r]+=ch->area3d;
        if(!!(ch->flags&ASM_CHART_MIRROR)!=input_mirror[c])flip[r]+=ch->area3d;
    }
    for(size_t c=0;c<nc;c++)if(keep[c] && label[c]==c && flip[c]>total[c]-flip[c]){out->reflected_components++;out->reflected_area+=total[c];}
    for(size_t c=0;c<nc;c++){
        if(!keep[c])continue;
        size_t r=label[c];if(!(flip[r]>total[r]-flip[r]))continue;
        AsmChart *ch=cand->charts+c;ch->flags^=ASM_CHART_MIRROR;
        if(reflection)reflection[c]^=1;
        else for(size_t v=0;v<ch->nv;v++)ch->placed_uv[2*v]=-ch->placed_uv[2*v];
    }
    Arena_restore(arena,mark);
}

static void ahb_orient(Arena_T arena,AsmRun *cand,const uint8_t *input_mirror,const uint8_t *keep,const size_t *label,AhbFinish *out)
{ahb_orient_deferred(arena,cand,input_mirror,keep,label,NULL,out);}

static void ahb_unregister(AsmChart *ch)
{
    ch->placed=0;ch->placement_state=ASM_PLACE_NONE;ch->placed_uv=NULL;
}

/* Keep, in every required-source region whose in-layout source area reaches
 * the minimum, only its largest passing-required component. Regions are
 * those of the relations before the finisher (base): a finisher join makes
 * its optional seam required, and a region fused that way through one of its
 * lesser pieces kept only that piece or its own largest (PHerc0139 10^3 lost
 * 42 charts, PHerc1447 10^3 63, all in regions fused by joins; 2026-09-26).
 * A component is judged in each region by the area it has there, so a join
 * never costs a region its largest piece. A finisher join whose seam does not
 * end up passing between two kept charts reverts to its base continuity, so
 * the audit's source regions are the selection's. Components are chosen
 * first. A failing required seam left between two KEPT charts (a finisher
 * join may close a loop only partly) is then resolved by unregistering the
 * endpoint whose loss is smaller, and the choice repeats. Material that is
 * being dropped never costs a kept chart. */
typedef struct AhbShare {size_t region,label,chart;double area;} AhbShare;

static int ahb_share_order(const void *a,const void *b)
{
    const AhbShare *x=a,*y=b;
    if(x->region!=y->region)return x->region<y->region?-1:1;
    if(x->label!=y->label)return x->label<y->label?-1:1;
    return x->chart<y->chart?-1:x->chart>y->chart;
}

/* A seam joins two charts' coordinates only inside one certified root: a
 * root is a frame of its own, so a seam between two roots can pass only by
 * coincidence. NULL judges seams by geometry alone. */
static int ahb_same_frame(const size_t *owner,size_t a,size_t b)
{return !owner || owner[a]==owner[b];}

static int ahb_select_measured(Arena_T arena,AsmRun *cand,const AsmRelation *base,double minimum,const uint8_t *input_mirror,const uint8_t *protect,
                      const size_t *owner,int tears,const AsmSeamMeasure *m,const uint8_t *present,const uint8_t *layout,
                      uint8_t *reflection,AhbFinish *out)
{
    size_t nc=cand->n_charts,nr=cand->n_rels;int rc=-1;
    Arena_Mark mark=Arena_save(arena);
    uint8_t *keep=ARENA_CALLOC(arena,nc,1),*removed=ARENA_CALLOC(arena,nc,1);
    size_t *chart=ARENA_ALLOC(arena,nc*sizeof *chart),*parent=ARENA_ALLOC(arena,nc*sizeof *parent);
    size_t *label=ARENA_ALLOC(arena,nc*sizeof *label),*region=ARENA_ALLOC(arena,nc*sizeof *region);
    size_t *best=ARENA_ALLOC(arena,nc*sizeof *best);
    double *sum=ARENA_ALLOC(arena,nc*sizeof *sum),*potential=ARENA_CALLOC(arena,nc,sizeof *potential);
    double *share=ARENA_ALLOC(arena,nc*sizeof *share);
    AhbShare *piece=ARENA_ALLOC(arena,nc*sizeof *piece);
    size_t (*link)[2]=ARENA_ALLOC(arena,(nr?nr:1)*sizeof *link);
    AhbConflict *edge=ARENA_ALLOC(arena,(nr?nr:1)*sizeof *edge);
    for(size_t c=0;c<nc;c++){region[c]=c;keep[c]=present?present[c]:(uint8_t)AsmChart_registered(cand->charts+c);}
    for(size_t i=0;i<nr;i++){
        const AsmRelation *r=base+i;if(!AsmField_relation_required(r))continue;
        size_t a=apr_root(region,(size_t)r->a),b=apr_root(region,(size_t)r->b);if(a!=b)region[a>b?a:b]=a<b?a:b;
    }
    for(size_t c=0;c<nc;c++){region[c]=apr_root(region,c);if(layout?layout[c]:AsmChart_in_layout(cand->charts+c))potential[region[c]]+=cand->charts[c].area3d;}
    size_t charts=0;AhbGraph g={cand,chart,0,(const size_t (*)[2])link,0};
    for(;;){
        charts=0;for(size_t c=0;c<nc;c++)if(keep[c]){chart[charts++]=c;removed[c]=0;}
        size_t links=0;
        for(size_t i=0;i<nr;i++){
            const AsmRelation *r=cand->rels+i;size_t a=(size_t)r->a,b=(size_t)r->b;
            if(a!=b && m[i].pass && keep[a] && keep[b] && ahb_same_frame(owner,a,b) && AsmField_relation_required(r)){link[links][0]=a;link[links][1]=b;links++;}
        }
        g.charts=charts;g.links=links;
        ahb_largest(&g,removed,parent,sum,label,NULL,NULL);
        /* Each component's area in each region, summed in chart order. */
        for(size_t k=0;k<charts;k++){size_t c=chart[k];piece[k]=(AhbShare){region[c],label[c],c,cand->charts[c].area3d};best[region[c]]=SIZE_MAX;}
        qsort(piece,charts,sizeof *piece,ahb_share_order);
        for(size_t k=0;k<charts;){
            size_t j=k,r=piece[k].region;double area=0;
            while(j<charts && piece[j].region==r && piece[j].label==piece[k].label)area+=piece[j++].area;
            if(best[r]==SIZE_MAX || area>share[r]){best[r]=piece[k].label;share[r]=area;}
            k=j;
        }
        size_t dropped=0,reverted=0;
        for(size_t k=0;k<charts;k++){
            size_t c=chart[k];
            /* The minimum area judges the piece, not only the region: a
             * region below it stays when the join phase has attached it to a
             * piece that reaches it (on PHerc0139 4x5x5, 8 former TINY
             * charts were joined to sheets and then dropped). With tears
             * every piece that reaches the minimum stays; the required seams
             * between kept pieces are recorded as tears below. */
            int drop=tears?sum[label[c]]<minimum:((potential[region[c]]<minimum && sum[label[c]]<minimum) || best[region[c]]!=label[c]);
            if(drop && !(protect && protect[c])){keep[c]=0;dropped++;}
        }
        out->region_unregistered+=dropped;
        for(size_t i=0;i<nr;i++){
            AsmRelation *r=cand->rels+i;size_t a=(size_t)r->a,b=(size_t)r->b;
            if(r->continuity==base[i].continuity || (keep[a] && keep[b] && m[i].pass && ahb_same_frame(owner,a,b)))continue;
            r->continuity=base[i].continuity;reverted++;
        }
        out->joins_reverted+=reverted;
        /* A dropped chart may have bridged kept ones: choose again on the
         * components that remain before judging seams. */
        if(dropped || reverted)continue;
        /* A required seam between two kept pieces cannot hold: the pieces are
         * separate frames. Under the tear policy it is recorded as a tear
         * (no obligation) rather than resolved by dropping a piece. */
        if(tears)for(size_t i=0;i<nr;i++){
            AsmRelation *r=cand->rels+i;size_t a=(size_t)r->a,b=(size_t)r->b;
            if(a==b || !keep[a] || !keep[b] || label[a]==label[b] || !AsmField_relation_required(r))continue;
            r->flags|=ASM_REL_TORN;
        }
        size_t edges=0,forced=0;
        for(size_t i=0;i<nr;i++){
            const AsmRelation *r=cand->rels+i;size_t a=(size_t)r->a,b=(size_t)r->b;
            if((m[i].pass && ahb_same_frame(owner,a,b)) || !keep[a] || !keep[b] || !AsmField_relation_required(r))continue;
            if(a==b){keep[a]=0;forced++;continue;}
            edge[edges++]=(AhbConflict){a<b?a:b,a<b?b:a,1};
        }
        out->cover_unregistered+=forced;
        if(!edges){if(forced)continue;break;}
        charts=0;for(size_t c=0;c<nc;c++)if(keep[c]){chart[charts++]=c;removed[c]=0;}
        links=0;
        for(size_t i=0;i<nr;i++){
            const AsmRelation *r=cand->rels+i;size_t a=(size_t)r->a,b=(size_t)r->b;
            if(a!=b && m[i].pass && keep[a] && keep[b] && ahb_same_frame(owner,a,b) && AsmField_relation_required(r)){link[links][0]=a;link[links][1]=b;links++;}
        }
        g.charts=charts;g.links=links;
        if(ahb_cover(arena,&g,edge,edges,NULL,SIZE_MAX,protect,removed))goto done;
        for(size_t k=0;k<charts;k++)if(removed[chart[k]]){keep[chart[k]]=0;out->cover_unregistered++;}
    }
    /* A tear needs both sides kept: one with a dropped side is a missing seam. */
    for(size_t i=0;i<nr;i++){
        AsmRelation *r=cand->rels+i;if(!(r->flags&ASM_REL_TORN) || (base[i].flags&ASM_REL_TORN))continue;
        if(keep[r->a] && keep[r->b])out->torn_seams++;else r->flags&=~(uint32_t)ASM_REL_TORN;
    }
    for(size_t c=0;c<nc;c++){
        if(!keep[c]){if(present?present[c]:AsmChart_registered(cand->charts+c))ahb_unregister(cand->charts+c);continue;}
        out->kept_charts++;out->kept_area+=cand->charts[c].area3d;out->kept_components+=label[c]==c;
    }
    ahb_orient_deferred(arena,cand,input_mirror,keep,label,reflection,out);
    rc=0;
done:
    Arena_restore(arena,mark);return rc;
}

static int ahb_select(Arena_T arena,AsmRun *cand,const AsmRelation *base,double minimum,const uint8_t *input_mirror,const uint8_t *protect,
                      const size_t *owner,int tears,AhbFinish *out)
{
    Arena_Mark mark=Arena_save(arena);AsmSeamMeasure *m=ARENA_ALLOC(arena,(cand->n_rels?cand->n_rels:1)*sizeof *m);
    int rc=AsmField_measure_source_seams(cand,m)?-1:
        ahb_select_measured(arena,cand,base,minimum,input_mirror,protect,owner,tears,m,NULL,NULL,NULL,out);
    Arena_restore(arena,mark);return rc;
}

/* Register every active root in its own frame, run the incumbent's component
 * frontier (rigid survey, then bounded local repair) until the join deadline,
 * select, pack along the scan axis, write proposal.asr and audit it. */
/* A seam the component frontier may join along (acf_queue's filter): a
 * source run, not dropped, not a contact or cross-wrap veto. */
static int ahb_join_seam(const AsmRelation *r)
{
    /* A relation the legacy cleaning loop dropped for contradicting the
     * global pose solve is a candidate too when ASM_REPAIR_HIERARCHY_JOIN_DROPPED
     * is set: the join's certificate judges it like any other. The contact and
     * cross-wrap vetoes stay. */
    uint32_t veto=ASM_REL_CONTACT|ASM_REL_CROSSWRAP|(ASM_REPAIR_HIERARCHY_JOIN_DROPPED?0u:(uint32_t)ASM_REL_DROPPED);
    return (r->continuity&(ASM_CONT_SOURCE|ASM_CONT_CUT|ASM_CONT_VERIFIED)) && !(r->flags&veto);
}

/* Lay the groups of a join field (the charts of one root share a group) out
 * apart, in group order, on shelves no wider than the square root of the
 * total cell area, centred on the origin. The gap is the widest group's
 * extent (at least ASM_REPAIR_HIERARCHY_FRAME_GAP_MIN), so a group moved onto
 * its partner cannot reach a third frame, and the coordinates stay small: one
 * rounding step stays far inside the audit's 1e-8 metric allowance. (One
 * whole-box field with frames 65,536 apart reached 2e6, where a 0.0009 vox^2
 * face failed the audit at sigma 1.2500000110; PHerc1447 10^3, 2026-09-26.) */
typedef struct AhbGroupChart {size_t group,chart;} AhbGroupChart;

static int ahb_group_chart_order(const void *a,const void *b)
{
    const AhbGroupChart *x=a,*y=b;
    if(x->group!=y->group)return x->group<y->group?-1:1;
    return x->chart<y->chart?-1:x->chart>y->chart;
}

static void ahb_separate_groups(AsmField *f,const size_t *group)
{
    const AsmRun *run=f->run;size_t n=run->n_charts,k=0;Arena_T scratch=Arena_new_sized((size_t)1<<20);
    AhbGroupChart *order=ARENA_ALLOC(scratch,(n?n:1)*sizeof *order);
    for(size_t i=0;i<n;i++)if(f->vertex_offset[i]!=SIZE_MAX)order[k++]=(AhbGroupChart){group[i],i};
    qsort(order,k,sizeof *order,ahb_group_chart_order);
    size_t *first=ARENA_ALLOC(scratch,(k+1)*sizeof *first),groups=0;
    double *box=ARENA_ALLOC(scratch,4*(k?k:1)*sizeof *box),gap=ASM_REPAIR_HIERARCHY_FRAME_GAP_MIN,area=0,wide=0;
    for(size_t i=0;i<k;i++){
        if(!i || order[i].group!=order[i-1].group){
            first[groups]=i;double *b=box+4*groups;b[0]=b[1]=DBL_MAX;b[2]=b[3]=-DBL_MAX;groups++;
        }
        double *b=box+4*(groups-1);size_t c=order[i].chart,at=f->vertex_offset[c];
        for(size_t v=0;v<run->charts[c].nv;v++)for(int d=0;d<2;d++){
            double x=f->uv[2*(at+v)+(size_t)d];b[d]=fmin(b[d],x);b[2+d]=fmax(b[2+d],x);
        }
    }
    first[groups]=k;
    for(size_t g=0;g<groups;g++){const double *b=box+4*g;if(b[0]<=b[2])gap=fmax(gap,fmax(b[2]-b[0],b[3]-b[1]));}
    for(size_t g=0;g<groups;g++){const double *b=box+4*g;if(b[0]<=b[2]){area+=(b[2]-b[0]+gap)*(b[3]-b[1]+gap);wide=fmax(wide,b[2]-b[0]);}}
    double limit=fmax(wide,sqrt(area)),x=0,y=0,row=0,width=0;
    double *shift=ARENA_ALLOC(scratch,2*(groups?groups:1)*sizeof *shift);
    for(size_t g=0;g<groups;g++){
        const double *b=box+4*g;shift[2*g]=shift[2*g+1]=0;if(!(b[0]<=b[2]))continue;
        double w=b[2]-b[0],h=b[3]-b[1];
        if(x>0 && x+w>limit){y+=row+gap;x=0;row=0;}
        shift[2*g]=x-b[0];shift[2*g+1]=y-b[1];width=fmax(width,x+w);x+=w+gap;row=fmax(row,h);
    }
    double centre[2]={.5*width,.5*(y+row)};
    for(size_t g=0;g<groups;g++){
        double t[2]={shift[2*g]-centre[0],shift[2*g+1]-centre[1]};
        for(size_t i=first[g];i<first[g+1];i++){
            size_t c=order[i].chart,at=f->vertex_offset[c];
            for(size_t v=0;v<run->charts[c].nv;v++)for(int d=0;d<2;d++)f->uv[2*(at+v)+(size_t)d]+=t[d];
        }
    }
    Arena_dispose(&scratch);
}

static size_t ahb_find_sorted(const size_t *x,size_t n,size_t key)
{
    size_t lo=0,hi=n;
    while(lo<hi){size_t mid=lo+(hi-lo)/2;if(x[mid]<key)lo=mid+1;else hi=mid;}
    return lo<n && x[lo]==key?lo:SIZE_MAX;
}

/* One cluster's joins in its own field: the aligned case's component
 * frontier (acf_solve) over the cluster's charts and relations only. Results
 * go to dest[] (one buffer per chart, allocated by the caller), the charts'
 * flags and the relations' continuity; the cluster's charts and relations
 * are its own, so clusters run concurrently. */
static int ahb_join_cluster(const AhbState *s,AsmRun *cand,const size_t *chart,size_t n,const size_t *rel,size_t nr,
                            double **dest,double deadline,AcfStats *st)
{
    Arena_T a=Arena_new_sized((size_t)1<<24);int rc=-1;memset(st,0,sizeof *st);
    AsmRun lr;memset(&lr,0,sizeof lr);lr.arena=a;lr.continuity_ready=1;lr.corr=cand->corr;lr.n_corr=lr.cap_corr=cand->n_corr;
    lr.charts=ARENA_ALLOC(a,(n?n:1)*sizeof *lr.charts);lr.n_charts=lr.cap_charts=n;
    lr.rels=ARENA_ALLOC(a,(nr?nr:1)*sizeof *lr.rels);lr.n_rels=lr.cap_rels=nr;
    size_t *group=ARENA_ALLOC(a,(n?n:1)*sizeof *group);
    for(size_t i=0;i<n;i++){
        const AsmChart *src=cand->charts+chart[i];AsmChart *ch=lr.charts+i;*ch=*src;ch->id=(int32_t)i;
        double *uv=ARENA_ALLOC(a,2*(src->nv?src->nv:1)*sizeof *uv);memcpy(uv,src->placed_uv,2*src->nv*sizeof *uv);ch->placed_uv=uv;
        group[i]=s->owner[chart[i]];
    }
    for(size_t j=0;j<nr;j++){
        AsmRelation r=cand->rels[rel[j]];
        r.a=(int32_t)ahb_find_sorted(chart,n,(size_t)r.a);r.b=(int32_t)ahb_find_sorted(chart,n,(size_t)r.b);lr.rels[j]=r;
    }
    AsmField *f=AsmField_new_local(a,&lr,NULL,NULL);if(!f)goto done;
    ahb_separate_groups(f,group);if(AsmField_commit(f,&lr))goto done;
    if(ves_clock_sec()<deadline){
        if(AsmField_build_contacts(f) || AsmContacts_refit(f->contacts,f->uv))goto done;
        AsmRepairOpts opts;AsmRepair_defaults(&opts);opts.patch_faces=ASM_REPAIR_COMPONENT_PATCH_FACES;
        opts.patch_field_faces=ASM_REPAIR_COMPONENT_FIELD_FACES;opts.patch_bytes=ASM_REPAIR_COMPONENT_PATCH_BYTES;
        opts.patch_seconds=ASM_REPAIR_COMPONENT_PATCH_SEC;opts.deadline=deadline;
        if(acf_solve(&lr,f,&opts,st,NULL))goto done;
        f->contacts=NULL;if(AsmField_commit(f,&lr))goto done;
    }
    for(size_t i=0;i<n;i++){
        size_t c=chart[i];memcpy(dest[c],lr.charts[i].placed_uv,2*lr.charts[i].nv*sizeof(double));
        cand->charts[c].flags=lr.charts[i].flags;
    }
    for(size_t j=0;j<nr;j++)cand->rels[rel[j]].continuity=lr.rels[j].continuity;
    rc=0;
done:
    Arena_dispose(&a);return rc;
}

/* The finisher's joins. Only a root with a join seam to another root can
 * join (the others are `alone`); joining roots form clusters through their
 * join seams and required seams, which never meet, so each cluster
 * runs on its own on s->workers threads: the whole-field join without its
 * global queue, rebuilt over every seam of the box after each join (PHerc1447
 * 10^3 spent 717 s there, serially). Largest clusters first. */
typedef struct AhbCluster {size_t first,charts,rel_first,rels,faces;} AhbCluster;

static int ahb_cluster_order(const void *a,const void *b)
{
    const AhbCluster *x=a,*y=b;
    if(x->faces!=y->faces)return x->faces>y->faces?-1:1;
    return x->first<y->first?-1:x->first>y->first;
}

static int ahb_join_clusters(const AhbState *s,Arena_T arena,AsmRun *cand,const uint8_t *alone,double deadline,AhbFinish *out)
{
    const AsmRun *run=s->run;size_t nc=run->n_charts,nr=run->n_rels;int workers=s->workers>1?(int)s->workers:1;
    size_t *uf=ARENA_ALLOC(arena,(nc?nc:1)*sizeof *uf),*index=ARENA_ALLOC(arena,(nc?nc:1)*sizeof *index);
    uint8_t *joins=ARENA_CALLOC(arena,nc?nc:1,1);
    for(size_t c=0;c<nc;c++){uf[c]=c;index[c]=SIZE_MAX;joins[c]=(uint8_t)(s->owner[c]!=SIZE_MAX && !alone[c]);}
    for(size_t c=0;c<nc;c++)if(joins[c]){size_t a=apr_root(uf,c),b=apr_root(uf,s->node[s->owner[c]].head);uf[a>b?a:b]=a<b?a:b;}
    for(size_t i=0;i<nr;i++){
        const AsmRelation *r=run->rels+i;
        if(r->a<0 || r->b<0 || (size_t)r->a>=nc || (size_t)r->b>=nc || r->a==r->b || !joins[r->a] || !joins[r->b])continue;
        if(!ahb_join_seam(r) && !AsmField_relation_required(r))continue;
        size_t a=apr_root(uf,(size_t)r->a),b=apr_root(uf,(size_t)r->b);uf[a>b?a:b]=a<b?a:b;
    }
    size_t clusters=0,members=0,links=0;
    AhbCluster *cluster=ARENA_CALLOC(arena,nc?nc:1,sizeof *cluster);
    for(size_t c=0;c<nc;c++)if(joins[c]){
        size_t root=apr_root(uf,c);if(index[root]==SIZE_MAX)index[root]=clusters++;
        cluster[index[root]].charts++;cluster[index[root]].faces+=run->charts[c].nf;members++;
    }
    if(!clusters)return 0;
    size_t *label=ARENA_ALLOC(arena,nc*sizeof *label);
    for(size_t c=0;c<nc;c++)label[c]=joins[c]?index[apr_root(uf,c)]:SIZE_MAX;
    for(size_t i=0;i<nr;i++){
        const AsmRelation *r=run->rels+i;
        if(r->a<0 || r->b<0 || (size_t)r->a>=nc || (size_t)r->b>=nc || !joins[r->a] || !joins[r->b])continue;
        if(label[r->a]==label[r->b]){cluster[label[r->a]].rels++;links++;}
    }
    for(size_t k=0,at=0,rt=0;k<clusters;k++){
        cluster[k].first=at;at+=cluster[k].charts;cluster[k].rel_first=rt;rt+=cluster[k].rels;
        cluster[k].charts=cluster[k].rels=0;
    }
    size_t *chart=ARENA_ALLOC(arena,(members?members:1)*sizeof *chart),*rel=ARENA_ALLOC(arena,(links?links:1)*sizeof *rel);
    for(size_t c=0;c<nc;c++)if(joins[c]){AhbCluster *q=cluster+label[c];chart[q->first+q->charts++]=c;}
    for(size_t i=0;i<nr;i++){
        const AsmRelation *r=run->rels+i;
        if(r->a<0 || r->b<0 || (size_t)r->a>=nc || (size_t)r->b>=nc || !joins[r->a] || !joins[r->b] || label[r->a]!=label[r->b])continue;
        AhbCluster *q=cluster+label[r->a];rel[q->rel_first+q->rels++]=i;
    }
    double **dest=ARENA_CALLOC(arena,nc,sizeof *dest);
    for(size_t c=0;c<nc;c++)if(joins[c])dest[c]=ARENA_ALLOC(arena,2*(run->charts[c].nv?run->charts[c].nv:1)*sizeof(double));
    qsort(cluster,clusters,sizeof *cluster,ahb_cluster_order);
    AcfStats *st=ARENA_CALLOC(arena,clusters,sizeof *st);int *failed=ARENA_CALLOC(arena,clusters,sizeof *failed);
    int total=(int)clusters,k=0;
#pragma omp parallel for schedule(dynamic,1) num_threads(workers)
    for(k=0;k<total;k++){
        const AhbCluster *q=cluster+k;
        failed[k]=ahb_join_cluster(s,cand,chart+q->first,q->charts,rel+q->rel_first,q->rels,dest,deadline,st+k)!=0;
    }
    int bad=0;
    for(size_t j=0;j<clusters;j++){bad|=failed[j];out->join_attempts+=st[j].attempts;out->joins+=st[j].joined;}
    if(bad)return -1;
    for(size_t c=0;c<nc;c++)if(joins[c])cand->charts[c].placed_uv=dest[c];
    out->join_clusters=clusters;
    return 0;
}

/* The join phase's seams: every candidate (ahb_join_seam) between two roots
 * becomes required. With ASM_REPAIR_HIERARCHY_JOIN_DROPPED_SOLE a
 * legacy-dropped source seam (not contact, not cross-wrap) becomes a
 * candidate too when no other candidate links its two roots: per pair of
 * roots, the one with the most correspondences (then the lowest index). The
 * legacy global pose solve dropped these for contradicting it; as extra
 * obligations beside other candidates they blocked joins (PHerc0139 10^3 r52:
 * 1,017 pieces against 996), as a sole link they offer a join that nothing
 * else does. Returns the seams made required; *sole counts the dropped
 * ones. */
/* A layer-cut drop the certificate may take back: a source seam the layer cut
 * dropped (not a contact or cross-wrap veto, not a recorded tear). */
static int ahb_rejoinable_layer_cut(const AsmRelation *r)
{
    return (r->flags&ASM_REL_LAYER_CUT) && (r->flags&ASM_REL_DROPPED) && !(r->flags&(ASM_REL_CONTACT|ASM_REL_CROSSWRAP|ASM_REL_TORN)) &&
           (r->continuity&(ASM_CONT_SOURCE|ASM_CONT_CUT|ASM_CONT_VERIFIED));
}

/* A cross-wrap veto the certificate may take back: a source seam relate's
 * unimodality gate vetoed as a sheet switch (not a contact, not a recorded
 * tear). */
static int ahb_rejoinable_crosswrap(const AsmRelation *r)
{
    return (r->flags&ASM_REL_CROSSWRAP) && !(r->flags&(ASM_REL_CONTACT|ASM_REL_TORN)) &&
           (r->continuity&(ASM_CONT_SOURCE|ASM_CONT_CUT|ASM_CONT_VERIFIED));
}

/* (2026-11-04) A distortion veto the reduction holds (ASM_REPAIR_HIERARCHY_HOLD_DISTORTION_VETOES): relate rejected the
 * seam only by comparing two flattenings (unimodality: ASM_REL_CROSSWRAP; isometry or the bridge premium: ASM_REL_WEAK),
 * and in 3-D the two meshes continue each other: an ordered source run along both boundaries, the witnesses edge to edge
 * (median 3-D distance within the seam tolerance, median off-surface offset within the tangency gate). Returns 0 when it
 * is not this class, 1 for a unimodality veto, 2 for an isometry / premium veto; -1 when it is a distortion veto without
 * a 3-D source run, -2 when its witnesses lie apart in 3-D (both stay vetoed). */
static int ahb_distortion_veto_class(const AsmRelation *r)
{
    if(!(r->flags&(ASM_REL_CROSSWRAP|ASM_REL_WEAK)))return 0;
    if(r->flags&(ASM_REL_CONTACT|ASM_REL_TORN|ASM_REL_SHORT|ASM_REL_DROPPED|ASM_REL_LAYER_CUT))return 0;
    if(!(r->continuity&ASM_CONT_SOURCE) || r->corr_first<0 || r->corr_count<=0)return -1;
    if(!(r->mean_gap>=0.0 && r->mean_gap<=ASM_SEAM_TOLERANCE_VOX && fabs(r->normal_gap)<=ASM_TANGENCY_MAX_VOX))return -2;
    return (r->flags&ASM_REL_CROSSWRAP)?1:2;
}

typedef struct AhbHoldStats {size_t held,unimodality,isometry,no_source_run,apart_in_3d,already_required;} AhbHoldStats;

/* Make every holdable distortion veto of the run an obligation (ASM_CONT_REQUIRED). The caller re-indexes the state and
 * must have the stacked-layer certificate live with ejection: it is what judges the unions in 3-D. */
static size_t ahb_hold_distortion_vetoes(AsmRun *run,AhbHoldStats *st,uint8_t *held)
{
    AhbHoldStats z;memset(&z,0,sizeof z);
    for(size_t i=0;i<run->n_rels;i++){
        AsmRelation *r=run->rels+i;
        if(r->a<0 || r->b<0 || r->a==r->b || (size_t)r->a>=run->n_charts || (size_t)r->b>=run->n_charts)continue;
        int kind=ahb_distortion_veto_class(r);
        if(!kind)continue;
        if(AsmField_relation_required(r)){z.already_required++;continue;}
        if(kind==-1){z.no_source_run++;continue;}
        if(kind==-2){z.apart_in_3d++;continue;}
        r->continuity|=ASM_CONT_REQUIRED;
        if(!AsmField_relation_required(r))continue;
        z.held++;if(kind==1)z.unimodality++;else z.isometry++;
        if(held)held[i]=1;   /* (2026-11-05) ASM_REPAIR_HIERARCHY_HELD_NO_EJECT */
    }
    if(st)*st=z;
    return z.held;
}

static int ahb_hold_distortion_setting(void)
{
    const char *e=getenv("VES_ASSEMBLY_HOLD_DISTORTION_VETOES");
    return e && *e?strtol(e,NULL,10)!=0:ASM_REPAIR_HIERARCHY_HOLD_DISTORTION_VETOES;
}

/* The start of a reduction: hold the distortion vetoes when the setting asks and the certificate can judge them. Prints
 * one line (the case's log) unless quiet. Returns the seams held; re-indexes the state when it held any. */
static size_t ahb_hold_distortion_start(AhbState *state,AsmRun *run,int quiet,AhbHoldStats *out)
{
    AhbHoldStats st;memset(&st,0,sizeof st);
    int hold=ahb_hold_distortion_setting();
    if(hold && state->winding && ASM_WINDING_EJECT){
        if(state->held_no_eject){state->held_n=run->n_rels;state->held_rel=ARENA_CALLOC(state->arena,run->n_rels?run->n_rels:1,1);}
        ahb_hold_distortion_vetoes(run,&st,state->held_rel);
        if(st.held)ahb_index(state);
        if(!quiet)fprintf(stderr,"[bottom up] distortion vetoes held: %zu seams relate rejected only by comparing two flattenings "
            "(%zu unimodality, %zu isometry or bridge premium) are obligations from the start; the stacked-layer certificate "
            "judges their unions in 3-D. Still vetoed: %zu without a 3-D source run, %zu with witnesses apart in 3-D%s\n",
            st.held,st.unimodality,st.isometry,st.no_source_run,st.apart_in_3d,
            hold!=ASM_REPAIR_HIERARCHY_HOLD_DISTORTION_VETOES?" (VES_ASSEMBLY_HOLD_DISTORTION_VETOES)":"");
    }else if(!quiet && hold)fprintf(stderr,"[bottom up] distortion vetoes stay vetoed: holding them needs the stacked-layer "
        "certificate with ejection (stage2_layer_hits.csv beside the input)\n");
    else if(!quiet)fprintf(stderr,"[bottom up] distortion vetoes stay vetoed (VES_ASSEMBLY_HOLD_DISTORTION_VETOES=0)\n");
    if(out)*out=st;
    return st.held;
}

/* A legacy inter-chart break may have been caused by an unattainable metric
 * budget. Retry its source evidence under the complete union certificate;
 * original mesh cuts and material-contact vetoes are not this recovery class. */
static int ahb_rejoinable_torn_source(const AsmRelation *r)
{
    return (r->flags&ASM_REL_TORN) && !(r->flags&ASM_REL_CONTACT) && r->corr_count>0 &&
           (r->continuity&(ASM_CONT_SOURCE|ASM_CONT_VERIFIED)) &&
           !(r->continuity&(ASM_CONT_CUT|ASM_CONT_INTRACHART_CUT));
}

#include "asm_repair_source_disposition.inc"

/* Soft seams as obligations from the start of the reduction: the layer cut's
 * drops (layer_cut, ASM_REPAIR_HIERARCHY_LAYER_CUT_REJOIN_START) and relate's
 * cross-wrap vetoes (crosswrap, ASM_REPAIR_HIERARCHY_CROSSWRAP_REJOIN_START).
 * Every union that holds one must close it, and the stacked-layer certificate
 * judges the union. Returns the layer-cut drops made required; *crosswrap_n
 * (nullable) the cross-wrap vetoes. */
static size_t ahb_rejoin_start(AsmRun *run,int layer_cut,int crosswrap,size_t *crosswrap_n)
{
    size_t n=0,x=0;
    for(size_t i=0;i<run->n_rels;i++){
        AsmRelation *r=run->rels+i;
        if(r->a<0 || r->b<0 || r->a==r->b || (size_t)r->a>=run->n_charts || (size_t)r->b>=run->n_charts)continue;
        if(AsmField_relation_required(r))continue;
        int lc=layer_cut && ahb_rejoinable_layer_cut(r),cw=!lc && crosswrap && ahb_rejoinable_crosswrap(r);
        if(!lc && !cw)continue;
        r->continuity|=ASM_CONT_REQUIRED;
        if(AsmField_relation_required(r)){if(lc)n++;else x++;}
    }
    if(crosswrap_n)*crosswrap_n=x;
    return n;
}

enum { AHB_REJOIN_LAYER_CUT=1,AHB_REJOIN_CROSSWRAP=2,AHB_REJOIN_TORN=4 };

static size_t ahb_join_mark(AsmRun *run,const size_t *owner,Arena_T scratch,size_t *sole,uint8_t *flag,size_t *withheld,
                            int rejoin_source)
{
    size_t nc=run->n_charts,nr=run->n_rels,marked=0,pairs=0,dropped=0;*sole=0;
    if(withheld)*withheld=0;
    Arena_Mark mark=Arena_save(scratch);
    AhbPair *linked=ARENA_ALLOC(scratch,(nr?nr:1)*sizeof *linked),*drop=ARENA_ALLOC(scratch,(nr?nr:1)*sizeof *drop);
    for(size_t i=0;i<nr;i++){
        AsmRelation *r=run->rels+i;
        if(r->a<0 || r->b<0 || r->a==r->b || (size_t)r->a>=nc || (size_t)r->b>=nc)continue;
        /* with the stacked-layer certificate live, the layer cut's own drops are join seams again: the certificate
         * judges their evidence (relate layer pairs at zero winding) on the actual union and ejects what fuses */
        int lc=(rejoin_source&AHB_REJOIN_LAYER_CUT) && ahb_rejoinable_layer_cut(r);
        int cw=(rejoin_source&AHB_REJOIN_CROSSWRAP) && ahb_rejoinable_crosswrap(r);
        int torn=(rejoin_source&AHB_REJOIN_TORN) && flag && ahb_rejoinable_torn_source(r);
        if((r->flags&ASM_REL_TORN) && !torn)continue;
        if(!(ahb_join_seam(r) || lc || cw || torn) || AsmField_relation_required(r))continue;
        size_t a=owner[r->a],b=owner[r->b];
        if(a==SIZE_MAX || b==SIZE_MAX || a==b)continue;
        uint8_t proposal=AHB_JOIN_PROPOSED;
        if(torn){
            proposal|=AHB_JOIN_TORN;
            if(r->continuity&ASM_CONT_REQUIRED)proposal|=AHB_JOIN_ORIGINAL_REQUIRED;
            r->flags&=~(uint32_t)ASM_REL_TORN;
        }
        r->continuity|=ASM_CONT_REQUIRED;marked+=AsmField_relation_required(r)!=0;if(flag)flag[i]=proposal;
        memset(linked+pairs,0,sizeof *linked);linked[pairs].a=a<b?a:b;linked[pairs].b=a<b?b:a;pairs++;
    }
    if(ASM_REPAIR_HIERARCHY_JOIN_DROPPED_SOLE && !ASM_REPAIR_HIERARCHY_JOIN_DROPPED){
        qsort(linked,pairs,sizeof *linked,ahb_pair_key);
        for(size_t i=0;i<nr;i++){
            const AsmRelation *r=run->rels+i;
            if(r->a<0 || r->b<0 || r->a==r->b || (size_t)r->a>=nc || (size_t)r->b>=nc)continue;
            if(!(r->flags&ASM_REL_DROPPED) || (r->flags&(ASM_REL_CONTACT|ASM_REL_CROSSWRAP|ASM_REL_TORN)) ||
               !(r->continuity&(ASM_CONT_SOURCE|ASM_CONT_CUT|ASM_CONT_VERIFIED)) || AsmField_relation_required(r))continue;
            size_t a=owner[r->a],b=owner[r->b];
            if(a==SIZE_MAX || b==SIZE_MAX || a==b)continue;
            AhbPair key;memset(&key,0,sizeof key);key.a=a<b?a:b;key.b=a<b?b:a;
            if(bsearch(&key,linked,pairs,sizeof *linked,ahb_pair_key))continue;
            /* the layer cut's own drops (fused-wrap bridges) never return as sole links */
            if(ASM_REPAIR_HIERARCHY_LAYER_CUT_GUARD && (r->flags&ASM_REL_LAYER_CUT)){if(withheld)(*withheld)++;continue;}
            key.relation=i;key.mass=-(double)r->corr_count;drop[dropped++]=key;
        }
        qsort(drop,dropped,sizeof *drop,ahb_pair_sole);
        for(size_t k=0;k<dropped;k++){
            if(k && drop[k].a==drop[k-1].a && drop[k].b==drop[k-1].b)continue;
            AsmRelation *r=run->rels+drop[k].relation;r->continuity|=ASM_CONT_REQUIRED;
            if(AsmField_relation_required(r)){marked++;(*sole)++;if(flag)flag[drop[k].relation]=1;}
        }
    }
    Arena_restore(scratch,mark);return marked;
}

/* THE JOIN PHASE. After the reduction over required seams, roots are joined
 * along the optional source seams the component frontier would try
 * (ahb_join_seam) by the same pairwise reduction: every such seam between two
 * roots becomes required, so a merge must make all of a pair's seams pass,
 * and nothing is ejected, so a join never costs material. A field holds one
 * pair's local band, where the cluster finisher put a whole cluster of roots
 * in one field: at PHerc0139 21^3 one cluster held 579M faces and overflowed
 * (2026-09-27). Selection then judges regions by the relations as they were
 * before this phase. Returns the seams made required. */
static size_t ahb_join_proposals(AhbState *s,size_t *sole,int recovery,int layer)
{
    Arena_T scratch=Arena_new_sized((size_t)1<<20);
    recovery=recovery && s->winding && ASM_WINDING_EJECT;
    layer=(layer || recovery) && s->winding && ASM_WINDING_EJECT;
    ahb_release_join_proposals(s,s->run);
    /* With ASM_REPAIR_HIERARCHY_JOIN_RELEASE the seams made required here
     * are the join phase's own: failing, they are released, not conflicts. */
    if(ASM_REPAIR_HIERARCHY_JOIN_RELEASE || recovery || s->preserve_roots)s->join_marked=ARENA_CALLOC(s->arena,s->run->n_rels?s->run->n_rels:1,1);
    size_t marked=ahb_join_mark(s->run,s->owner,scratch,sole,s->join_marked,&s->layer_cut_withheld,
                                (layer?AHB_REJOIN_LAYER_CUT:0)|(recovery?AHB_REJOIN_CROSSWRAP:0)|
                                (recovery && s->preserve_roots?AHB_REJOIN_TORN:0));
    /* These are still soft proposals until a union certifies them. Only the
     * recovery proposals gain release semantics; original required seams and
     * the normal join policy retain their existing contract. */
    if(recovery && !ASM_REPAIR_HIERARCHY_JOIN_RELEASE && !s->preserve_roots)for(size_t i=0;i<s->run->n_rels;i++)
        s->join_marked[i]=(uint8_t)(s->join_marked[i] &&
            (ahb_rejoinable_layer_cut(s->run->rels+i) || ahb_rejoinable_crosswrap(s->run->rels+i)));
    if(recovery){
        size_t torn=0;for(size_t i=0;i<s->run->n_rels;i++)torn+=!!(s->join_marked[i]&AHB_JOIN_TORN);
        fprintf(stderr,"[bottom up] pre-growth source recovery: cross-root soft source proposals under the complete layer certificate; "
            "%zu recorded source tears retried; failed proposals retain their prior status\n",torn);
    }
    Arena_dispose(&scratch);
    return marked;
}

static size_t ahb_join_prepare(AhbState *s,size_t *sole)
{
    size_t marked=ahb_join_proposals(s,sole,ahb_env_switch("VES_ASSEMBLY_SOURCE_REJOIN",0),
        ahb_env_switch("VES_ASSEMBLY_LAYER_CUT_REJOIN",ASM_REPAIR_HIERARCHY_LAYER_CUT_REJOIN));
    /* A new reduction over new seams starts at the base allowance, with the
     * stall rule: phase 1's escalation (16x, no stall rule) let one stacked
     * join run its clearance for 322 s at 1.78M contact pairs (PHerc0139
     * 4x5x5, 2026-09-27). Phase 1 converged without escalating (joins chain:
     * on PHerc0139 10^3 the escalation rounds took the last 600 s of phase 1
     * for 5 merges and left the join phase one 155 s round); once the joins
     * converge, both phases' budget-limited refusals escalate together. */
    s->no_eject=1;s->budget_level=0;s->no_escalate=0;ahb_index(s);
    /* (2026-11-02, flex6/flex7) VESUVIUS_BU_NO_ESCALATE skips only the escalation round (the join phase still runs to
     * convergence: no_escalate would arm phase 1's handover rule); VESUVIUS_BU_JOIN_EJECT sets the join phase's ejection limit. */
    s->skip_escalation=ahb_no_escalate_value(getenv("VESUVIUS_BU_NO_ESCALATE"));
    ahb_join_eject_fraction=ahb_join_eject_value(getenv("VESUVIUS_BU_JOIN_EJECT"));
    if(s->preserve_roots)ahb_join_eject_fraction=0;
    if(s->skip_escalation)fprintf(stderr,"[bottom up] join phase: no escalation round (VESUVIUS_BU_NO_ESCALATE): it converges at the base "
        "allowance; its budget-limited refusals stay refused\n");
    fprintf(stderr,"[bottom up] join phase: an ejection may remove at most %.3f of the smaller child's area%s\n",ahb_join_eject_fraction,
        ahb_join_eject_fraction!=ASM_REPAIR_HIERARCHY_JOIN_EJECT_FRACTION?" (VESUVIUS_BU_JOIN_EJECT)":"");
    return marked;
}

/* ---- seam re-closure before selection (2026-10-12) ------------------------------------------------------------
 * A required seam between two charts of one root fails at selection when corrections of the root's later merges
 * moved its charts after the merge that certified it: a tear between two pieces of the root, or, inside one piece,
 * a conflict the cover settles by removing a chart (82% of the PHerc1218 10^3 tears lay inside one root). Each root
 * with such a seam is copied into a private run (its registered charts and the relations between them) and
 * re-closed by one rigid motion per chart (AsmReclose_solve). The root's own selection on the private run
 * (ahb_select_measured, one frame) judges the motion before and after: it is kept only when the root has no more
 * tears, no less kept area and no smaller sum of piece area^2, one of them strictly better, and its material
 * contacts do not grow. Roots are independent (own arena, own charts), so the outcome does not depend on the
 * worker count; only the pass deadline (ASM_REPAIR_HIERARCHY_RECLOSE_SEC, largest roots first) can leave roots
 * out. The global selection then measures every seam again as usual. */
static int ahb_reclose_enabled(void)
{
    const char *e=getenv("VES_ASSEMBLY_RECLOSE");
    if(e && *e)return strtol(e,NULL,10)!=0;
    return ASM_REPAIR_HIERARCHY_RECLOSE;
}

typedef struct AhbRecloseScore {size_t tears,pieces,kept_charts;double kept_area,area2;} AhbRecloseScore;

typedef struct AhbRecloseRoot {
    size_t node,charts,rels,faces,seams,failing_before,failing_after,iterations,contacts_before,contacts_after,seam_records;
    AhbRecloseScore before,after;
    double max_move,seconds;
    const char *outcome;   /* accepted, no_gain, not_better, contacts, failed, deadline */
} AhbRecloseRoot;

/* A required two-chart seam of a re-closed root that fails at the root's coordinates or at the proposal (the
 * reclose_seams.csv ledger: how far loop-closure drift has taken the seams that selection tears). */
typedef struct AhbRecloseSeam {size_t relation,a,b;int complete;AsmSeamMeasure before,after;} AhbRecloseSeam;

typedef struct AhbRecloseOrder {size_t faces,slot;} AhbRecloseOrder;

static int ahb_reclose_order(const void *x,const void *y)
{
    const AhbRecloseOrder *a=x,*b=y;
    if(a->faces!=b->faces)return a->faces>b->faces?-1:1;
    return a->slot<b->slot?-1:a->slot>b->slot;
}

/* The root that owns both registered charts of r, or SIZE_MAX. */
static size_t ahb_reclose_internal(const AhbState *s,const AsmRun *cand,const AsmRelation *r)
{
    size_t nc=cand->n_charts;
    if(r->a<0 || r->b<0 || (size_t)r->a>=nc || (size_t)r->b>=nc)return SIZE_MAX;
    size_t o=s->owner[r->a];
    if(o==SIZE_MAX || s->owner[r->b]!=o || !AsmChart_registered(cand->charts+r->a) || !AsmChart_registered(cand->charts+r->b))return SIZE_MAX;
    return o;
}

/* The root's own selection at uv: ahb_select_measured on a copy of the private run (one frame), its tears, kept
 * charts and area, and its pieces (components of the kept charts' passing required seams) with their area^2. */
static int ahb_reclose_score(Arena_T a,const AsmRun *lr,const AsmRelation *lbase,const AsmField *f,const double *uv,
                             double minimum,const uint8_t *mirror,const uint8_t *protect,AhbRecloseScore *out)
{
    memset(out,0,sizeof *out);
    Arena_Mark mark=Arena_save(a);int rc=-1;
    size_t nc=lr->n_charts,nr=lr->n_rels;
    AsmRun c=*lr;
    c.charts=ARENA_ALLOC(a,(nc?nc:1)*sizeof *c.charts);memcpy(c.charts,lr->charts,nc*sizeof *c.charts);
    c.rels=ARENA_ALLOC(a,(nr?nr:1)*sizeof *c.rels);if(nr)memcpy(c.rels,lr->rels,nr*sizeof *c.rels);
    AsmSeamMeasure *m=ARENA_CALLOC(a,nr?nr:1,sizeof *m);
    for(size_t s=0;s<f->n_seams;s++)AsmField_seam(f,s,uv,m+f->seams[s].relation);
    uint8_t *reflection=ARENA_CALLOC(a,nc?nc:1,1);
    size_t *parent=ARENA_ALLOC(a,(nc?nc:1)*sizeof *parent);double *sum=ARENA_CALLOC(a,nc?nc:1,sizeof *sum);
    AhbFinish fo;memset(&fo,0,sizeof fo);
    if(ahb_select_measured(a,&c,lbase,minimum,mirror,protect,NULL,ASM_REPAIR_HIERARCHY_TEARS,m,NULL,NULL,reflection,&fo))goto done;
    for(size_t k=0;k<nc;k++)parent[k]=k;
    for(size_t j=0;j<nr;j++){
        const AsmRelation *r=c.rels+j;size_t x=(size_t)r->a,y=(size_t)r->b;
        if(x==y || !m[j].pass || !AsmField_relation_required(r) || !AsmChart_registered(c.charts+x) || !AsmChart_registered(c.charts+y))continue;
        x=apr_root(parent,x);y=apr_root(parent,y);if(x!=y)parent[x>y?x:y]=x<y?x:y;
    }
    for(size_t k=0;k<nc;k++)if(AsmChart_registered(c.charts+k))sum[apr_root(parent,k)]+=c.charts[k].area3d;
    for(size_t k=0;k<nc;k++)if(AsmChart_registered(c.charts+k) && apr_root(parent,k)==k){out->pieces++;out->area2+=sum[k]*sum[k];}
    out->tears=fo.torn_seams;out->kept_charts=fo.kept_charts;out->kept_area=fo.kept_area;rc=0;
done:
    Arena_restore(a,mark);return rc;
}

/* One root's re-closure on a private run of its charts (chart[0..n), run ids ascending) and the relations between
 * them (rel[0..nr), run order). An accepted motion is written into the finish's own coordinate buffers (cand);
 * seam_out (capacity nr) receives the root's failing seams. */
static void ahb_reclose_root(const AhbState *s,AsmRun *cand,const AsmRelation *base,double minimum,
                             const size_t *chart,size_t n,const size_t *rel,size_t nr,AhbRecloseSeam *seam_out,AhbRecloseRoot *out)
{
    double started=ves_clock_sec();
    Arena_T a=Arena_new_sized((size_t)1<<24);
    out->outcome="failed";out->charts=n;out->rels=nr;
    AsmRun lr;memset(&lr,0,sizeof lr);lr.arena=a;lr.continuity_ready=1;lr.corr=cand->corr;lr.n_corr=lr.cap_corr=cand->n_corr;
    lr.charts=ARENA_ALLOC(a,(n?n:1)*sizeof *lr.charts);lr.n_charts=lr.cap_charts=n;
    lr.rels=ARENA_ALLOC(a,(nr?nr:1)*sizeof *lr.rels);lr.n_rels=lr.cap_rels=nr;
    AsmRelation *lbase=ARENA_ALLOC(a,(nr?nr:1)*sizeof *lbase);
    uint8_t *mirror=ARENA_CALLOC(a,n?n:1,1),*protect=s->incumbent?ARENA_CALLOC(a,n?n:1,1):NULL;
    for(size_t i=0;i<n;i++){
        AsmChart *ch=lr.charts+i;*ch=cand->charts[chart[i]];ch->id=(int32_t)i;
        if(s->input_mirror)mirror[i]=s->input_mirror[chart[i]];
        if(protect)protect[i]=s->incumbent[chart[i]];
    }
    for(size_t j=0;j<nr;j++){
        AsmRelation r=cand->rels[rel[j]],q=base[rel[j]];
        r.a=q.a=(int32_t)ahb_find_sorted(chart,n,(size_t)r.a);r.b=q.b=(int32_t)ahb_find_sorted(chart,n,(size_t)r.b);
        lr.rels[j]=r;lbase[j]=q;
    }
    AsmField *f=AsmField_new_local(a,&lr,NULL,NULL);
    double *uv=f?ARENA_ALLOC(a,2*(f->nv?f->nv:1)*sizeof *uv):NULL;
    AsmRecloseStats st;memset(&st,0,sizeof st);
    if(!f || AsmReclose_solve(a,f,uv,&st))goto done;
    out->seams=st.seams;out->failing_before=st.failing_before;out->failing_after=st.failing_after;
    out->iterations=st.iterations;out->max_move=st.max_move;
    for(size_t k=0;k<f->n_seams;k++){
        const AsmFieldSeam *fs=f->seams+k;
        if(!fs->required || fs->a==fs->b || fs->relation>=nr || fs->a<0 || fs->b<0)continue;
        AsmSeamMeasure m0,m1;AsmField_seam(f,k,f->uv,&m0);AsmField_seam(f,k,uv,&m1);
        if(m0.pass && m1.pass)continue;
        AhbRecloseSeam *q=seam_out+out->seam_records++;
        q->relation=rel[fs->relation];q->a=chart[fs->a];q->b=chart[fs->b];q->complete=fs->complete;q->before=m0;q->after=m1;
    }
    if(st.failing_after>=st.failing_before){out->outcome="no_gain";goto done;}
    if(ahb_reclose_score(a,&lr,lbase,f,f->uv,minimum,mirror,protect,&out->before) ||
       ahb_reclose_score(a,&lr,lbase,f,uv,minimum,mirror,protect,&out->after))goto done;
    {
        const AhbRecloseScore *b0=&out->before,*b1=&out->after;
        int worse=b1->tears>b0->tears || b1->kept_area<b0->kept_area*(1-1e-12) || b1->area2<b0->area2*(1-1e-12);
        int better=b1->tears<b0->tears || b1->kept_area>b0->kept_area*(1+1e-9) || b1->area2>b0->area2*(1+1e-9);
        if(worse || !better){out->outcome="not_better";goto done;}
    }
    {
        AsmContactStats c0,c1;
        if(AsmReclose_contacts(f,uv,&c0,&c1)){out->outcome="contacts";goto done;}
        out->contacts_before=c0.pairs;out->contacts_after=c1.pairs;
        if(c1.pairs>c0.pairs || c1.area>c0.area*(1+1e-9)+1e-9){out->outcome="contacts";goto done;}
    }
    for(size_t i=0;i<n;i++){
        size_t off=f->vertex_offset[i];AsmChart *ch=cand->charts+chart[i];
        if(off==SIZE_MAX || !ch->placed_uv)continue;
        memcpy(ch->placed_uv,uv+2*off,2*ch->nv*sizeof *uv);
    }
    out->outcome="accepted";
done:
    Arena_dispose(&a);out->seconds=ves_clock_sec()-started;
}

/* The pass over every root with a failing internal required seam; the ledger is <dir>/reclose_roots.csv. Returns
 * -1 only when the seams could not be measured, before anything moved. */
static int ahb_reclose(const AhbState *s,AsmRun *cand,const AsmRelation *base,double minimum,const char *dir,AhbRecloseTotals *tot)
{
    double started=ves_clock_sec(),deadline=started+ASM_REPAIR_HIERARCHY_RECLOSE_SEC;
    size_t nc=cand->n_charts,nr=cand->n_rels,nodes=s->nodes,roots=0;int rc=-1;
    memset(tot,0,sizeof *tot);tot->enabled=1;
    Arena_T a=Arena_new();
    AsmSeamMeasure *m=ARENA_ALLOC(a,(nr?nr:1)*sizeof *m);
    if(AsmField_measure_source_seams(cand,m))goto done;
    double measured=ves_clock_sec()-started;
    /* slots in the order of each root's first failing internal seam */
    size_t *slot=ARENA_ALLOC(a,(nodes?nodes:1)*sizeof *slot);
    for(size_t k=0;k<nodes;k++)slot[k]=SIZE_MAX;
    for(size_t i=0;i<nr;i++){
        const AsmRelation *r=cand->rels+i;size_t o=ahb_reclose_internal(s,cand,r);
        if(o==SIZE_MAX || r->a==r->b || m[i].pass || !AsmField_relation_required(r) || slot[o]!=SIZE_MAX)continue;
        slot[o]=roots++;
    }
    tot->roots=roots;
    AhbRecloseRoot *res=ARENA_CALLOC(a,roots?roots:1,sizeof *res);
    size_t *rfirst=NULL;AhbRecloseSeam *srec=NULL;
    if(roots){
        size_t *cfirst=ARENA_CALLOC(a,roots+1,sizeof *cfirst);rfirst=ARENA_CALLOC(a,roots+1,sizeof *rfirst);
        for(size_t c=0;c<nc;c++){size_t o=s->owner[c];if(o!=SIZE_MAX && slot[o]!=SIZE_MAX && AsmChart_registered(cand->charts+c))cfirst[slot[o]+1]++;}
        for(size_t i=0;i<nr;i++){size_t o=ahb_reclose_internal(s,cand,cand->rels+i);if(o!=SIZE_MAX && slot[o]!=SIZE_MAX)rfirst[slot[o]+1]++;}
        for(size_t k=0;k<roots;k++){cfirst[k+1]+=cfirst[k];rfirst[k+1]+=rfirst[k];}
        size_t *cidx=ARENA_ALLOC(a,(cfirst[roots]?cfirst[roots]:1)*sizeof *cidx),*ridx=ARENA_ALLOC(a,(rfirst[roots]?rfirst[roots]:1)*sizeof *ridx);
        size_t *cfill=ARENA_CALLOC(a,roots,sizeof *cfill),*rfill=ARENA_CALLOC(a,roots,sizeof *rfill);
        srec=ARENA_ALLOC(a,(rfirst[roots]?rfirst[roots]:1)*sizeof *srec);   /* each root's seams in its own range */
        for(size_t c=0;c<nc;c++){
            size_t o=s->owner[c];
            if(o!=SIZE_MAX && slot[o]!=SIZE_MAX && AsmChart_registered(cand->charts+c)){size_t k=slot[o];cidx[cfirst[k]+cfill[k]++]=c;}
        }
        for(size_t i=0;i<nr;i++){
            size_t o=ahb_reclose_internal(s,cand,cand->rels+i);
            if(o!=SIZE_MAX && slot[o]!=SIZE_MAX){size_t k=slot[o];ridx[rfirst[k]+rfill[k]++]=i;}
        }
        AhbRecloseOrder *order=ARENA_ALLOC(a,roots*sizeof *order);
        for(size_t k=0;k<roots;k++){
            size_t faces=0;for(size_t t=cfirst[k];t<cfirst[k+1];t++)faces+=cand->charts[cidx[t]].nf;
            res[k].faces=faces;order[k].faces=faces;order[k].slot=k;
        }
        for(size_t o=0;o<nodes;o++)if(slot[o]!=SIZE_MAX)res[slot[o]].node=o;
        qsort(order,roots,sizeof *order,ahb_reclose_order);
        /* the largest roots one at a time, every worker inside their fields; then the rest, one root per worker */
        size_t big=0;while(big<roots && order[big].faces>=(size_t)ASM_REPAIR_HIERARCHY_RECLOSE_SERIAL_FACES)big++;
        for(size_t t=0;t<big;t++){
            size_t k=order[t].slot;
            if(ves_clock_sec()>=deadline){res[k].outcome="deadline";continue;}
            ahb_reclose_root(s,cand,base,minimum,cidx+cfirst[k],cfirst[k+1]-cfirst[k],ridx+rfirst[k],rfirst[k+1]-rfirst[k],
                             srec+rfirst[k],res+k);
        }
        int rest=(int)(roots-big),ti=0,workers=(int)(s->workers>0?s->workers:1);
#pragma omp parallel for schedule(dynamic,1) num_threads(workers)
        for(ti=0;ti<rest;ti++){
            size_t k=order[big+(size_t)ti].slot;
            if(ves_clock_sec()>=deadline){res[k].outcome="deadline";continue;}
            ahb_reclose_root(s,cand,base,minimum,cidx+cfirst[k],cfirst[k+1]-cfirst[k],ridx+rfirst[k],rfirst[k+1]-rfirst[k],
                             srec+rfirst[k],res+k);
        }
    }
    for(size_t k=0;k<roots;k++){
        const AhbRecloseRoot *q=res+k;const char *o=q->outcome?q->outcome:"failed";
        if(!strcmp(o,"deadline")){tot->deadline++;continue;}
        tot->solved++;
        if(!strcmp(o,"accepted")){
            tot->accepted++;tot->tears_before+=q->before.tears;tot->tears_after+=q->after.tears;
            tot->kept_area_before+=q->before.kept_area;tot->kept_area_after+=q->after.kept_area;
        }
        else if(!strcmp(o,"no_gain"))tot->no_gain++;
        else if(!strcmp(o,"not_better"))tot->not_better++;
        else if(!strcmp(o,"contacts"))tot->contacts++;
        else tot->failed++;
    }
    {
        char path[2048];snprintf(path,sizeof path,"%s/reclose_roots.csv",dir);
        FILE *fp=fopen(path,"wb");
        if(fp){
            fprintf(fp,"node,charts,relations,faces,seams,failing_before,failing_after,rounds,tears_before,tears_after,pieces_before,pieces_after,"
                "kept_area_before,kept_area_after,area2_before,area2_after,contacts_before,contacts_after,max_move,seconds,outcome\n");
            for(size_t k=0;k<roots;k++){
                const AhbRecloseRoot *q=res+k;
                fprintf(fp,"%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%.17g,%.17g,%.17g,%.17g,%zu,%zu,%.17g,%.17g,%s\n",
                    q->node,q->charts,q->rels,q->faces,q->seams,q->failing_before,q->failing_after,q->iterations,
                    q->before.tears,q->after.tears,q->before.pieces,q->after.pieces,q->before.kept_area,q->after.kept_area,
                    q->before.area2,q->after.area2,q->contacts_before,q->contacts_after,q->max_move,q->seconds,q->outcome?q->outcome:"failed");
            }
            if(fclose(fp))fprintf(stderr,"[bottom up] seam re-closure: could not write %s\n",path);
        }
        snprintf(path,sizeof path,"%s/reclose_seams.csv",dir);
        fp=srec?fopen(path,"wb"):NULL;
        if(fp){
            fprintf(fp,"node,relation,a,b,complete,mass,observations,invalid,rms_before,support_before,pass_before,"
                "rms_after,support_after,pass_after,root_outcome\n");
            for(size_t k=0;k<roots;k++)for(size_t t=0;t<res[k].seam_records;t++){
                const AhbRecloseSeam *q=srec+rfirst[k]+t;
                double m=q->before.mass>0?q->before.mass:1;
                fprintf(fp,"%zu,%zu,%zu,%zu,%d,%.17g,%zu,%zu,%.17g,%.17g,%d,%.17g,%.17g,%d,%s\n",res[k].node,q->relation,q->a,q->b,
                    q->complete,q->before.mass,q->before.observations,q->before.invalid,q->before.rms,q->before.support/m,q->before.pass,
                    q->after.rms,q->after.support/(q->after.mass>0?q->after.mass:1),q->after.pass,res[k].outcome?res[k].outcome:"failed");
            }
            if(fclose(fp))fprintf(stderr,"[bottom up] seam re-closure: could not write %s\n",path);
        }
    }
    tot->seconds=ves_clock_sec()-started;
    fprintf(stderr,"[bottom up] seam re-closure: %zu roots with a failing internal required seam (seams measured in %.1f s); %zu accepted, "
        "%zu without a seam gain, %zu not better by their selection, %zu refused for contacts, %zu failed, %zu past the deadline; "
        "accepted roots' tears %zu -> %zu, kept area %.0f -> %.0f vox^2; %.1f s\n",
        roots,measured,tot->accepted,tot->no_gain,tot->not_better,tot->contacts,tot->failed,tot->deadline,
        tot->tears_before,tot->tears_after,tot->kept_area_before,tot->kept_area_after,tot->seconds);
    rc=0;
done:
    Arena_dispose(&a);return rc;
}

static int ahb_finish(const AhbState *s,const char *dir,double join_deadline,const AsmRelation *base,int cluster_joins,
                      double minimum,int checkpoint_only,AhbFinish *out)
{
    const AsmRun *run=s->run;size_t nc=run->n_charts;char path[2048];int rc=-1;
    Arena_T arena=Arena_new();memset(out,0,sizeof *out);
    AsmRun cand=*run;cand.arena=arena;cand.repair_resume=NULL;cand.repair_resume_size=0;
    cand.charts=ARENA_ALLOC(arena,nc*sizeof *cand.charts);memcpy(cand.charts,run->charts,nc*sizeof *cand.charts);
    cand.rels=ARENA_ALLOC(arena,(run->n_rels?run->n_rels:1)*sizeof *cand.rels);
    if(run->n_rels)memcpy(cand.rels,run->rels,run->n_rels*sizeof *cand.rels);
    ahb_release_join_proposals(s,&cand);
    /* Only a root with a candidate join seam (ahb_join_seam) to another root
     * can join, across required-source regions too: the component frontier
     * joins along optional source seams and makes them required. Every other
     * root stays out of the join fields, in its own certified coordinates,
     * until selection. (Leaving out single-root regions cost PHerc1447 10^3
     * about 700 joins, 2026-09-26.) */
    uint8_t *joining=ARENA_CALLOC(arena,s->nodes?s->nodes:1,1),*alone=ARENA_CALLOC(arena,nc?nc:1,1);
    for(size_t n=0;n<s->nodes;n++)out->roots+=(size_t)ahb_active(s,n);
    for(size_t i=0;i<run->n_rels;i++){
        const AsmRelation *r=run->rels+i;
        if(!ahb_join_seam(r) || r->a<0 || r->b<0 || (size_t)r->a>=nc || (size_t)r->b>=nc)continue;
        size_t a=s->owner[r->a],b=s->owner[r->b];
        if(a==SIZE_MAX || b==SIZE_MAX || a==b)continue;
        joining[a]=joining[b]=1;
    }
    for(size_t c=0;c<nc;c++){
        if(s->owner[c]==SIZE_MAX){ahb_unregister(cand.charts+c);continue;}
        out->registered++;
        if(!cluster_joins || !joining[s->owner[c]]){alone[c]=1;ahb_unregister(cand.charts+c);}
    }
    double join_started=ves_clock_sec();
    if(cluster_joins && join_started<join_deadline && ahb_join_clusters(s,arena,&cand,alone,join_deadline,out))goto done;
    out->join_seconds=ves_clock_sec()-join_started;
    double finalize_started=ves_clock_sec();
    /* Every kept chart gets coordinates of its own: selection and packing
     * change them in place, and the hierarchy state keeps its own. */
    for(size_t c=0;c<nc;c++)if(s->owner[c]!=SIZE_MAX && (alone[c] || cand.charts[c].placed_uv==run->charts[c].placed_uv)){
        cand.charts[c]=run->charts[c];
        double *uv=ARENA_ALLOC(arena,2*(run->charts[c].nv?run->charts[c].nv:1)*sizeof *uv);
        memcpy(uv,run->charts[c].placed_uv,2*run->charts[c].nv*sizeof *uv);cand.charts[c].placed_uv=uv;
    }
    /* An ejected chart keeps its parent's coordinates and still lies on the
     * chart it was ejected for; judged by geometry alone, its seams to its
     * former parent pass and selection fused both roots back into one piece
     * (PHerc0139 10^3 r39: 35 chart pairs, 58,938 vox^2 of overlap). */
    /* Loop-closure drift inside a root is closed before selection judges its seams (ahb_reclose). */
    if(!s->preserve_roots && ahb_reclose_enabled() && ahb_reclose(s,&cand,base,minimum,dir,&out->reclose))
        fprintf(stderr,"[bottom up] seam re-closure could not measure the seams; selection proceeds on the unmoved layout\n");
    if(ahb_select(arena,&cand,base,minimum,s->input_mirror,s->incumbent,s->owner,ASM_REPAIR_HIERARCHY_TEARS,out))goto done;
    if(s->preserve_roots){
        for(size_t c=0;c<nc;c++)if(s->incumbent[c] && !AsmChart_registered(cand.charts+c)){
            fprintf(stderr,"[bottom up] recovery would remove incumbent chart %zu\n",c);goto done;
        }
        for(size_t i=0;i<cand.n_rels;i++)if((cand.rels[i].flags&ASM_REL_TORN) && !(base[i].flags&ASM_REL_TORN)){
            fprintf(stderr,"[bottom up] recovery would introduce tear %zu\n",i);goto done;
        }
    }
    /* Each kept root packs as one frame, named by its first kept chart. */
    size_t *first_kept=ARENA_ALLOC(arena,(s->nodes?s->nodes:1)*sizeof *first_kept),*frame=ARENA_ALLOC(arena,nc*sizeof *frame);
    for(size_t n=0;n<s->nodes;n++)first_kept[n]=SIZE_MAX;
    for(size_t c=0;c<nc;c++){
        frame[c]=c;size_t n=s->owner[c];
        if(n==SIZE_MAX || !AsmChart_registered(cand.charts+c))continue;
        if(first_kept[n]==SIZE_MAX)first_kept[n]=c;
        frame[c]=first_kept[n];
    }
    if(!out->kept_charts){fprintf(stderr,"[bottom up] no region reached the minimum source area\n");goto done;}
    /* Packing points every chart into the packing field; the coordinates
     * return to the charts' own buffers and the field is released before the
     * store and the audit, which builds its own (tens of GB each at 21^3). */
    double **own=ARENA_ALLOC(arena,nc*sizeof *own);
    for(size_t c=0;c<nc;c++)own[c]=cand.charts[c].placed_uv;
    /* Packing is a few passes over every placed face: at PHerc0139 21^3
     * (19,777 pieces, 527M faces) it outran the regional cases' fixed 60 s. */
    size_t source_faces=0;for(size_t c=0;c<nc;c++)source_faces+=run->charts[c].nf;
    double pack_seconds=fmax(60,ASM_REPAIR_HIERARCHY_PACK_SEC_PER_MFACE*(double)source_faces/1e6);
    int packed_ok=0;
    /* A chart the pack refuses (metric_regression) is left out of the layout and the rest is
     * packed again, at most ASM_REPAIR_HIERARCHY_PACK_DROPS times: on PHerc1203 8x14x14
     * (2026-10-05) one refused chart failed a whole 85-minute case at this point. */
    for(int attempt=0;;attempt++){
        /* VES_ASSEMBLY_PACK_VERIFY=1 (diagnostic, 2026-10-13): the first attempt packs the same state with the full local
         * field first -- charts, relations and coordinates restored after it -- and the lean field's pack below must
         * leave the same coordinates and stats */
        const char *pv_env=getenv("VES_ASSEMBLY_PACK_VERIFY");int verify=attempt==0 && pv_env && *pv_env=='1';
        size_t verify_n=0;double *verify_seed=NULL,*verify_uv=NULL;AsmChart *verify_charts=NULL;AsmRelation *verify_rels=NULL;uint32_t *verify_flags=NULL;
        AnpStats verify_ps;memset(&verify_ps,0,sizeof verify_ps);int verify_ok=0;
        if(verify){
            for(size_t c=0;c<nc;c++)if(own[c])verify_n+=2*cand.charts[c].nv;
            verify_seed=malloc((verify_n?verify_n:1)*sizeof *verify_seed);verify_uv=malloc((verify_n?verify_n:1)*sizeof *verify_uv);
            verify_charts=malloc((nc?nc:1)*sizeof *verify_charts);verify_rels=malloc((cand.n_rels?cand.n_rels:1)*sizeof *verify_rels);
            verify_flags=malloc((nc?nc:1)*sizeof *verify_flags);
            if(!verify_seed || !verify_uv || !verify_charts || !verify_rels || !verify_flags){verify=0;free(verify_seed);free(verify_uv);free(verify_charts);free(verify_rels);free(verify_flags);}
        }
        if(verify){
            size_t k=0;
            for(size_t c=0;c<nc;c++)if(own[c]){memcpy(verify_seed+k,own[c],2*cand.charts[c].nv*sizeof(double));k+=2*cand.charts[c].nv;}
            memcpy(verify_charts,cand.charts,nc*sizeof *verify_charts);
            if(cand.n_rels)memcpy(verify_rels,cand.rels,cand.n_rels*sizeof *verify_rels);
            Arena_T full=Arena_new();AsmField *ff=AsmField_new_local(full,&cand,NULL,NULL);verify_ps.first_bad_chart=-1;
            verify_ok=ff && apf_pack_mode_until(&cand,ff,dir,1,ves_clock_sec()+pack_seconds,frame,&verify_ps);
            for(size_t c=0;c<nc;c++){
                AsmChart *ch=cand.charts+c;if(!ch->placed_uv || ch->placed_uv==own[c])continue;
                if(own[c])memcpy(own[c],ch->placed_uv,2*ch->nv*sizeof *own[c]);
                ch->placed_uv=own[c];
            }
            Arena_dispose(&full);
            for(size_t c=0;c<nc;c++)verify_flags[c]=cand.charts[c].flags;   /* the full field's pack, before the restore */
            k=0;
            for(size_t c=0;c<nc;c++)if(own[c]){
                memcpy(verify_uv+k,own[c],2*cand.charts[c].nv*sizeof(double));
                memcpy(own[c],verify_seed+k,2*cand.charts[c].nv*sizeof(double));k+=2*cand.charts[c].nv;
            }
            memcpy(cand.charts,verify_charts,nc*sizeof *verify_charts);
            if(cand.n_rels)memcpy(cand.rels,verify_rels,cand.n_rels*sizeof *verify_rels);
        }
        Arena_T pack=Arena_new();AsmField *packed=AsmField_new_pack(pack,&cand);   /* uv + seams: what the pack reads */
        AnpStats ps;memset(&ps,0,sizeof ps);ps.first_bad_chart=-1;
        packed_ok=packed && apf_pack_mode_until(&cand,packed,dir,1,ves_clock_sec()+pack_seconds,frame,&ps);
        for(size_t c=0;c<nc;c++){
            AsmChart *ch=cand.charts+c;if(!ch->placed_uv || ch->placed_uv==own[c])continue;
            if(own[c])memcpy(own[c],ch->placed_uv,2*ch->nv*sizeof *own[c]);else packed_ok=0;
            ch->placed_uv=own[c];
        }
        Arena_dispose(&pack);
        if(verify){
            int same=packed_ok==verify_ok && ps.regions==verify_ps.regions && ps.charts==verify_ps.charts && ps.faces==verify_ps.faces &&
                     ps.kept==verify_ps.kept && ps.passing_before==verify_ps.passing_before && ps.passing_after==verify_ps.passing_after &&
                     ps.mirrored==verify_ps.mirrored && ps.turned==verify_ps.turned && ps.first_bad_chart==verify_ps.first_bad_chart &&
                     !memcmp(&ps.width,&verify_ps.width,sizeof ps.width) && !memcmp(&ps.height,&verify_ps.height,sizeof ps.height);
            size_t k=0;
            for(size_t c=0;c<nc && same;c++)if(own[c]){same=!memcmp(verify_uv+k,own[c],2*cand.charts[c].nv*sizeof(double));k+=2*cand.charts[c].nv;}
            for(size_t c=0;c<nc && same;c++)same=cand.charts[c].flags==verify_flags[c];
            fprintf(stderr,"[bottom up] pack verify: the lean pack field %s the full field's pack (%zu coordinates, %zu regions, %zu charts)\n",
                same?"MATCHES":"DIFFERS FROM",verify_n,ps.regions,ps.charts);
            free(verify_seed);free(verify_uv);free(verify_charts);free(verify_rels);free(verify_flags);
        }
        if(packed_ok || attempt>=ASM_REPAIR_HIERARCHY_PACK_DROPS || !ps.reason || strcmp(ps.reason,"metric_regression") ||
           ps.first_bad_chart<0 || (size_t)ps.first_bad_chart>=nc)break;
        size_t bad=(size_t)ps.first_bad_chart;
        if(s->preserve_roots && s->incumbent[bad])break;
        fprintf(stderr,"[bottom up] the pack refused chart %zu (metric_regression, %.1f vox^2): left out of the layout, packing again\n",
            bad,cand.charts[bad].area3d);
        ahb_unregister(cand.charts+bad);
        /* the chart may have named its root's frame: rename each root by its first remaining kept chart */
        for(size_t n=0;n<s->nodes;n++)first_kept[n]=SIZE_MAX;
        for(size_t c=0;c<nc;c++){
            frame[c]=c;size_t n=s->owner[c];
            if(n==SIZE_MAX || !AsmChart_registered(cand.charts+c))continue;
            if(first_kept[n]==SIZE_MAX)first_kept[n]=c;
            frame[c]=first_kept[n];
        }
    }
    /* Record the actual output, including any pack refusal, before growth/fill. */
    if(ahb_source_disposition(s,&cand,base,dir))goto done;
    if(!packed_ok)goto done;
    AsmAuditStats audit={0};snprintf(path,sizeof path,"%s/proposal.asr",dir);
    fprintf(stderr,"[bottom up] saving proposal checkpoint\n");
    double save_started=ves_clock_sec();
    if(AsmStore_write_run(path,&cand))goto done;
    fprintf(stderr,"[bottom up] proposal checkpoint complete in %.1f s%s\n",ves_clock_sec()-save_started,
        checkpoint_only?"; mesh export and independent audit deferred to the consumer":"");
    if(!checkpoint_only && AsmAudit_checkpoint(&cand,dir,&audit))goto done;
    out->geometry_qualified=audit.geometry_qualified;out->finalize_seconds=ves_clock_sec()-finalize_started;rc=0;
done:
    Arena_dispose(&arena);return rc;
}

/* ---- cut leaves ------------------------------------------------------------ */

/* A chart whose source has a proved orientation obstruction (a vertex star
 * that no map inside the metric band flattens without folding, amf_chart)
 * cannot be certified whole: api_recover refuses it as needing a cut. The
 * aligned admission opens such a chart along the shortest original-edge
 * forest from every obstruction to its boundary and re-flattens it
 * (api_cut_recover: the float map must qualify, every cut seam must close to
 * the seam tolerance and the chart must not touch itself). The hierarchy
 * opens each such chart once, before it indexes the run, re-flattening it
 * by the chart metric alone first and jointly only if that fails (PHerc0139
 * 4x5x5 chart 624: 0.8 s alone, no joint result in 60 s). Each cut runs on a
 * private run of the chart and its relation partners, so a worker copies a
 * neighbourhood, not the run. An accepted cut is spliced back as the opened
 * chart, its side of every existing witness (remapped by the cut to the alias
 * on the witness's face) and one intra-chart cut obligation per opened edge.
 * A refused cut leaves the run untouched. */
typedef struct AhbCut {
    AsmRun local;           /* after an accepted cut, the opened private run: charts[0] is the chart */
    size_t relations,corr;  /* the chart's relations and their witnesses, first in the private run */
    double seconds;
    const char *reason;
    int opened,torn;        /* torn: accepted with its cut seams recorded as tears */
} AhbCut;

/* The relations of every candidate chart in run order, CSR over charts:
 * index[first[c] .. first[c+1]). A chart's relation with itself is listed once. */
static void ahb_cut_index(const AsmRun *run,const uint8_t *candidate,Arena_T arena,size_t **first_out,size_t **index_out)
{
    size_t nc=run->n_charts,*first=ARENA_CALLOC(arena,nc+1,sizeof *first);
    for(size_t i=0;i<run->n_rels;i++){
        const AsmRelation *r=run->rels+i;size_t a=(size_t)r->a,b=(size_t)r->b;
        if(candidate[a])first[a+1]++;
        if(b!=a && candidate[b])first[b+1]++;
    }
    for(size_t c=0;c<nc;c++)first[c+1]+=first[c];
    size_t *fill=ARENA_ALLOC(arena,(nc?nc:1)*sizeof *fill),*index=ARENA_ALLOC(arena,(first[nc]?first[nc]:1)*sizeof *index);
    memcpy(fill,first,nc*sizeof *fill);
    for(size_t i=0;i<run->n_rels;i++){
        const AsmRelation *r=run->rels+i;size_t a=(size_t)r->a,b=(size_t)r->b;
        if(candidate[a])index[fill[a]++]=i;
        if(b!=a && candidate[b])index[fill[b]++]=i;
    }
    *first_out=first;*index_out=index;
}

/* Opens chart `c` in a private run allocated from `arena`: the chart at
 * index 0, provisionally registered at its intrinsic pose as admission
 * registers a missing chart, then its relation partners unchanged, its
 * relations `rel[0..n)` and their witnesses. */
static int ahb_cut_local(const AsmRun *run,size_t c,const size_t *rel,size_t n,Arena_T arena,double deadline,AhbCut *out)
{
    size_t count=0,nc=1,at=0;
    for(size_t k=0;k<n;k++)if(run->rels[rel[k]].corr_count>0)count+=(size_t)run->rels[rel[k]].corr_count;
    AsmChart *charts=ARENA_ALLOC(arena,(n+1)*sizeof *charts);size_t *partner=ARENA_ALLOC(arena,(n+1)*sizeof *partner);
    AsmRelation *rels=ARENA_ALLOC(arena,(n?n:1)*sizeof *rels);AsmCorr *corr=ARENA_ALLOC(arena,(count?count:1)*sizeof *corr);
    charts[0]=run->charts[c];partner[0]=c;
    AsmChart *ch=charts;ch->id=0;ch->placed=1;ch->placement_state=ASM_PLACE_ROOT;ch->placed_uv=NULL;
    ch->pose_x=ch->pose_y=ch->pose_theta=0;
    for(size_t k=0;k<n;k++){
        const AsmRelation *r=run->rels+rel[k];int32_t end[2]={r->a,r->b};
        rels[k]=*r;
        for(int side=0;side<2;side++){
            size_t j=0;while(j<nc && partner[j]!=(size_t)end[side])j++;
            if(j==nc){charts[nc]=run->charts[end[side]];charts[nc].id=(int32_t)nc;partner[nc++]=(size_t)end[side];}
            if(side)rels[k].b=(int32_t)j;else rels[k].a=(int32_t)j;
        }
        size_t w=r->corr_count>0?(size_t)r->corr_count:0;
        if(w)memcpy(corr+at,run->corr+r->corr_first,w*sizeof *corr);
        rels[k].corr_first=(int32_t)at;at+=w;
    }
    AsmRun local=*run;local.arena=arena;local.charts=charts;local.n_charts=local.cap_charts=nc;
    local.rels=rels;local.n_rels=local.cap_rels=n;local.corr=corr;local.n_corr=local.cap_corr=at;
    local.layers=NULL;local.n_layers=local.cap_layers=0;local.layer_hits=NULL;local.n_layer_hits=local.cap_layer_hits=0;
    local.chart_layer_d=NULL;local.repair_resume=NULL;local.repair_resume_size=0;
    AsmRepairOpts opts;AsmRepair_defaults(&opts);opts.compact=1;
    double start=ves_clock_sec();
    if(ahb_leaf_work_budget)opts.work_budget=1;   /* (2026-11-02) the bottom-up's leaves: solver work, not wall time */
    else opts.deadline=fmin(start+ASM_REPAIR_HIERARCHY_CUT_SEC,deadline);
    out->relations=n;out->corr=at;out->reason="intrinsic_cut_failed";int prepared=0;
    out->opened=api_cut_recover_from(&local,0,&opts,1,0,&out->reason,NULL,&prepared);
    /* A cut that was made but cannot close within the seam tolerance opens
     * as a recorded tear (the tear policy): the metric and contacts remain. */
    if(!out->opened && prepared && ASM_REPAIR_HIERARCHY_TEAR_CUTS){
        if(!ahb_leaf_work_budget)opts.deadline=fmin(ves_clock_sec()+ASM_REPAIR_HIERARCHY_CUT_SEC,deadline);
        out->opened=out->torn=api_cut_recover_from(&local,0,&opts,1,1,&out->reason,NULL,&prepared);
    }
    out->seconds=ves_clock_sec()-start;out->local=local;
    return out->opened;
}

/* Splices the accepted cuts into the run in chart order. Each chart updates
 * only its own side of a shared witness, so a relation between two opened
 * charts takes each side from its own cut. Returns the cut obligations
 * added, or SIZE_MAX when an index would overflow. */
static size_t ahb_cut_splice(AsmRun *run,Arena_T arena,const size_t *list,size_t m,const AhbCut *cut,
                             const size_t *first,const size_t *index)
{
    size_t nr=run->n_rels,nw=run->n_corr,any=0;
    for(size_t k=0;k<m;k++)if(cut[k].opened){any++;nr+=cut[k].local.n_rels-cut[k].relations;nw+=cut[k].local.n_corr-cut[k].corr;}
    if(!any)return 0;
    if(nr>(size_t)INT32_MAX || nw>(size_t)INT32_MAX)return SIZE_MAX;
    AsmRelation *rels=ARENA_ALLOC(arena,nr*sizeof *rels);AsmCorr *corr=ARENA_ALLOC(arena,(nw?nw:1)*sizeof *corr);
    if(run->n_rels)memcpy(rels,run->rels,run->n_rels*sizeof *rels);
    if(run->n_corr)memcpy(corr,run->corr,run->n_corr*sizeof *corr);
    size_t ra=run->n_rels,wa=run->n_corr;
    for(size_t k=0;k<m;k++){
        if(!cut[k].opened)continue;
        size_t c=list[k];const AsmRun *local=&cut[k].local;AsmChart opened=local->charts[0];
        opened.id=run->charts[c].id;ahb_unregister(&opened);run->charts[c]=opened;
        for(size_t j=0;j<cut[k].relations;j++){
            const AsmRelation *r=rels+index[first[c]+j],*l=local->rels+j;
            for(int32_t w=0;w<r->corr_count;w++){
                AsmCorr *to=corr+r->corr_first+w;const AsmCorr *from=local->corr+l->corr_first+w;
                if((size_t)r->a==c){to->va=from->va;to->trim_a=from->trim_a;}
                if((size_t)r->b==c){to->vb=from->vb;to->trim_b=from->trim_b;}
            }
        }
        for(size_t j=cut[k].relations;j<local->n_rels;j++){
            AsmRelation r=local->rels[j];size_t w=r.corr_count>0?(size_t)r.corr_count:0;
            if(w)memcpy(corr+wa,local->corr+r.corr_first,w*sizeof *corr);
            r.a=r.b=(int32_t)c;r.corr_first=(int32_t)wa;wa+=w;rels[ra++]=r;
        }
    }
    size_t added=ra-run->n_rels;
    run->rels=rels;run->n_rels=run->cap_rels=ra;run->corr=corr;run->n_corr=run->cap_corr=wa;
    return added;
}

/* Opens every candidate on `workers` threads into the persistent `pool`
 * arenas, one ledger row per candidate, and splices the accepted cuts. Marks
 * the opened charts in `opened`. Returns their number, or SIZE_MAX on an I/O
 * or index failure. */
static size_t ahb_cut_leaves(AsmRun *run,Arena_T arena,Arena_T scratch,const uint8_t *candidate,Arena_T *pool,int workers,
                             double deadline,uint8_t *opened,FILE *ledger,size_t *obligations,size_t *torn)
{
    size_t nc=run->n_charts,m=0,count=0,*first=NULL,*index=NULL;*obligations=0;*torn=0;
    for(size_t c=0;c<nc;c++)m+=candidate[c];
    if(!m)return 0;
    size_t *list=ARENA_ALLOC(scratch,m*sizeof *list);
    for(size_t c=0;c<nc;c++)if(candidate[c])list[count++]=c;
    ahb_cut_index(run,candidate,scratch,&first,&index);
    AhbCut *cut=ARENA_CALLOC(scratch,m,sizeof *cut);int total=(int)m,i=0;
#pragma omp parallel for schedule(dynamic,1) num_threads(workers)
    for(i=0;i<total;i++){
        int t=0;
#ifdef _OPENMP
        t=omp_get_thread_num();
#endif
        size_t c=list[i];Arena_Mark mark=Arena_save(pool[t]);
        /* The leaf repairs' share of the budget (ASM_REPAIR_HIERARCHY_LEAF_REPAIR_SHARE) is spent, or a stop file. */
        if(ahb_past(deadline)){cut[i].reason="leaf_repair_deadline";continue;}
        if(!ahb_cut_local(run,c,index+first[c],first[c+1]-first[c],pool[t],deadline,cut+i))Arena_restore(pool[t],mark);
    }
    size_t n=0;
    for(size_t k=0;k<m;k++){
        const AsmChart *ch=run->charts+list[k];size_t edges=cut[k].opened?cut[k].local.n_rels-cut[k].relations:0;
        if(fprintf(ledger,"%zu,%zu,%.17g,%zu,%d,%d,%zu,%s,%.6f\n",list[k],ch->nf,ch->area3d,cut[k].relations,cut[k].opened,cut[k].torn,edges,
            cut[k].reason?cut[k].reason:"",cut[k].seconds)<0)return SIZE_MAX;
        *torn+=(size_t)cut[k].torn;
    }
    size_t added=ahb_cut_splice(run,arena,list,m,cut,first,index);if(added==SIZE_MAX)return SIZE_MAX;
    for(size_t k=0;k<m;k++)if(cut[k].opened){opened[list[k]]=1;n++;}
    *obligations=added;return n;
}

/* ---- split leaves ---------------------------------------------------------- */

/* The last resort for a leaf that neither recovery nor a closed or torn cut
 * certifies: a crumpled chart, non-developable throughout (PHerc0139 10^3
 * chart 5986 keeps 48% of its area within 10% after any cut). The clean
 * stage's crumpled rescue (AsmFlatten_rescue_crumpled) excises its cone
 * clusters, cuts what remains to disks and certifies each remaining piece
 * under the audit's chart certificate. The split keeps every source face owned
 * once: the largest piece takes the chart's slot, the other pieces are
 * appended as cut children, and the excised or uncertified faces become one
 * excluded FLAT_FAILED remainder. Each existing witness goes with the chart
 * that now owns its face. */
typedef struct AhbSplit {
    int32_t *piece;       /* [nf] owning piece, -1 = remainder */
    float *uv;            /* [nv*2] certified maps at the pieces' vertices (the rescue: pieces share none) */
    float *corner_uv;     /* [nf*6] or NULL: each kept face's corners in its piece's map (the tile cut:
                           * pieces share boundary vertices); when set, uv is unused */
    size_t pieces;
    double seconds,certified_area,area;
    int ok;
} AhbSplit;

/* The split method (ASM_REPAIR_HIERARCHY_SPLIT_TILES; VES_ASSEMBLY_SPLIT_TILES=0|1 overrides it for an A/B). */
static int ahb_split_tiles(void)
{
    const char *e=getenv("VES_ASSEMBLY_SPLIT_TILES");
    if(e && (e[0]=='0' || e[0]=='1') && !e[1])return e[0]=='1';
    return ASM_REPAIR_HIERARCHY_SPLIT_TILES;
}

static void ahb_split_one_for(const AsmChart *ch,Arena_T arena,double seconds,AhbSplit *out)
{
    double start=ves_clock_sec();memset(out,0,sizeof *out);
    out->piece=ARENA_ALLOC(arena,(ch->nf?ch->nf:1)*sizeof *out->piece);
    out->uv=ARENA_ALLOC(arena,2*(ch->nv?ch->nv:1)*sizeof *out->uv);
    AsmFlattenStats st;memset(&st,0,sizeof st);size_t np=0;int rc=-1;
    AsmFlatten_set_deadline(start+seconds);
    if(ahb_split_tiles()){
        AsmTileProbe tp;
        out->corner_uv=ARENA_ALLOC(arena,6*(ch->nf?ch->nf:1)*sizeof *out->corner_uv);
        rc=ch->uv?AsmFlatten_excise_cut(arena,ch->xyz,ch->nv,ch->faces,ch->nf,ch->uv,ASM_STRESS_BAND,ASM_FLATTEN_ITERS,
                ASM_REPAIR_HIERARCHY_SPLIT_MIN_PIECE_AREA,out->piece,out->corner_uv,&np,&tp)
                 :AsmFlatten_tile_cut(arena,ch->xyz,ch->nv,ch->faces,ch->nf,ASM_STRESS_BAND,ASM_FLATTEN_ITERS,
                ASM_REPAIR_HIERARCHY_SPLIT_MIN_PIECE_AREA,out->piece,out->corner_uv,&np,&tp);
    }else rc=AsmFlatten_rescue_crumpled(arena,ch->xyz,ch->nv,ch->faces,ch->nf,ASM_STRESS_BAND,ASM_FLATTEN_ITERS,
        ASM_REPAIR_HIERARCHY_SPLIT_MIN_PIECE_AREA,out->piece,out->uv,&np,&st);
    AsmFlatten_set_deadline(0);
    AsmMetricFace *metric=ARENA_ALLOC(arena,(ch->nf?ch->nf:1)*sizeof *metric);
    if(!AsmMetric_prepare(ch,metric))for(size_t f=0;f<ch->nf;f++){
        out->area+=metric[f].area;if(rc==0 && out->piece[f]>=0)out->certified_area+=metric[f].area;
    }
    out->ok=rc==0 && np>0;out->pieces=out->ok?np:0;out->seconds=ves_clock_sec()-start;
}

static int ahb_edge_order(const void *a,const void *b)
{
    const int64_t *x=a,*y=b;return (*x>*y)-(*x<*y);
}

/* 1 on the vertices of edges used by exactly one face. */
static void ahb_mark_boundary(Arena_T arena,const int32_t *faces,size_t nf,size_t nv,uint8_t *boundary)
{
    memset(boundary,0,nv);if(!nf)return;
    Arena_Mark mark=Arena_save(arena);int64_t *edge=ARENA_ALLOC(arena,3*nf*sizeof *edge);
    for(size_t f=0;f<nf;f++)for(int k=0;k<3;k++){
        int64_t a=faces[3*f+(size_t)k],b=faces[3*f+(size_t)(k+1)%3];
        edge[3*f+(size_t)k]=a<b?(a<<32|b):(b<<32|a);
    }
    qsort(edge,3*nf,sizeof *edge,ahb_edge_order);
    for(size_t i=0;i<3*nf;){
        size_t j=i;while(j<3*nf && edge[j]==edge[i])j++;
        if(j-i==1){boundary[(size_t)(edge[i]>>32)]=1;boundary[(size_t)(edge[i]&0xffffffff)]=1;}
        i=j;
    }
    Arena_restore(arena,mark);
}

#include "asm_repair_split_index.inc"

/* Replaces chart c by its split. Part k < pieces is piece k (part 0 keeps the
 * slot); part `pieces` is the remainder, when any face is left. Returns the
 * number of charts appended. */
static VES_THREAD_LOCAL size_t ahb_split_fragments_optional=0;   /* tile-cut fragments kept as placement evidence (ASM_SPLIT_FRAGMENT_*) */
static size_t ahb_split_apply_relations(AsmRun *run,size_t c,const AhbSplit *sp,Arena_T arena,
                                       const size_t *incident,size_t incident_count)
{
    const AsmChart old=run->charts[c];size_t nf=old.nf,nv=old.nv,np=sp->pieces;
    Arena_T work=Arena_new();AhbSplitMap map={0};ahb_split_map(work,&old,sp,&map);
    size_t parts=map.parts,*index=ARENA_ALLOC(work,parts*sizeof *index);
    int32_t *vm=ARENA_ALLOC(work,(nv?nv:1)*sizeof *vm);
    for(size_t k=0;k<parts;k++){
        size_t pf=map.face_first[k+1]-map.face_first[k],pv=map.vertex_first[k+1]-map.vertex_first[k];
        const int32_t *vertex=map.vertex+map.vertex_first[k];
        for(size_t v=0;v<pv;v++)vm[vertex[v]]=(int32_t)v;
        AsmChart ch=old;ch.nv=pv;ch.nf=pf;
        int32_t *faces=ARENA_ALLOC(arena,3*(pf?pf:1)*sizeof *faces);
        for(size_t f=0;f<pf;f++){
            size_t source=(size_t)map.face[map.face_first[k]+f];
            for(int q=0;q<3;q++)faces[3*f+(size_t)q]=vm[old.faces[3*source+(size_t)q]];
        }
        ch.faces=faces;
        ch.vid=ahb_gather(arena,old.vid,sizeof *old.vid,vertex,pv);
        ch.xyz=ahb_gather(arena,old.xyz,3*sizeof *old.xyz,vertex,pv);
        ch.nrm=ahb_gather(arena,old.nrm,3*sizeof *old.nrm,vertex,pv);
        ch.repaired=ahb_gather(arena,old.repaired,1,vertex,pv);
        if(k<np && sp->corner_uv){
            /* the tile cut: the part's map from its faces' corners (its shared vertices agree within it) */
            float *puv=ARENA_ALLOC(arena,2*(pv?pv:1)*sizeof *puv);
            for(size_t f=0;f<pf;f++){
                size_t source=(size_t)map.face[map.face_first[k]+f];
                for(int q=0;q<3;q++){
                    size_t l=(size_t)vm[old.faces[3*source+(size_t)q]];
                    puv[2*l]=sp->corner_uv[6*source+2*(size_t)q];puv[2*l+1]=sp->corner_uv[6*source+2*(size_t)q+1];
                }
            }
            ch.uv=puv;
        }else ch.uv=ahb_gather(arena,k<np?sp->uv:old.uv,2*sizeof(float),vertex,pv);
        ch.boundary=ARENA_ALLOC(arena,pv?pv:1);ahb_mark_boundary(arena,faces,pf,pv,ch.boundary);
        ch.placed=0;ch.placement_state=ASM_PLACE_NONE;ch.placed_uv=NULL;ch.pose_x=ch.pose_y=ch.pose_theta=0;
        ch.flags&=~(uint32_t)ASM_CHART_SUSPECT;
        /* Every part keeps the chart's own lineage: the audit takes a chart
         * named as a parent to be replaced by its children, and the slot
         * still holds piece 0 (as the clean stage's rescue leaves it). */
        if(k)ch.flags|=ASM_CHART_CUT_CHILD;
        if(k==np)ch.flags|=ASM_CHART_FLAT_FAILED;
        double area=0,centroid[3]={0,0,0};
        for(int d=0;d<3;d++){ch.bbox_lo[d]=FLT_MAX;ch.bbox_hi[d]=-FLT_MAX;}
        for(size_t f=0;f<pf;f++){
            const float *a=ch.xyz+3*(size_t)faces[3*f],*b=ch.xyz+3*(size_t)faces[3*f+1],*e=ch.xyz+3*(size_t)faces[3*f+2];
            double u[3],w[3];for(int d=0;d<3;d++){u[d]=(double)b[d]-a[d];w[d]=(double)e[d]-a[d];}
            area+=.5*sqrt(pow(u[1]*w[2]-u[2]*w[1],2)+pow(u[2]*w[0]-u[0]*w[2],2)+pow(u[0]*w[1]-u[1]*w[0],2));
        }
        for(size_t v=0;v<pv;v++)for(int d=0;d<3;d++){
            float x=ch.xyz[3*v+(size_t)d];centroid[d]+=x;
            if(x<ch.bbox_lo[d])ch.bbox_lo[d]=x;
            if(x>ch.bbox_hi[d])ch.bbox_hi[d]=x;
        }
        for(int d=0;d<3;d++)ch.centroid[d]=pv?centroid[d]/(double)pv:0;
        ch.area3d=area;
        if(!k){ch.id=old.id;run->charts[c]=ch;index[k]=c;}
        else{index[k]=AsmRun_push_chart(run,&ch);run->charts[index[k]].id=(int32_t)index[k];}
    }
    /* Witnesses follow the part that owns their face; a relation whose
     * witnesses land in several parts is split, the largest group in place. */
    size_t nr=incident?incident_count:run->n_rels;
    for(size_t at_relation=0;at_relation<nr;at_relation++){
        size_t i=incident?incident[at_relation]:at_relation;
        AsmRelation r=run->rels[i];int sa=(size_t)r.a==c,sb=(size_t)r.b==c;
        if(!sa && !sb)continue;
        size_t n=r.corr_count>0?(size_t)r.corr_count:0,first=r.corr_first>=0?(size_t)r.corr_first:0;
        if(!n){if(sa)r.a=(int32_t)index[0];if(sb)r.b=(int32_t)index[0];run->rels[i]=r;continue;}
        Arena_Mark mark=Arena_save(work);
        size_t *key=ARENA_ALLOC(work,n*sizeof *key);AsmCorr *moved=ARENA_ALLOC(work,n*sizeof *moved);
        for(size_t k=0;k<n;k++){
            AsmCorr w=run->corr[first+k];size_t pa=0,pb=0;
            for(int side=0;side<2;side++){
                if(!(side?sb:sa))continue;
                AsmTrim *t=side?&w.trim_b:&w.trim_a;int32_t *v=side?&w.vb:&w.va;size_t part;
                if(t->valid && t->face>=0 && (size_t)t->face<nf){
                    part=sp->piece[t->face]>=0?(size_t)sp->piece[t->face]:np;t->face=map.fmap[t->face];
                }else part=*v>=0 && (size_t)*v<nv?map.vpart[*v]:0;
                if(part==SIZE_MAX)part=0;
                if(*v>=0 && (size_t)*v<nv){int32_t mapped=ahb_split_vertex(&map,(size_t)*v,part);if(mapped>=0)*v=mapped;}
                if(side)pb=part;else pa=part;
            }
            key[k]=pa*(parts+1)+pb;moved[k]=w;
        }
        /* the largest group stays in this relation's range */
        size_t best=key[0],best_count=0;
        for(size_t k=0;k<n;k++){size_t m=0;for(size_t j=0;j<n;j++)m+=key[j]==key[k];if(m>best_count){best_count=m;best=key[k];}}
        size_t at=0;
        for(size_t k=0;k<n;k++)if(key[k]==best)run->corr[first+at++]=moved[k];
        AsmRelation base=r;
        r.corr_count=(int32_t)at;r.n_corr=at;r.seam_len=base.seam_len*(double)at/(double)n;
        if(sa)r.a=(int32_t)index[best/(parts+1)];if(sb)r.b=(int32_t)index[best%(parts+1)];
        run->rels[i]=r;
        uint8_t *done=ARENA_CALLOC(work,n,1);
        for(size_t k=0;k<n;k++){
            if(key[k]==best || done[k])continue;
            AsmRelation extra=base;size_t count=0,start=run->n_corr;
            for(size_t j=k;j<n;j++)if(key[j]==key[k]){done[j]=1;AsmRun_push_corr(run,moved+j);count++;}
            extra.corr_first=(int32_t)start;extra.corr_count=(int32_t)count;extra.n_corr=count;
            extra.seam_len=base.seam_len*(double)count/(double)n;
            /* a fragment below relate's short-seam floor is placement evidence, never a join of its piece:
             * a join with source continuity counts as required (AsmField_relation_required) and, between
             * pieces in separate frames, would be recorded as a tear */
            if(sp->corner_uv && AsmField_relation_required(&extra) &&
               (count<(size_t)ASM_SPLIT_FRAGMENT_MIN_CORR || extra.seam_len<ASM_SPLIT_FRAGMENT_MIN_LEN)){
                extra.continuity&=~(uint32_t)ASM_CONT_REQUIRED;extra.flags|=ASM_REL_WEAK;ahb_split_fragments_optional++;
            }
            if(sa)extra.a=(int32_t)index[key[k]/(parts+1)];if(sb)extra.b=(int32_t)index[key[k]%(parts+1)];
            AsmRun_push_rel(run,&extra);
        }
        Arena_restore(work,mark);
    }
    Arena_dispose(&work);
    return parts-1;
}

static size_t ahb_split_apply(AsmRun *run,size_t c,const AhbSplit *sp,Arena_T arena)
{return ahb_split_apply_relations(run,c,sp,arena,NULL,0);}

/* Applying a split changes only its incident relations. Keep source relation
 * order, then appended relation order, exactly as the old full graph scan did.
 * Newly split witnesses are indexed at BOTH original endpoints: a subsequent
 * split must remap its own end of a relation created by an earlier split. */
typedef struct AhbSplitLink {size_t relation;struct AhbSplitLink *next;} AhbSplitLink;
static size_t ahb_split_apply_all(AsmRun *run,const size_t *list,size_t count,const AhbSplit *split,
                                 Arena_T arena,uint8_t *split_charts)
{
    size_t nc=run->n_charts,successful=0;
    for(size_t k=0;k<count;k++)successful+=split[k].ok!=0;
    if(!successful)return 0;
    Arena_T work=Arena_new();uint8_t *candidate=ARENA_CALLOC(work,nc,1);ahb_split_fragments_optional=0;
    for(size_t k=0;k<count;k++)if(split[k].ok)candidate[list[k]]=1;
    size_t *first=NULL,*index=NULL;ahb_cut_index(run,candidate,work,&first,&index);
    AhbSplitLink **head=ARENA_CALLOC(work,nc,sizeof *head),**tail=ARENA_CALLOC(work,nc,sizeof *tail);
    size_t appended=0,visited=0,full_scans=0;
    for(size_t k=0;k<count;k++)if(split[k].ok){
        size_t c=list[k],nr=run->n_rels,n=first[c+1]-first[c],at=n;
        for(AhbSplitLink *p=head[c];p;p=p->next)n++;
        Arena_Mark mark=Arena_save(work);size_t *incident=ARENA_ALLOC(work,(n?n:1)*sizeof *incident);
        memcpy(incident,index+first[c],at*sizeof *incident);
        for(AhbSplitLink *p=head[c];p;p=p->next)incident[at++]=p->relation;
        appended+=ahb_split_apply_relations(run,c,split+k,arena,incident,n);split_charts[c]=1;
        visited+=n;full_scans+=nr;Arena_restore(work,mark);
        for(size_t r=nr;r<run->n_rels;r++){
            size_t ends[2]={(size_t)run->rels[r].a,(size_t)run->rels[r].b};
            for(int side=0;side<2;side++){
                size_t end=ends[side];if(end>=nc || !candidate[end] || (side && end==ends[0]))continue;
                AhbSplitLink *p=ARENA_CALLOC(work,1,sizeof *p);p->relation=r;
                if(tail[end])tail[end]->next=p;else head[end]=p;tail[end]=p;
            }
        }
    }
    fprintf(stderr,"[assembly split] %zu splits: %zu incident relation visits instead of %zu full-graph visits; "
        "%zu tile-cut relation fragments kept optional\n",successful,visited,full_scans,ahb_split_fragments_optional);
    Arena_dispose(&work);return appended;
}

/* Splits every candidate on `workers` threads into the persistent `pool`
 * arenas, then applies the certified splits in chart order, marking each
 * split chart in `split_charts` (its appended parts follow the old count).
 * Writes one ledger row per candidate. Returns the number of charts split. */
static size_t ahb_split_leaves(AsmRun *run,Arena_T arena,Arena_T scratch,const uint8_t *candidate,Arena_T *pool,int workers,
                               double deadline,FILE *ledger,size_t *appended,uint8_t *split_charts)
{
    size_t nc=run->n_charts,m=0,count=0;*appended=0;
    for(size_t c=0;c<nc;c++)m+=candidate[c];
    if(!m)return 0;
    size_t *list=ARENA_ALLOC(scratch,m*sizeof *list);
    for(size_t c=0;c<nc;c++)if(candidate[c])list[count++]=c;
    AhbSplit *split=ARENA_CALLOC(scratch,m,sizeof *split);int total=(int)m,i=0;
#pragma omp parallel for schedule(dynamic,1) num_threads(workers)
    for(i=0;i<total;i++){
        int t=0;
#ifdef _OPENMP
        t=omp_get_thread_num();
#endif
        /* No candidate starts after the leaf repairs' share; each one's own
         * allowance ends there too. On PHerc0826 10^3 (r62) the split phase
         * took 2,318 s of 1,800, 797 candidates mostly at the 60 s cap, and
         * no merge round ran. */
        double left=ahb_stop_requested()?0:deadline-ves_clock_sec();
        if(left<=0)continue;
        ahb_split_one_for(run->charts+list[i],pool[t],fmin(ASM_REPAIR_HIERARCHY_SPLIT_SEC,left),split+i);
    }
    size_t n=0;
    for(size_t k=0;k<m;k++){
        const AsmChart *ch=run->charts+list[k];
        if(fprintf(ledger,"%zu,%zu,%.17g,%d,%zu,%.17g,%.6f\n",list[k],ch->nf,ch->area3d,split[k].ok,split[k].pieces,
            split[k].certified_area,split[k].seconds)<0)return SIZE_MAX;
    }
    for(size_t k=0;k<m;k++)n+=split[k].ok!=0;
    *appended=ahb_split_apply_all(run,list,m,split,arena,split_charts);
    return n;
}

static int ahb_open_ledgers(AhbState *s,const char *dir)
{
    char path[2048];
    snprintf(path,sizeof path,"%s/hierarchy_merges.csv",dir);s->ledger=fopen(path,"wb");if(!s->ledger)return -1;
    if(fputs("attempt,left,right,anchor,core,anchor_charts,core_charts,interface_relations,reflected,levels,band_charts,"
        "rigid_conflicts,best_conflicts,rigid_parent_area,best_parent_area,larger_child_area,accepted,reason,parent,remnants,"
        "ejected,ejected_area,rigid_violation,best_violation,best_contact_area,seconds,solve_deadline_limited,retryable,"
        "survey_seconds,local_charts,local_faces,round,refit,stalled,released_seams,rigid_contact_area,rigid_contact_pairs,discarded_seconds,source_layer_conflicts,source_loss_lower_bound,"
        "widened,contact_edges,contact_seam,contact_wall,contact_duplicate,contact_other,contact_centroid_p50\n",s->ledger)<0)return -1;
    snprintf(path,sizeof path,"%s/hierarchy_ejected.csv",dir);s->ejections=fopen(path,"wb");if(!s->ejections)return -1;
    if(fputs("attempt,chart,side,source_area\n",s->ejections)<0)return -1;
    /* (2026-11-02, hybrid re-flatten) one row per attempt that ran a re-flatten; empty with the switch off */
    snprintf(path,sizeof path,"%s/hierarchy_reflatten.csv",dir);s->reflatten_ledger=fopen(path,"wb");if(!s->reflatten_ledger)return -1;
    return fputs("attempt,anchor,core,budget_level,mode,reseed,levels,widened,band_charts,field_faces,held_charts,rows,seeded,iterations,"
        "violation_before,violation_after,failing_seams,charts_outside_metric,rigid_conflicts,best_conflicts,work_expired,pace_stopped,"
        "qualified_stop,ordinary_certificate,evaluations,factorizations,work,seconds,adopted,stacked,outcome\n",s->reflatten_ledger)<0?-1:0;
}

static void ahb_close_ledgers(AhbState *s,int *okay)
{
    if(s->ledger && fclose(s->ledger))*okay=0;
    if(s->ejections && fclose(s->ejections))*okay=0;
    if(s->reflatten_ledger && fclose(s->reflatten_ledger))*okay=0;
    s->ledger=s->ejections=s->reflatten_ledger=NULL;
}

/* total_seconds covers the whole case, as for the aligned regional case:
 * the reduction ends where that case's growth ends, component joins end at
 * the finalize reserve, and packing, storage and the audit use the reserve.
 * Both the reserve and the join window grow with the source's face count.
 * A fresh pass either clears placement exactly as the regional cases do
 * (leaves start from intrinsic maps) or keeps each chart's certified shape
 * from a qualified checkpoint. A hierarchy_state.asr input always resumes. */
/* The case's deadlines. The finalize reserve and the join window grow with
 * the source (ASM_REPAIR_HIERARCHY_FINALIZE_SEC_PER_MFACE, _JOIN_SEC_PER_MFACE);
 * the join window is also at least ASM_REPAIR_HIERARCHY_JOIN_SHARE of the
 * work before the reserve. Phase 1 hands over early only when a round accepts
 * under a quarter of its plans, so a dense box that keeps accepting left the
 * join phase its minimum window (PHerc0343_c 10^3 r58: reduction 1,347 s,
 * joins 147 s of 1,800 s; PHerc0139 10^3 r58 handed over at 54% of the work
 * and joined for about 650 s). */
static void ahb_deadlines(double started,double seconds,double mfaces,double *reduce_deadline,double *join_deadline)
{
    double reduce=acf_growth_deadline(started,seconds),join=started+seconds-ASM_REPAIR_SEQUENCE_FINALIZE_SEC;
    double window=join-reduce,reserve=fmax(ASM_REPAIR_SEQUENCE_FINALIZE_SEC,ASM_REPAIR_HIERARCHY_FINALIZE_SEC_PER_MFACE*mfaces);
    window=fmax(window,ASM_REPAIR_HIERARCHY_JOIN_SEC_PER_MFACE*mfaces);
    window=fmax(window,ASM_REPAIR_HIERARCHY_JOIN_SHARE*(seconds-reserve));
    *join_deadline=started+seconds-reserve;*reduce_deadline=*join_deadline-window;
}

static void ahb_work_deadlines(double started,double seconds,double mfaces,double *reduce_deadline,double *join_deadline)
{
    double reserve=fmax(ASM_REPAIR_SEQUENCE_FINALIZE_SEC,ASM_REPAIR_HIERARCHY_FINALIZE_SEC_PER_MFACE*mfaces);
    ahb_deadlines(started,seconds+reserve,mfaces,reduce_deadline,join_deadline);
    *reduce_deadline=fmax(started,*reduce_deadline);
}

/* Layer-cut drops of an inventory written before ASM_REL_LAYER_CUT existed
 * (asm_r51, and e21 inventories): the ledger stage2b_layer_cut.csv beside the
 * input (pass,relation,a,b,...) names them. A row counts only when its
 * relation exists, joins the same two charts and is DROPPED. Returns -1 when
 * there is no ledger. */
typedef struct AhbLedger { size_t rows, marked, mismatched; } AhbLedger;
static int ahb_layer_cut_ledger(AsmRun *run,const char *input,AhbLedger *st)
{
    memset(st,0,sizeof *st);
    char path[2048];size_t n=strlen(input);
    if(n+32>=sizeof path)return -1;
    memcpy(path,input,n+1);
    char *cut=NULL;for(char *p=path;*p;p++)if(*p=='/' || *p=='\\')cut=p;
    if(cut)cut[1]=0;else path[0]=0;
    strcat(path,"stage2b_layer_cut.csv");
    FILE *f=fopen(path,"rb");if(!f)return -1;
    char line[512];int first=1;
    while(fgets(line,sizeof line,f)){
        if(first){first=0;if(!strncmp(line,"pass,",5))continue;}
        int pass=0,rel=-1,a=-1,b=-1;
        if(sscanf(line,"%d,%d,%d,%d",&pass,&rel,&a,&b)!=4)continue;
        st->rows++;
        if(rel<0 || (size_t)rel>=run->n_rels){st->mismatched++;continue;}
        AsmRelation *r=run->rels+rel;
        if(r->a!=a || r->b!=b || !(r->flags&ASM_REL_DROPPED)){st->mismatched++;continue;}
        if(!(r->flags&ASM_REL_LAYER_CUT)){r->flags|=ASM_REL_LAYER_CUT;st->marked++;}
    }
    fclose(f);return 0;
}

/* <the input's directory>/<name>; -1 when it does not fit */
static int ahb_sibling_path(const char *input,const char *name,char *out,size_t cap)
{
    size_t n=strlen(input),m=strlen(name);
    if(n+m+1>cap)return -1;
    memcpy(out,input,n+1);
    char *cut=NULL;for(char *p=out;*p;p++)if(*p=='/' || *p=='\\')cut=p;
    if(cut)cut[1]=0;else out[0]=0;
    strcat(out,name);return 0;
}

#include "asm_repair_batches.inc"

#include "asm_repair_hierarchy_incumbent.inc"

/* Whether a bottom-up run keeps its pre-join checkpoint hierarchy_state.asr (ASM_REPAIR_KEEP_STATE): always when asked to,
 * and whenever the run may still be resumed or reused -- not converged, stopped by file, checkpoint-only, batch-preparing. */
static int ahb_keep_state(int keep,int converged,int stopped,int checkpoint_only,int batch_prepare)
{
    return keep || !converged || stopped || checkpoint_only || batch_prepare;
}

static int ahb_case(const char *input,const char *dir,double seconds,double minimum,int workers,int keep_shapes,int checkpoint_only,int resume_work,int batch_prepare)
{
    if(!input || !dir || !(seconds>(resume_work?0:ASM_REPAIR_SEQUENCE_FINALIZE_SEC)) || !isfinite(seconds) || !(minimum>0) || !isfinite(minimum))return -1;
    if(workers<1 || workers>64)return -1;
    ahb_leaf_work_budget=1;                  /* (2026-11-02) leaf recoveries and cut leaves bounded by work, like corrections */
    ahb_stop_arm(dir);                       /* a stop file counts from the case's start, input read included */
    double started=ves_clock_sec(),reduce_deadline=acf_growth_deadline(started,seconds),leaf_deadline=started;
    double join_deadline=started+seconds-ASM_REPAIR_SEQUENCE_FINALIZE_SEC;
    double source_mfaces=0,work_started=0,checkpoint_seconds=0;
    Arena_T arena=Arena_new(),scratch=Arena_new();AsmRun run={0};run.arena=arena;AhbState state={0};
    int rc=-1,resumed=0,okay=1,threads=1;FILE *leaves=NULL,*report=NULL;char path[2048];
    AhbFinish finish;memset(&finish,0,sizeof finish);size_t attempts_before=0,merges_before=0;
    Arena_T *cut_pool=NULL;int cut_pools=0;size_t cut_candidates=0,cut_opened=0,cut_obligations=0,cut_torn=0,admitted=0,admitted_kept=0;double cut_seconds=0;
    size_t split_candidates=0,split_charts=0,split_appended=0,split_kept=0;double split_seconds=0;
    AsmRecertStats recert;memset(&recert,0,sizeof recert);int recert_applied=0;
    AhbLedger cut_ledger;memset(&cut_ledger,0,sizeof cut_ledger);int ledger_status=0;size_t layer_cut_bits=0;
    AsmRegateStats regate;memset(&regate,0,sizeof regate);int regate_applied=0,regate_ledger=0;size_t regate_pairs=0;
    AsmWinding winding;memset(&winding,0,sizeof winding);AsmWindingStats wstats;memset(&wstats,0,sizeof wstats);int winding_status=2;size_t layer_cut_rejoined_start=0,crosswrap_rejoined_start=0;
    AhbHoldStats distortion_hold;memset(&distortion_hold,0,sizeof distortion_hold);
    uint8_t *source_has_uv=NULL;int indexed_prepare=batch_prepare && !ASM_REPAIR_HIERARCHY_RECON_REGATE;
    if(batch_prepare){hbm_path(path,dir,"source.asri");
        if(indexed_prepare?AsmStore_index_only(input,path,&run,&source_has_uv):AsmStore_read_and_index(input,path,&run))goto done;}
    else if(AsmStore_read_run(input,&run))goto done;
    if(!run.continuity_ready)goto done;
    if(ASM_REPAIR_HIERARCHY_LAYER_CUT_GUARD && !keep_shapes && !run.repair_resume_size){
        /* the sole-link rule must know the layer cut's drops: from the
         * inventory's bits, else (an inventory written before the bit) from
         * its ledger. A checkpoint keeps the flags it was built with. */
        for(size_t i=0;i<run.n_rels;i++)layer_cut_bits+=(run.rels[i].flags&ASM_REL_LAYER_CUT)!=0;
        if(layer_cut_bits)fprintf(stderr,"[bottom up] layer-cut guard: %zu layer-cut drops recorded by the inventory\n",layer_cut_bits);
        else{
            ledger_status=ahb_layer_cut_ledger(&run,input,&cut_ledger)?-1:1;
            if(ledger_status<0)fprintf(stderr,"[bottom up] layer-cut guard: no stage2b_layer_cut.csv beside the inventory; the sole-link rule cannot tell the layer cut's drops from others\n");
            else fprintf(stderr,"[bottom up] layer-cut guard: %zu of %zu ledger drops marked (%zu ledger rows do not match the inventory)\n",
                cut_ledger.marked,cut_ledger.rows,cut_ledger.mismatched);
        }
    }
    if(ASM_REPAIR_HIERARCHY_SOURCE_RECERT && !keep_shapes && !run.repair_resume_size){
        /* An inventory (no hierarchy checkpoint, not a kept-shape pass): relate
         * joins whose source run the absolute run limits lost are re-tested with
         * the edge-scaled order (AsmBoundary_recertify_sources), so they become
         * required joins rather than slits inside pieces. A checkpoint keeps the
         * flags it was built with. */
        if(indexed_prepare?hbm_recertify(input,dir,scratch,&run,&recert):AsmBoundary_recertify_sources(scratch,&run,ASM_SWITCH_OFF,&recert))goto done;
        recert_applied=1;
        fprintf(stderr,"[bottom up] source re-certification (edge-scaled boundary runs): %zu of %zu run-less relate joins gained a source run (%zu switched off by the continuity stage only)\n",
            recert.gained,recert.tested,recert.unswitched);
    }
    if(ASM_REPAIR_HIERARCHY_RECON_REGATE && !keep_shapes && !run.repair_resume_size){
        /* An inventory: every reconstructed source hypothesis gets relate's
         * verdict. A pair relate measured and rejected (its stage2_pairs.csv
         * beside the inventory) is withdrawn; the rest face relate's own gates
         * on their own samples (AsmRelate_regate_reconstructed). A checkpoint
         * keeps the flags it was built with. */
        char pairs[2048];int64_t *rejected=NULL;size_t n_rejected=0;
        if(ahb_sibling_path(input,"stage2_pairs.csv",pairs,sizeof pairs))regate_ledger=-1;
        else regate_ledger=AsmRelate_read_rejected(scratch,pairs,&rejected,&n_rejected);
        regate_pairs=regate_ledger==0?n_rejected:0;
        snprintf(path,sizeof path,"%s/bottom_up_recon_regate.csv",dir);
        FILE *table=fopen(path,"wb");
        int status=AsmRelate_regate_reconstructed(scratch,&run,regate_ledger==0?rejected:NULL,regate_pairs,table,&regate);
        if(table && fclose(table))status=-1;
        if(status)goto done;
        regate_applied=1;
        fprintf(stderr,"[bottom up] reconstruction re-gate: %zu reconstructed source hypotheses; withdrawn %zu whose pair relate rejected (%s, %zu rejected pairs) "
            "and %zu failing relate's rigid/length gates; %zu cross-wrap vetoes; kept %zu accepted, %zu isometry-weak, %zu short, %zu untestable "
            "(%zu of the withdrawn and vetoed were required)\n",
            regate.reconstructed,regate.relate_rejected,regate_ledger==0?"stage2_pairs.csv":regate_ledger>0?"no stage2_pairs.csv beside the inventory":"stage2_pairs.csv unreadable",
            regate_pairs,regate.gate_rejected,regate.crosswrap,regate.accepted,regate.iso_weak,regate.short_kept,regate.untestable,regate.required_cleared);
    }
    if(batch_prepare){
        if(run.repair_resume_size){fprintf(stderr,"[assembly plan] expected an inventory, not a hierarchy\n");goto done;}
        if(ASM_REPAIR_HIERARCHY_STACKED_LAYERS){
            /* (2026-11-05) every later batch step reads the certificate's hits through this plan's record */
            char hits[2048];int found=AsmWinding_hits_resolve(input,hits,sizeof hits);
            if(found!=0 && !AsmWinding_hits_missing_allowed("assembly plan",input))goto done;
            ves_mkdir(dir);if(AsmWinding_hits_record(dir,found==0?hits:NULL))goto done;
        }
        rc=hbm_plan_metadata(&run,dir,source_has_uv);goto done;
    }
    if(ahb_init(&state,&run,arena))goto done;
    state.workers=(size_t)workers;
    {   /* The finalize reserve and the finisher's window grow with the source:
         * the aligned 21^3 tail (pack, store, audit) took 1,484 s against a
         * 170 s reserve, 2.02 s per source Mface; the finisher took 1.8 s per
         * Mface at 10^3; the bottom-up 21^3 tail took 2.73 s per Mface.
         * PHerc0139 10^3 (53 Mfaces) keeps the fixed windows; PHerc1447 10^3
         * (87 Mfaces) gets a 261 s reserve and a 174 s window. */
        size_t faces=0;for(size_t c=0;c<run.n_charts;c++)faces+=run.charts[c].nf;
        source_mfaces=(double)faces/1e6;
        ahb_deadlines(started,seconds,(double)faces/1e6,&reduce_deadline,&join_deadline);
        leaf_deadline=started+ASM_REPAIR_HIERARCHY_LEAF_REPAIR_SHARE*(join_deadline-started);
    }
    resumed=ahb_load(&state);if(resumed<0){fprintf(stderr,"[bottom up] stale or invalid hierarchy checkpoint\n");goto done;}
    if(state.preserve_roots && !keep_shapes && !resumed){
        fprintf(stderr,"[bottom up] connected-piece recovery requires a kept-shape checkpoint\n");goto done;
    }
    if(resume_work && !resumed){fprintf(stderr,"[bottom up] a fresh work budget requires a saved hierarchy, not an inventory\n");goto done;}
    ves_mkdir(dir);threads=AsmField_threads(ASM_REGION_REFINE_CONTACT_THREADS);
    fprintf(stderr,"[bottom up] graceful stop: create %s/%s to finalize the state reached (saved as %s for resuming)\n",
        dir,ASM_REPAIR_STOP_FILE,ASM_REPAIR_STOP_CHECKPOINT);
    attempts_before=state.attempts;merges_before=state.merges;
    if(!resumed){
        /* A kept-shape pass protects what its input checkpoint had certified. */
        if(keep_shapes)for(size_t c=0;c<run.n_charts;c++)state.incumbent[c]=(uint8_t)AsmChart_registered(run.charts+c);
        else apf_clear_placement(&run);
        /* Legacy extras (EXTRAS alone: charts the global pose solve routed
         * out for contradicting it) enter as ordinary leaves; the certificate
         * judges them as it judges every chart (ASM_REPAIR_HIERARCHY_ADMIT_EXTRAS). */
        uint8_t *admit=ARENA_CALLOC(scratch,run.n_charts?run.n_charts:1,1);
        if(ASM_REPAIR_HIERARCHY_ADMIT_EXTRAS)for(size_t c=0;c<run.n_charts;c++){
            AsmChart *ch=run.charts+c;
            if((ch->flags&(ASM_CHART_EXCLUDED_MASK|ASM_CHART_HANDLE))!=ASM_CHART_EXTRAS || !ch->uv)continue;
            ch->flags&=~(uint32_t)ASM_CHART_EXTRAS;admit[c]=1;admitted++;
        }
        snprintf(path,sizeof path,"%s/hierarchy_leaves.csv",dir);leaves=fopen(path,"wb");if(!leaves)goto done;
        if(fputs("chart,source_area,kept,reason\n",leaves)<0)goto done;
        /* Leaves are independent: certify them on `workers` threads into
         * buffers allocated here, then register them in chart order. */
        size_t nc=run.n_charts;
        double **uv=ARENA_CALLOC(scratch,nc?nc:1,sizeof *uv);const char **why=ARENA_ALLOC(scratch,(nc?nc:1)*sizeof *why);
        uint8_t *kept=ARENA_CALLOC(scratch,nc?nc:1,1);
        for(size_t c=0;c<nc;c++){
            why[c]="excluded_source_chart";
            if(AsmChart_in_layout(run.charts+c))uv[c]=ARENA_ALLOC(arena,2*(run.charts[c].nv?run.charts[c].nv:1)*sizeof **uv);
        }
        Arena_T *pool=ARENA_ALLOC(scratch,(size_t)workers*sizeof *pool);
        for(int t=0;t<workers;t++)pool[t]=Arena_new_sized((size_t)1<<22);
        int total=(int)nc,i=0;
#pragma omp parallel for schedule(dynamic,8) num_threads(workers)
        for(i=0;i<total;i++){
            int t=0;
#ifdef _OPENMP
            t=omp_get_thread_num();
#endif
            size_t c=(size_t)i;if(!uv[c])continue;
            if(state.preserve_roots && state.incumbent[c]){
                for(size_t v=0;v<run.charts[c].nv;v++)AsmChart_point(run.charts+c,v,uv[c]+2*v);
                kept[c]=1;why[c]="incumbent_piece_pending_certificate";continue;
            }
            Arena_Mark mark=Arena_save(pool[t]);
            kept[c]=(uint8_t)ahb_leaf_certify(&state,pool[t],c,uv[c],why+c);
            Arena_restore(pool[t],mark);
        }
        for(int t=0;t<workers;t++)Arena_dispose(pool+t);
        {   /* Charts whose source needs a cut are opened before the hierarchy
             * indexes the run (ahb_cut_leaves); the state is rebuilt over the
             * spliced run and each opened chart is certified as a leaf. */
            double cut_started=ves_clock_sec();
            uint8_t *candidate=ARENA_CALLOC(scratch,nc?nc:1,1),*opened=ARENA_CALLOC(scratch,nc?nc:1,1);
            for(size_t c=0;c<nc;c++){
                candidate[c]=(uint8_t)(!kept[c] && !state.incumbent[c] && !strcmp(why[c],"leaf_needs_cut"));
                cut_candidates+=candidate[c];
            }
            snprintf(path,sizeof path,"%s/hierarchy_cut_leaves.csv",dir);FILE *cuts=fopen(path,"wb");if(!cuts)goto done;
            int cut_io=fputs("chart,faces,source_area,relations,opened,torn,cut_obligations,reason,seconds\n",cuts)>=0;
            cut_pool=ARENA_ALLOC(arena,(size_t)workers*sizeof *cut_pool);
            for(;cut_pools<workers;cut_pools++)cut_pool[cut_pools]=Arena_new_sized((size_t)1<<22);
            cut_opened=cut_io?ahb_cut_leaves(&run,arena,scratch,candidate,cut_pool,workers,leaf_deadline,opened,cuts,&cut_obligations,&cut_torn):SIZE_MAX;
            if(fclose(cuts))cut_io=0;
            if(!cut_io || cut_opened==SIZE_MAX)goto done;
            if(cut_opened){
                if(ahb_init(&state,&run,arena))goto done;
                state.workers=(size_t)workers;
                if(keep_shapes)for(size_t c=0;c<nc;c++)state.incumbent[c]=(uint8_t)AsmChart_registered(run.charts+c);
                Arena_T one=Arena_new_sized((size_t)1<<22);
                for(size_t c=0;c<nc;c++)if(opened[c]){
                    uv[c]=ARENA_ALLOC(arena,2*run.charts[c].nv*sizeof **uv);
                    Arena_Mark mark=Arena_save(one);kept[c]=(uint8_t)ahb_leaf_certify(&state,one,c,uv[c],why+c);Arena_restore(one,mark);
                    if(kept[c])why[c]="certified_cut_leaf";
                }
                Arena_dispose(&one);
            }
            cut_seconds=ves_clock_sec()-cut_started;
            if(cut_candidates)fprintf(stderr,"[bottom up] cut leaves: %zu of %zu charts whose source needs a cut opened (%zu with torn cuts; %zu cut seams) in %.1f s\n",
                cut_opened,cut_candidates,cut_torn,cut_obligations,cut_seconds);
        }
        if(ASM_REPAIR_HIERARCHY_SPLIT_LEAVES){
            /* Charts that no recovery or cut certifies are split last
             * (ahb_split_leaves); the state is rebuilt over the new charts and
             * every certified piece is certified as a leaf. */
            double split_started=ves_clock_sec();
            uint8_t *candidate=ARENA_CALLOC(scratch,nc?nc:1,1),*splitted=ARENA_CALLOC(scratch,nc?nc:1,1);
            for(size_t c=0;c<nc;c++){
                candidate[c]=(uint8_t)(!kept[c] && !state.incumbent[c] && AsmChart_in_layout(run.charts+c) &&
                    (!strcmp(why[c],"leaf_needs_cut") || !strcmp(why[c],"leaf_original_metric")));
                split_candidates+=candidate[c];
            }
            if(split_candidates){
                snprintf(path,sizeof path,"%s/hierarchy_split_leaves.csv",dir);FILE *ledger=fopen(path,"wb");if(!ledger)goto done;
                int split_io=fputs("chart,faces,source_area,split,pieces,certified_area,seconds\n",ledger)>=0;
                if(!cut_pool){cut_pool=ARENA_ALLOC(arena,(size_t)workers*sizeof *cut_pool);}
                for(;cut_pools<workers;cut_pools++)cut_pool[cut_pools]=Arena_new_sized((size_t)1<<22);
                split_charts=split_io?ahb_split_leaves(&run,arena,scratch,candidate,cut_pool,workers,leaf_deadline,ledger,&split_appended,splitted):SIZE_MAX;
                if(fclose(ledger))split_io=0;
                if(!split_io || split_charts==SIZE_MAX)goto done;
                if(split_charts){
                    size_t grown=run.n_charts;
                    double **uv2=ARENA_CALLOC(scratch,grown,sizeof *uv2);const char **why2=ARENA_ALLOC(scratch,grown*sizeof *why2);
                    uint8_t *kept2=ARENA_CALLOC(scratch,grown,1),*admit2=ARENA_CALLOC(scratch,grown,1);
                    memcpy(uv2,uv,nc*sizeof *uv2);memcpy(why2,why,nc*sizeof *why2);memcpy(kept2,kept,nc);memcpy(admit2,admit,nc);
                    for(size_t c=nc;c<grown;c++)why2[c]="excluded_source_chart";
                    size_t before=nc;uv=uv2;why=why2;kept=kept2;admit=admit2;nc=grown;
                    if(ahb_init(&state,&run,arena))goto done;
                    state.workers=(size_t)workers;
                    if(keep_shapes)for(size_t c=0;c<nc;c++)state.incumbent[c]=(uint8_t)AsmChart_registered(run.charts+c);
                    Arena_T one=Arena_new_sized((size_t)1<<22);
                    for(size_t c=0;c<nc;c++){
                        if(c<before && !splitted[c])continue;
                        if(!AsmChart_in_layout(run.charts+c)){why[c]="split_remainder";kept[c]=0;continue;}
                        uv[c]=ARENA_ALLOC(arena,2*(run.charts[c].nv?run.charts[c].nv:1)*sizeof **uv);
                        Arena_Mark mark=Arena_save(one);kept[c]=(uint8_t)ahb_leaf_certify(&state,one,c,uv[c],why+c);Arena_restore(one,mark);
                        if(kept[c]){why[c]="certified_split_leaf";split_kept++;}
                    }
                    Arena_dispose(&one);
                }
            }
            split_seconds=ves_clock_sec()-split_started;
            if(split_candidates)fprintf(stderr,"[bottom up] split leaves: %zu of %zu uncertified charts split into %zu certified pieces (%zu charts appended) in %.1f s\n",
                split_charts,split_candidates,split_kept,split_appended,split_seconds);
        }
        for(size_t c=0;c<nc;c++){
            if(admit[c]){if(kept[c]){why[c]="certified_admitted_extras";admitted_kept++;}else run.charts[c].flags|=ASM_CHART_EXTRAS;}
            if(kept[c])ahb_leaf_register(&state,c,uv[c]);else ahb_unregister(run.charts+c);
            if(fprintf(leaves,"%zu,%.17g,%d,%s\n",c,run.charts[c].area3d,kept[c],why[c])<0)goto done;
        }
        if(fclose(leaves)){leaves=NULL;goto done;}leaves=NULL;
        if(state.preserve_roots && ahb_seed_incumbent_roots(&state,scratch))goto done;
    }
    fprintf(stderr,"[bottom up] %zu certified leaves, %zu active roots, %s; reduction until %.1f s, joins until %.1f s of %.1f s\n",
        state.leaves,state.roots,resumed?"resumed":state.preserve_roots?"certified connected pieces kept":keep_shapes?"fresh frames, certified chart shapes kept":"fresh frames from intrinsic maps",
        reduce_deadline-started,join_deadline-started,seconds);
    if(ASM_REPAIR_HIERARCHY_STACKED_LAYERS){
        /* the stacked-layer certificate's tables, over the charts the reduction will merge (split leaves included).
         * (2026-11-05) Relate's layer hits sit beside the inventory; a resumed checkpoint finds them through the run's
         * stage2_layer_hits.path record, and a case that finds neither refuses (vesuvius-c-61's worker resume ran without
         * them: no 3-D judgement of its unions, and no restoration either) */
        char hits[2048];int found=AsmWinding_hits_resolve(input,hits,sizeof hits);
        if(found!=0){if(!AsmWinding_hits_missing_allowed("bottom up",input))goto done;winding_status=1;}
        else winding_status=AsmWinding_build(arena,&run,hits,&winding,&wstats);
        if(winding_status<0)goto done;
        if(AsmWinding_hits_record(dir,found==0?hits:NULL))goto done;
        if(!winding_status && wstats.pairs_valid)state.winding=&winding;
        if(state.winding)fprintf(stderr,"[bottom up] stacked-layer certificate: %zu layer pairs (%zu walls) from %zu hits, %zu of %zu relations carry a crossing, "
            "axis (z,y,x) %.3f %.3f %.3f, %.1f s\n",wstats.pairs_valid,wstats.pairs_wall,wstats.hits,wstats.rels_valid,run.n_rels,
            winding.axis[0],winding.axis[1],winding.axis[2],wstats.seconds);
        else fprintf(stderr,"[bottom up] stacked-layer certificate: off (no stage2_layer_hits.csv beside the input, or no usable pair)\n");
    }
    if(ahb_env_switch("VES_ASSEMBLY_SOURCE_REJOIN",0) && (!state.winding || !ASM_WINDING_EJECT)){
        fprintf(stderr,"[bottom up] requested source recovery needs the complete stacked-layer certificate\n");goto done;
    }
    if((ASM_REPAIR_HIERARCHY_LAYER_CUT_REJOIN_START || ASM_REPAIR_HIERARCHY_CROSSWRAP_REJOIN_START) && state.winding && ASM_WINDING_EJECT && !resumed){
        /* the layer cut localizes a fusion by the largest chart-centroid radius
         * step on a witness path; on steep sheets that picks true continuations
         * (PHerc1203 z-tall piece 997: one witness cut three in turn, and the
         * contact it witnessed stayed in the piece). Relate's unimodality gate
         * vetoes seams whose pairwise rotations disagree (z-tall region 700:
         * 514 of them left open inside the piece). The certificate judges the
         * actual unions, so these become obligations from the start. */
        layer_cut_rejoined_start=ahb_rejoin_start(&run,ASM_REPAIR_HIERARCHY_LAYER_CUT_REJOIN_START,
                                                  ASM_REPAIR_HIERARCHY_CROSSWRAP_REJOIN_START,&crosswrap_rejoined_start);
        if(layer_cut_rejoined_start || crosswrap_rejoined_start)ahb_index(&state);
        fprintf(stderr,"[bottom up] soft seams from the start: %zu layer-cut drops and %zu cross-wrap vetoes made required under the stacked-layer certificate\n",
            layer_cut_rejoined_start,crosswrap_rejoined_start);
    }
    /* (2026-11-04) seams relate vetoed only on its flattening comparisons, but continuous in 3-D, are held like accepted
     * ones; the stacked-layer certificate judges their unions (ASM_REPAIR_HIERARCHY_HOLD_DISTORTION_VETOES) */
    if(!resumed)ahb_hold_distortion_start(&state,&run,0,&distortion_hold);
    if(ahb_open_ledgers(&state,dir))goto done;
    if(resume_work){
        work_started=ves_clock_sec();
        ahb_work_deadlines(work_started,seconds,source_mfaces,&reduce_deadline,&join_deadline);
        fprintf(stderr,"[bottom up] fresh work budget %.1f s after loading/certification; reduction %.1f s, then joins; checkpoint I/O excluded\n",
            seconds,reduce_deadline-work_started);
    }
    state.no_escalate=ASM_REPAIR_HIERARCHY_JOIN_PHASE;
    if(ahb_reduce(&state,reduce_deadline))goto done;
    int reduction_end=state.end_reason,join_end=AHB_END_NONE;
    double reduced=ves_clock_sec();
    /* The checkpoint holds the reduction over required seams only. */
    fprintf(stderr,"[bottom up] saving pre-join hierarchy checkpoint\n");
    if(ahb_save(&state))goto done;
    snprintf(path,sizeof path,"%s/hierarchy_state.asr",dir);if(AsmStore_write_run(path,&run))goto done;
    checkpoint_seconds=ves_clock_sec()-reduced;
    if(resume_work)join_deadline+=checkpoint_seconds;
    fprintf(stderr,"[bottom up] pre-join checkpoint complete in %.1f s; %.1f s remain for joins\n",checkpoint_seconds,fmax(0,join_deadline-ves_clock_sec()));
    AsmRelation *base=ARENA_ALLOC(scratch,(run.n_rels?run.n_rels:1)*sizeof *base);
    if(run.n_rels)memcpy(base,run.rels,run.n_rels*sizeof *base);
    size_t merges_reduced=state.merges,attempts_reduced=state.attempts,marked=0;double join_phase=0;
    if(ASM_REPAIR_HIERARCHY_JOIN_PHASE){
        double join_started=ves_clock_sec();size_t sole=0;marked=ahb_join_prepare(&state,&sole);
        fprintf(stderr,"[bottom up] join phase: %zu optional source seams between roots made required (%zu dropped seams as sole links), until %.1f s\n",
            marked,sole,join_deadline-started);
        if(ahb_reduce(&state,join_deadline))goto done;
        join_phase=ves_clock_sec()-join_started;join_end=state.end_reason;
    }
    /* A stop file (ASM_REPAIR_STOP_FILE): the state reached is saved for
     * resuming (ASM_REPAIR_STOP_CHECKPOINT; --bottom-up-case continues from it
     * as from hierarchy_state.asr) before it is finalized. */
    int stopped=ahb_stop_requested();double stop_seen=stopped?ahb_stop_seen_at-started:-1;
    if(stopped){
        /* (2026-11-05) The join phase's marks (ahb_join_prepare: optional source seams between roots made required) are
         * not resumable state: a resumed case reduces again, then prepares its own join phase. Saved with them, its
         * reduction merged through the join seams under reduction rules (0358 C4 stopped in round 4: 2.3x the
         * ejections, 2x the tears, 15 join attempts instead of 455). The stopped checkpoint keeps the pre-join
         * relations (base); merges the join phase made before the stop stay. */
        AsmRelation *joined=run.rels;run.rels=base;
        int failed=ahb_save(&state);   /* the hierarchy's key covers the relations it is saved with */
        snprintf(path,sizeof path,"%s/%s",dir,ASM_REPAIR_STOP_CHECKPOINT);if(!failed)failed=AsmStore_write_run(path,&run);
        run.rels=joined;
        if(!failed)failed=ahb_save(&state);   /* the finalization below keeps the joined relations' state, as before */
        if(failed)goto done;
        fprintf(stderr,"[bottom up] stopped by file %.1f s into the case: %zu merges, %zu active roots; resumable checkpoint %s\n",
            stop_seen,state.merges,state.roots,path);
    }
    ahb_close_ledgers(&state,&okay);if(!okay)goto done;
    if(ahb_write_ledgers(&state,dir))goto done;
    if(ahb_finish(&state,dir,join_deadline,base,!ASM_REPAIR_HIERARCHY_JOIN_PHASE,minimum,checkpoint_only,&finish))goto done;
    if(ASM_REPAIR_HIERARCHY_JOIN_PHASE){
        finish.joins=state.merges-merges_reduced;finish.join_attempts=state.attempts-attempts_reduced;finish.join_seconds=join_phase;
    }
    size_t terminal=0,retryable=0;double largest_root=0;
    for(size_t k=0;k<state.refusals;k++){if(state.refusal[k].terminal)terminal++;else retryable++;}
    for(size_t n=0;n<state.nodes;n++)if(ahb_active(&state,n) && state.node[n].area>largest_root)largest_root=state.node[n].area;
    /* Converged: the reduction ended by exhausting its frontier (or by the
     * hand-over), and so did the join phase. Anything else -- a deadline, a
     * stop file -- leaves pairs unattempted, and consumers must not present it
     * as finished (region_job's assemble gate). */
    int reduction_complete=reduction_end==AHB_END_CONVERGED || reduction_end==AHB_END_HANDOVER;
    int converged=reduction_complete && (!ASM_REPAIR_HIERARCHY_JOIN_PHASE || join_end==AHB_END_CONVERGED);
    char stop_reason[48];
    if(converged)snprintf(stop_reason,sizeof stop_reason,"converged");
    else if(stopped)snprintf(stop_reason,sizeof stop_reason,"stop_file");
    else if(!reduction_complete)snprintf(stop_reason,sizeof stop_reason,"reduction_%s",ahb_end_name(reduction_end));
    else snprintf(stop_reason,sizeof stop_reason,"join_%s",ahb_end_name(join_end));
    double wall=ves_clock_sec()-started;
    double work_seconds=resume_work?reduced-work_started+finish.join_seconds:wall;
    double attempt_work=state.accepted_work+state.refused_work+state.discarded_work;
    double unproductive=attempt_work>0?(state.refused_work+state.discarded_work)/attempt_work:0;
    /* A finished run keeps its results, not its pre-join checkpoint (ASM_REPAIR_KEEP_STATE). */
    int keep_state=ahb_keep_state(ahb_env_switch("VES_ASSEMBLY_KEEP_STATE",ASM_REPAIR_KEEP_STATE),converged,stopped,
                                  checkpoint_only,batch_prepare);
    if(!keep_state){
        snprintf(path,sizeof path,"%s/hierarchy_state.asr",dir);
        if(remove(path)==0)fprintf(stderr,"[bottom up] finished: removed the pre-join checkpoint %s (VES_ASSEMBLY_KEEP_STATE=1 keeps it)\n",path);
        else keep_state=1;
    }
    snprintf(path,sizeof path,"%s/bottom_up.json",dir);report=fopen(path,"wb");if(!report)goto done;
    okay=fprintf(report,"{\"schema\":\"native-bottom-up-v2\",\"converged\":%s,\"stop_reason\":\"%s\",\"reduction_end\":\"%s\",\"join_end\":\"%s\","
        "\"widen_setting\":%d,\"widened_levels\":%zu,\"widened_accepts\":%zu,"
        "\"reflatten\":{\"mode\":%d,\"reseed\":%d,\"hops\":%zu,\"max_faces\":%zu,\"widen\":%d,\"tried\":%zu,\"adopted\":%zu,\"levels\":%zu,"
        "\"work_expired\":%zu,\"pace_stopped\":%zu,\"stacked\":%zu,\"work\":%.17g,\"seconds\":%.17g},\"layer_cut_rejoin\":%d,\"eject_duplicates\":%d,\"join_attempt_sec\":%.17g,"
        "\"contact_anatomy_refused\":{\"attempts\":%zu,\"edges\":%zu,\"seam\":%zu,\"wall\":%zu,\"duplicate\":%zu,\"other\":%zu},"
        "\"contact_anatomy_accepted\":{\"attempts\":%zu,\"edges\":%zu,\"seam\":%zu,\"wall\":%zu,\"duplicate\":%zu,\"other\":%zu},"
        "\"diagnostic_only\":true,\"preserve_connected_roots\":%s,\"resumed\":%s,\"leaf_shapes\":\"%s\",\"workers\":%d,"
        "\"checkpoint_only\":%s,\"budget_scope\":\"%s\",\"prejoin_checkpoint_seconds\":%.17g,\"work_seconds_this_pass\":%.17g,"
        "\"source_recert_applied\":%s,\"source_recert_tested\":%zu,\"source_recert_gained\":%zu,\"source_recert_unswitched\":%zu,"
        "\"layer_cut_inventory_bits\":%zu,\"layer_cut_ledger\":\"%s\",\"layer_cut_ledger_rows\":%zu,\"layer_cut_ledger_marked\":%zu,"
        "\"layer_cut_ledger_mismatched\":%zu,\"sole_links_withheld_layer_cut\":%zu,"
        "\"recon_regate_applied\":%s,\"recon_regate_ledger\":\"%s\",\"recon_regate_rejected_pairs\":%zu,\"recon_regate_judged\":%zu,"
        "\"recon_regate_withdrawn_relate_rejected\":%zu,\"recon_regate_withdrawn_gates\":%zu,\"recon_regate_crosswrap\":%zu,"
        "\"recon_regate_accepted\":%zu,\"recon_regate_iso_weak\":%zu,\"recon_regate_short\":%zu,\"recon_regate_untestable\":%zu,"
        "\"recon_regate_required_cleared\":%zu,"
        "\"stacked_layer_certificate\":%s,\"stacked_layer_pairs\":%zu,\"stacked_layer_walls\":%zu,\"stacked_layer_crossings\":%zu,"
        "\"refused_stacked_layers\":%zu,\"refused_winding_cycles\":%zu,\"refused_layer_loss_this_pass\":%zu,\"stacked_layer_plans\":%zu,\"layer_cut_rejoined_start\":%zu,\"crosswrap_rejoined_start\":%zu,"
        "\"distortion_vetoes_held_start\":%zu,\"distortion_vetoes_unimodality\":%zu,\"distortion_vetoes_isometry\":%zu,"
        "\"distortion_vetoes_no_source_run\":%zu,\"distortion_vetoes_apart_in_3d\":%zu,"
        "\"overlap_fix\":%d,\"stacked_refusals_deferred_to_3d\":%zu,"
        "\"leaves\":%zu,\"active_roots\":%zu,\"merges\":%zu,\"merges_this_pass\":%zu,\"attempts\":%zu,\"attempts_this_pass\":%zu,"
        "\"cut_leaf_candidates\":%zu,\"cut_leaves_opened\":%zu,\"cut_leaves_torn\":%zu,\"cut_obligations\":%zu,\"cut_seconds\":%.17g,"
        "\"tear_policy\":%s,\"torn_seams_between_pieces\":%zu,\"admitted_legacy_extras\":%zu,\"admitted_legacy_extras_certified\":%zu,"
        "\"split_leaf_candidates\":%zu,\"split_leaves\":%zu,\"split_charts_appended\":%zu,\"split_pieces_certified\":%zu,\"split_seconds\":%.17g,"
        "\"ejected_charts\":%zu,\"refusals_terminal\":%zu,\"refusals_retryable\":%zu,\"solve_deadline_limited_attempts\":%zu,\"stalled_corrections\":%zu,\"plans_skipped_without_news\":%zu,"
        "\"rounds_this_pass\":%zu,\"deferred_plans_this_pass\":%zu,\"commit_waves_this_pass\":%zu,\"corrections_this_pass\":%zu,\"widest_wave\":%zu,\"published_onto_successor\":%zu,\"surveys_taken_again\":%zu,\"single_pair_poses\":%zu,\"single_pair_rigid\":%zu,\"correction_budget_level\":%zu,"
        "\"largest_certified_root_area\":%.17g,\"finisher_join_attempts\":%zu,\"finisher_joins\":%zu,\"finisher_join_clusters\":%zu,\"join_phase_seams\":%zu,\"finisher_joins_reverted\":%zu,"
        "\"selection_cover_unregistered\":%zu,\"selection_region_unregistered\":%zu,"
        "\"reclose\":{\"enabled\":%s,\"roots\":%zu,\"solved\":%zu,\"accepted\":%zu,\"no_gain\":%zu,\"not_better\":%zu,\"contacts\":%zu,"
        "\"failed\":%zu,\"deadline\":%zu,\"accepted_tears_before\":%zu,\"accepted_tears_after\":%zu,"
        "\"accepted_kept_area_before\":%.17g,\"accepted_kept_area_after\":%.17g,\"seconds\":%.17g},"
        "\"presentation_reflected_components\":%zu,\"presentation_reflected_area\":%.17g,"
        "\"candidate_charts\":%zu,\"candidate_components\":%zu,\"candidate_area\":%.17g,\"minimum_recovered_region_area\":%.17g,"
        "\"total_budget_seconds\":%.17g,\"reduction_seconds\":%.17g,\"join_seconds\":%.17g,\"finalize_seconds\":%.17g,"
        "\"accepted_attempt_seconds_this_pass\":%.17g,\"refused_attempt_seconds_this_pass\":%.17g,\"discarded_attempt_seconds_this_pass\":%.17g,"
        "\"unproductive_attempt_fraction_this_pass\":%.17g,\"unproductive_attempt_fraction_target\":0.05,\"within_attempt_work_target\":%s,"
        "\"wall_seconds\":%.17g,\"within_total_budget\":%s,\"geometry_qualified\":%s,\"checkpoint_for_resume\":%s,"
        "\"stopped_by_file\":%s,\"stop_seen_seconds\":%.17g,\"stop_checkpoint\":%s}\n",
        converged?"true":"false",stop_reason,ahb_end_name(reduction_end),
        ASM_REPAIR_HIERARCHY_JOIN_PHASE?ahb_end_name(join_end):"off",
        state.widen,state.widened_levels,state.widened_accepts,
        state.reflatten_mode,state.reflatten_reseed,state.reflatten_hops,state.reflatten_max_faces,state.reflatten_widen,state.reflatten_tried,
        state.reflatten_adopted,state.reflatten_levels,state.reflatten_expired,state.reflatten_hopeless,state.reflatten_stacked,state.reflatten_work,state.reflatten_seconds,
        ahb_env_switch("VES_ASSEMBLY_LAYER_CUT_REJOIN",ASM_REPAIR_HIERARCHY_LAYER_CUT_REJOIN),state.duplicates,state.join_attempt_sec,
        state.contact_anatomy[0][5],state.contact_anatomy[0][0],state.contact_anatomy[0][1],state.contact_anatomy[0][2],
        state.contact_anatomy[0][3],state.contact_anatomy[0][4],
        state.contact_anatomy[1][5],state.contact_anatomy[1][0],state.contact_anatomy[1][1],state.contact_anatomy[1][2],
        state.contact_anatomy[1][3],state.contact_anatomy[1][4],
        state.preserve_roots?"true":"false",resumed?"true":"false",keep_shapes?"certified_checkpoint":"intrinsic",workers,
        checkpoint_only?"true":"false",resume_work?"reduction_and_joins":"whole_case",checkpoint_seconds,
        work_seconds,
        recert_applied?"true":"false",recert.tested,recert.gained,recert.unswitched,
        layer_cut_bits,ledger_status>0?"read":ledger_status<0?"missing":"not_needed",cut_ledger.rows,cut_ledger.marked,cut_ledger.mismatched,
        state.layer_cut_withheld,
        regate_applied?"true":"false",!regate_applied?"off":regate_ledger==0?"read":regate_ledger>0?"missing":"invalid",regate_pairs,
        regate.reconstructed,regate.relate_rejected,regate.gate_rejected,regate.crosswrap,regate.accepted,regate.iso_weak,regate.short_kept,
        regate.untestable,regate.required_cleared,
        state.winding?"true":"false",wstats.pairs_valid,wstats.pairs_wall,wstats.rels_valid,state.refused_stacked_layers,state.refused_winding_cycles,state.refused_layer_loss,state.stacked_layer_plans,layer_cut_rejoined_start,crosswrap_rejoined_start,
        distortion_hold.held,distortion_hold.unimodality,distortion_hold.isometry,distortion_hold.no_source_run,distortion_hold.apart_in_3d,
        state.overlap_fix,state.stacked_deferred,
        state.leaves,state.roots,state.merges,state.merges-merges_before,state.attempts,state.attempts-attempts_before,
        cut_candidates,cut_opened,cut_torn,cut_obligations,cut_seconds,
        ASM_REPAIR_HIERARCHY_TEARS?"true":"false",finish.torn_seams,admitted,admitted_kept,
        split_candidates,split_charts,split_appended,split_kept,split_seconds,
        state.ejected,terminal,retryable,state.limited,state.stalled,state.news_skipped,state.rounds,state.deferred,state.waves,state.corrections,state.widest,state.onto,state.resurveys,state.refits,state.refit_rigid,state.budget_level,largest_root,finish.join_attempts,finish.joins,finish.join_clusters,marked,finish.joins_reverted,
        finish.cover_unregistered,finish.region_unregistered,
        finish.reclose.enabled?"true":"false",finish.reclose.roots,finish.reclose.solved,finish.reclose.accepted,finish.reclose.no_gain,
        finish.reclose.not_better,finish.reclose.contacts,finish.reclose.failed,finish.reclose.deadline,finish.reclose.tears_before,
        finish.reclose.tears_after,finish.reclose.kept_area_before,finish.reclose.kept_area_after,finish.reclose.seconds,
        finish.reflected_components,finish.reflected_area,
        finish.kept_charts,finish.kept_components,finish.kept_area,minimum,
        seconds,reduced-(resume_work?work_started:started),finish.join_seconds,finish.finalize_seconds,
        state.accepted_work,state.refused_work,state.discarded_work,unproductive,attempt_work>0 && unproductive<=.05?"true":"false",
        wall,work_seconds<=seconds?"true":"false",
        finish.geometry_qualified?"true":"false",keep_state?"\"hierarchy_state.asr\"":"null",stopped?"true":"false",stop_seen,
        stopped?"\"" ASM_REPAIR_STOP_CHECKPOINT "\"":"null")>=0;
    if(fclose(report))okay=0;report=NULL;
    fprintf(stderr,"[bottom up] %zu roots, %zu merges (%zu this pass) in %zu rounds (%zu deferred plans), %zu ejected charts, "
        "%zu/%zu refusals final/retryable; finisher %zu joins of %zu (%zu reverted); candidate %zu charts in %zu pieces (%zu tears), qualified %s; wall %.1f s, budget used %.1f of %.1f s (%s)%s\n",
        state.roots,state.merges,state.merges-merges_before,state.rounds,state.deferred,state.ejected,terminal,retryable,finish.joins,finish.join_attempts,finish.joins_reverted,
        finish.kept_charts,finish.kept_components,finish.torn_seams,checkpoint_only?"deferred":finish.geometry_qualified?"yes":"no",wall,work_seconds,seconds,
        resume_work?"reduction and joins":"whole case",
        stopped?" (stopped by file)":"");
    fprintf(stderr,"[bottom up] converged: %s (%s; reduction ended: %s, join phase ended: %s)\n",converged?"yes":"NO",stop_reason,
        ahb_end_name(reduction_end),ASM_REPAIR_HIERARCHY_JOIN_PHASE?ahb_end_name(join_end):"off");
    if(state.held_no_eject){
        /* (2026-11-05) the held no-eject A/B's counts, beside bottom_up.json (which keeps the record's bytes when it is off) */
        snprintf(path,sizeof path,"%s/held_no_eject.json",dir);FILE *hf=fopen(path,"wb");
        if(!hf || fprintf(hf,"{\"schema\":\"held-no-eject-v1\",\"held_relations\":%zu,\"refused_held_interface\":%zu}\n",
                          distortion_hold.held,state.held_no_eject_refusals)<0)okay=0;
        if(hf && fclose(hf))okay=0;
        fprintf(stderr,"[bottom up] held no-eject: %zu merges resting on held distortion vetoes alone were refused instead of "
                "ejecting charts\n",state.held_no_eject_refusals);
    }
    if(okay)rc=0;
done:
    ahb_stop_disarm();
    if(leaves)fclose(leaves);if(report)fclose(report);ahb_close_ledgers(&state,&okay);
    AsmField_threads(threads);Arena_dispose(&scratch);
    for(int t=0;t<cut_pools;t++)Arena_dispose(cut_pool+t);
    Arena_dispose(&arena);return rc;
}

int AsmRepair_bottom_up_case(const char *input,const char *dir,double seconds,double minimum,int workers)
{return ahb_case(input,dir,seconds,minimum,workers,0,0,0,0);}

int AsmRepair_bottom_up_checkpoint_case(const char *input,const char *dir,double seconds,double minimum,int workers,int resume_work)
{return ahb_case(input,dir,seconds,minimum,workers,0,1,resume_work,0);}

int AsmRepair_bottom_up_repair_case(const char *input,const char *dir,double seconds,double minimum,int workers)
{return ahb_case(input,dir,seconds,minimum,workers,1,0,0,0);}

int AsmRepair_bottom_up_plan_case(const char *input,const char *dir)
{ves_mkdir(dir);int cached=hbm_cached_plan(input,dir);return cached?(cached>0?0:-1):ahb_case(input,dir,86400,1,1,0,1,0,1);}

/* Re-run one merge attempt of a saved hierarchy without changing it, and
 * write its best union state (both children registered, private frame) with
 * its conflict ledger for audit and native CT inspection. */
/* Diagnostic: split one chart of a checkpoint as the case would (ahb_split_one). */
int AsmRepair_split_leaf_case(const char *input,size_t chart,double seconds)
{
    Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;int rc=-1;
    if(!input || AsmStore_read_run(input,&run) || chart>=run.n_charts){Arena_dispose(&arena);return -1;}
    AhbSplit sp;ahb_split_one_for(run.charts+chart,arena,seconds>0?seconds:ASM_REPAIR_HIERARCHY_SPLIT_SEC,&sp);
    fprintf(stderr,"[split leaf] chart %zu: %zu faces, %.1f vox^2: %s, %zu pieces, %.1f vox^2 certified, %.1f s\n",
        chart,run.charts[chart].nf,sp.area,sp.ok?"split":"refused",sp.pieces,sp.certified_area,sp.seconds);
    rc=sp.ok?0:1;Arena_dispose(&arena);return rc;
}

/* Diagnostic (2026-10-12): one chart of an indexed checkpoint, read alone (no
 * whole-run load), through the split rescue (mode 0 or 1) and the tiling
 * probe (mode 0 or 2; AsmFlatten_tile_probe), each with `seconds` of wall
 * clock; one JSON line on stdout. Measures the crumpled-chart repair on real
 * charts (PHerc1218: 5,417 of 10,544 split candidates certified nothing). */
int AsmRepair_split_leaf_indexed_case(const char *source,const char *index_path,size_t chart,double seconds,
                                      size_t tile_faces,double cone_deg,int mode)
{
    Arena_T arena=Arena_new();int rc=-1;AsmChart ch;memset(&ch,0,sizeof ch);
    const AsmStoreIndex *index=AsmStore_open_index(arena,source,index_path);
    if(!index || AsmStore_index_chart(index,chart,arena,&ch) || !ch.xyz || !ch.faces){
        fprintf(stderr,"[split leaf] cannot read chart %zu of %s\n",chart,source);Arena_dispose(&arena);return -1;
    }
    AhbSplit sp;memset(&sp,0,sizeof sp);
    if(mode==0 || mode==1)ahb_split_one_for(&ch,arena,seconds,&sp);
    AsmTileProbe tp;memset(&tp,0,sizeof tp);
    double prof[ASM_FLATTEN_PROFILE_STEPS];AsmFlatten_profile_take(prof);
    if(mode!=1){   /* mode 0 or 2: tiles with cold unions; 3: tiles with warm unions */
        AsmFlatten_set_deadline(ves_clock_sec()+seconds);
        AsmFlatten_tile_probe(arena,ch.xyz,ch.nv,ch.faces,ch.nf,ASM_STRESS_BAND,ASM_FLATTEN_ITERS,tile_faces,64,
                              cos(cone_deg*3.14159265358979323846/180.0),mode>=3?2:1,&tp);
        AsmFlatten_set_deadline(0);
    }
    printf("{\"chart\":%zu,\"faces\":%zu,\"vertices\":%zu,\"rescue\":{\"ran\":%d,\"ok\":%d,\"pieces\":%zu,\"area\":%.9g,"
        "\"certified_area\":%.9g,\"seconds\":%.3f},\"tiles\":{\"ran\":%d,\"tile_faces\":%zu,\"cone_deg\":%.1f,\"tiles\":%zu,"
        "\"certified\":%zu,\"failed\":%zu,\"splits\":%zu,\"area\":%.9g,\"certified_area\":%.9g,\"seconds\":%.3f,"
        "\"tile_seconds\":%.3f,\"pieces\":%zu,\"union_attempts\":%zu,\"union_refused\":%zu,\"rounds\":%zu,"
        "\"largest_area\":%.9g,\"area_1k\":%.9g,\"area_10k\":%.9g,\"regrow_seconds\":%.3f,\"warm_seeded\":%zu,"
        "\"warm_averaged\":%zu,\"warm_folded\":%zu,\"local_unions\":%zu,\"tiles_projected\":%zu,\"stitch_accepted\":%zu,\"average_accepted\":%zu}}\n",
        chart,ch.nf,ch.nv,mode!=2,sp.ok,sp.pieces,sp.area,sp.certified_area,sp.seconds,mode!=1,tile_faces,cone_deg,
        tp.tiles,tp.certified_tiles,tp.failed_tiles,tp.splits,tp.area,tp.certified_area,tp.seconds,
        tp.tile_seconds,tp.pieces,tp.union_attempts,tp.union_refused,tp.rounds,tp.largest_area,tp.area_1k,tp.area_10k,
        tp.regrow_seconds,tp.warm_seeded,tp.warm_averaged,tp.warm_folded,tp.local_unions,tp.tiles_projected,tp.stitch_accepted,tp.average_accepted);
    /* the tile cut's step seconds (tiles: the cascade's steps; warm unions: seed = the stitch) */
    AsmFlatten_profile_take(prof);
    fprintf(stderr,"[split leaf] chart %zu steps:",chart);
    for(int k=0;k<ASM_FLATTEN_PROFILE_STEPS && k<AF_PROF_BAD_ARAP;k++)fprintf(stderr," %s %.3f",AsmFlatten_profile_name(k),prof[k]);
    fprintf(stderr,"\n");
    fflush(stdout);rc=0;Arena_dispose(&arena);return rc;
}

/* A minimum piece area applied to a finished proposal. Pieces are charts
 * joined by passing required seams, both ends registered, exactly as the
 * audit counts them; every piece under `minimum` is unregistered, and a tear
 * with a dropped side is cleared (a tear needs both sides kept). The finisher
 * applies its minimum only when it selects (ahb_select), so this equals a run
 * with the larger minimum on the same joins (the user's 2,000 vox^2 for
 * PHerc0139 10^3, 2026-09-28). */
typedef struct AhbMinPiece {size_t pieces,kept,dropped,dropped_charts,tears_cleared,joins_reverted;double kept_area,dropped_area;} AhbMinPiece;

/* `base` (optional): the run's relations before its join phase, index for
 * index. A relation with a dropped side gets its base continuity back, as the
 * finisher's selection does (ahb_select): a join-phase requirement into a
 * dropped piece is no source obligation. Without it, the audit read such a
 * relation as a source region reaching through the missing chart and fused
 * unrelated pieces into fractured regions (PHerc0139 21^3 at 40,000 vox^2:
 * region continuity 87.8% against the 99% gate). */
static int ahb_min_piece_measure(Arena_T arena,AsmRun *run,double minimum,const AsmRelation *base,AhbMinPiece *out,int apply)
{
    size_t nc=run->n_charts,nr=run->n_rels;int rc=-1;memset(out,0,sizeof *out);
    Arena_Mark mark=Arena_save(arena);
    AsmSeamMeasure *m=ARENA_ALLOC(arena,(nr?nr:1)*sizeof *m);
    size_t *parent=ARENA_ALLOC(arena,(nc?nc:1)*sizeof *parent);double *area=ARENA_CALLOC(arena,nc?nc:1,sizeof *area);
    if(AsmField_measure_source_seams(run,m))goto done;
    for(size_t c=0;c<nc;c++)parent[c]=c;
    for(size_t i=0;i<nr;i++){
        const AsmRelation *r=run->rels+i;
        if(r->a<0 || r->b<0 || (size_t)r->a>=nc || (size_t)r->b>=nc || r->a==r->b)continue;
        if(!m[i].pass || !AsmField_relation_required(r))continue;
        if(!AsmChart_registered(run->charts+r->a) || !AsmChart_registered(run->charts+r->b))continue;
        size_t a=apr_root(parent,(size_t)r->a),b=apr_root(parent,(size_t)r->b);if(a!=b)parent[a>b?a:b]=a<b?a:b;
    }
    for(size_t c=0;c<nc;c++)if(AsmChart_registered(run->charts+c))area[apr_root(parent,c)]+=run->charts[c].area3d;
    for(size_t c=0;c<nc;c++){
        if(!AsmChart_registered(run->charts+c) || apr_root(parent,c)!=c)continue;
        out->pieces++;
        if(area[c]<minimum){out->dropped++;out->dropped_area+=area[c];}else{out->kept++;out->kept_area+=area[c];}
    }
    uint8_t *dropped=ARENA_CALLOC(arena,nc?nc:1,1);
    for(size_t c=0;c<nc;c++){
        if(!AsmChart_registered(run->charts+c) || !(area[apr_root(parent,c)]<minimum))continue;
        out->dropped_charts++;dropped[c]=1;
        if(apply)ahb_unregister(run->charts+c);
    }
    if(!apply){rc=0;goto done;}  /* inventory only: source, seam obligations and placement state remain intact */
    if(base)for(size_t i=0;i<nr;i++){
        AsmRelation *r=run->rels+i;
        if(r->a<0 || r->b<0 || (size_t)r->a>=nc || (size_t)r->b>=nc || (!dropped[r->a] && !dropped[r->b]))continue;
        if(r->continuity!=base[i].continuity){r->continuity=base[i].continuity;out->joins_reverted++;}
    }
    for(size_t i=0;i<nr;i++){
        AsmRelation *r=run->rels+i;
        if(!(r->flags&ASM_REL_TORN) || r->a<0 || r->b<0 || (size_t)r->a>=nc || (size_t)r->b>=nc)continue;
        if(AsmChart_registered(run->charts+r->a) && AsmChart_registered(run->charts+r->b))continue;
        r->flags&=~(uint32_t)ASM_REL_TORN;out->tears_cleared++;
    }
    rc=0;
done:
    Arena_restore(arena,mark);return rc;
}

static int ahb_min_piece(Arena_T arena,AsmRun *run,double minimum,const AsmRelation *base,AhbMinPiece *out)
{return ahb_min_piece_measure(arena,run,minimum,base,out,1);}

int AsmRepair_min_piece_case(const char *input,const char *dir,double minimum,const char *base_input)
{
    if(!input || !dir || !(minimum>=0) || !isfinite(minimum))return -1;
    Arena_T arena=Arena_new(),scratch=Arena_new(),base_arena=NULL;AsmRun run={0};run.arena=arena;int rc=-1;char path[2048];AhbMinPiece st;
    const AsmRelation *base=NULL;
    if(AsmStore_read_run(input,&run))goto done;
    if(base_input){
        /* The run's own pre-join checkpoint (hierarchy_state.asr): the same
         * relations in the same order, with the source requirements. Only
         * its relations are needed, so it is read as a graph (chart arrays
         * are skipped, not loaded) and just the relations are kept. The full
         * read held a second 29 GB copy of the PHerc0139 21^3 run through the
         * whole audit, one of the two jobs that exhausted the 272 GB commit
         * limit on 2026-09-29. */
        base_arena=Arena_new();AsmRun b={0};b.arena=base_arena;
        if(AsmStore_read_run_graph(base_input,&b,NULL) || b.n_rels!=run.n_rels)goto done;
        for(size_t i=0;i<run.n_rels;i++)if(b.rels[i].a!=run.rels[i].a || b.rels[i].b!=run.rels[i].b)goto done;
        AsmRelation *rels=ARENA_ALLOC(arena,(run.n_rels?run.n_rels:1)*sizeof *rels);
        if(run.n_rels)memcpy(rels,b.rels,run.n_rels*sizeof *rels);
        base=rels;Arena_dispose(&base_arena);
    }
    if(ahb_min_piece(scratch,&run,minimum,base,&st))goto done;
    ves_mkdir(dir);
    /* A hierarchy state no longer matches the changed registrations. */
    run.repair_resume=NULL;run.repair_resume_size=0;
    snprintf(path,sizeof path,"%s/proposal.asr",dir);if(AsmStore_write_run(path,&run))goto done;
    AsmAuditStats audit={0};if(AsmAudit_checkpoint(&run,dir,&audit))goto done;
    size_t tears=0;for(size_t i=0;i<run.n_rels;i++)tears+=!!(run.rels[i].flags&ASM_REL_TORN);
    fprintf(stderr,"[min piece] %zu pieces: %zu kept (%.1f vox^2), %zu under %.1f vox^2 dropped (%zu charts, %.1f vox^2), %zu tears cleared, %zu join marks reverted; qualified %s\n",
        st.pieces,st.kept,st.kept_area,st.dropped,minimum,st.dropped_charts,st.dropped_area,st.tears_cleared,st.joins_reverted,audit.geometry_qualified?"yes":"no");
    snprintf(path,sizeof path,"%s/min_piece.json",dir);FILE *fp=fopen(path,"wb");if(!fp)goto done;
    int okay=fprintf(fp,"{\"schema\":\"native-min-piece-v1\",\"minimum_piece_area\":%.17g,\"pieces\":%zu,\"kept\":%zu,\"dropped\":%zu,"
        "\"dropped_charts\":%zu,\"kept_area\":%.17g,\"dropped_area\":%.17g,\"tears_cleared\":%zu,\"join_marks_reverted\":%zu,\"base_relations\":%s,"
        "\"torn_seams_between_pieces\":%zu,\"geometry_qualified\":%s}\n",minimum,st.pieces,st.kept,st.dropped,st.dropped_charts,st.kept_area,st.dropped_area,
        st.tears_cleared,st.joins_reverted,base?"true":"false",tears,audit.geometry_qualified?"true":"false")>=0;
    if(fclose(fp))okay=0;
    if(okay)rc=0;
done:
    if(base_arena)Arena_dispose(&base_arena);
    Arena_dispose(&scratch);Arena_dispose(&arena);return rc;
}

int AsmRepair_bottom_up_attempt_case(const char *input,const char *dir,size_t left,size_t right)
{
    if(!input || !dir || left==right)return -1;
    Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;AhbState state={0};int rc=-1,threads=1;char path[2048];
    AhbCapture capture={0};capture.arena=arena;
    if(AsmStore_read_run(input,&run) || ahb_init(&state,&run,arena) || ahb_load(&state)!=1)goto done;
    if(!ahb_active(&state,left) || !ahb_active(&state,right)){fprintf(stderr,"[bottom up] both nodes must be active roots\n");goto done;}
    /* (2026-11-02, hybrid re-flatten) VES_ASSEMBLY_ATTEMPT_JOIN=1 replays the pair as a join-phase escalation attempt (no
     * ejection beyond the join's minor share, budget level 1): the restoration and the re-flatten run as in that round.
     * The join phase's own required marks are not reproduced; the replay is a bench, not the round. */
    if(ahb_env_switch("VES_ASSEMBLY_ATTEMPT_JOIN",0)){state.no_eject=1;state.budget_level=1;ahb_index(&state);fprintf(stderr,"[bottom up] replay as a join-phase escalation attempt\n");}
    ves_mkdir(dir);threads=AsmField_threads(ASM_REGION_REFINE_CONTACT_THREADS);
    snprintf(path,sizeof path,"%s/attempt_conflicts.csv",dir);state.conflicts=fopen(path,"wb");if(!state.conflicts)goto done;
    ahb_attempt(&state,left,right,ves_clock_sec()+1e9,&capture);
    int closed=!fclose(state.conflicts);state.conflicts=NULL;if(!closed || !capture.uv)goto done;
    if(capture.reflected)for(size_t c=0;c<run.n_charts;c++)if(capture.core[c])run.charts[c].flags^=ASM_CHART_MIRROR;
    AsmField *field=AsmField_new_local(arena,&run,capture.member,NULL);if(!field || field->nv!=capture.nv)goto done;
    memcpy(field->uv,capture.uv,2*field->nv*sizeof(double));
    for(size_t c=0;c<run.n_charts;c++){
        if(capture.member[c])run.charts[c].placed_uv=field->uv+2*field->vertex_offset[c];
        else ahb_unregister(run.charts+c);
    }
    run.repair_resume=NULL;run.repair_resume_size=0;
    AsmAuditStats audit={0};snprintf(path,sizeof path,"%s/attempt.asr",dir);
    if(AsmStore_write_run(path,&run) || AsmAudit_checkpoint(&run,dir,&audit))goto done;
    snprintf(path,sizeof path,"%s/attempt.json",dir);FILE *fp=fopen(path,"wb");if(!fp)goto done;
    int okay=fprintf(fp,"{\"left\":%zu,\"right\":%zu,\"reflected_core\":%s,\"conflicts\":%zu,\"contact_pairs\":%zu,\"contact_area\":%.17g,"
        "\"ejectable_charts\":%zu,\"ejectable_area\":%.17g,\"parent_area\":%.17g,\"geometry_qualified\":%s,"
        "\"reason\":\"%s\",\"reflatten_tried\":%d,\"reflatten_adopted\":%d,\"reflatten_levels\":%zu}\n",left,right,
        capture.reflected?"true":"false",ahb_conflicts(&capture.eval),capture.eval.contact_pairs,capture.eval.contact_area,
        capture.eval.removed,capture.eval.removed_area,capture.eval.parent_area,audit.geometry_qualified?"true":"false",
        capture.reason?capture.reason:"",capture.rf_tried,capture.rf_adopted,capture.rf_levels)>=0;
    if(fclose(fp))okay=0;if(okay)rc=0;
done:
    if(state.conflicts)fclose(state.conflicts);AsmField_threads(threads);Arena_dispose(&arena);return rc;
}
