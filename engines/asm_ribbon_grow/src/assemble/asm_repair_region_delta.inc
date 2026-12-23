/* A region owns charts, not a private copy of the entire source graph.
 * Keep only endpoint remaps and appended, exact source-cut obligations. */
typedef struct AgrRemap {
    size_t relation, observation;
    int32_t vertex, side;
} AgrRemap;

typedef struct AgrDelta {
    size_t cuts, remaps;
    AsmRelation *rels;
    AsmCorr *corr;
    AgrRemap *map;
} AgrDelta;

typedef struct AgrResult {
    size_t root,seeds,charts;
    double area,represented_area,seconds,lo[2],hi[2];
    int status;
    AgrDelta *delta;
} AgrResult;

static int agr_inventory_same(const AsmChart *a,const AsmChart *b)
{
    return a->id==b->id && a->cube==b->cube && a->comp==b->comp && a->parent==b->parent &&
        a->nv==b->nv && a->nf==b->nf && a->xyz==b->xyz && a->faces==b->faces &&
        a->vid==b->vid && a->uv==b->uv && a->nrm==b->nrm && a->boundary==b->boundary &&
        a->repaired==b->repaired && a->area3d==b->area3d;
}

static int agr_intrinsic_only(const AsmChart *a,const AsmChart *b)
{
    AsmChart same=*b; same.uv=a->uv;
    return agr_inventory_same(a,&same);
}

static int agr_chart_valid(Arena_T arena,const AsmRun *source,const AsmRun *trial,size_t c)
{
    const AsmChart *a=source->charts+c,*b=trial->charts+c;
    if(a->flags!=b->flags || !b->uv) return 0;
    if(!agr_intrinsic_only(a,b)) {
        if(!apr_cut_preserved(arena,a,trial,c) || !!a->nrm!=!!b->nrm || !!a->repaired!=!!b->repaired) return 0;
        /* Source normals and provenance also survive an alias. Face corners
         * bind these checks to the original material, not an ID lookup. */
        for(size_t k=0;k<3*a->nf;k++) {
            size_t old=(size_t)a->faces[k],next=(size_t)b->faces[k];
            if((a->nrm && memcmp(a->nrm+3*old,b->nrm+3*next,3*sizeof(float))) ||
               (a->repaired && a->repaired[old]!=b->repaired[next])) return 0;
        }
        return 1;
    }
    if(a->uv==b->uv) return 1;
    for(size_t k=0;k<2*b->nv;k++) if(!isfinite(b->uv[k])) return 0;
    AsmMetricFace *metric=ARENA_ALLOC(arena,b->nf*sizeof *metric);
    double *uv=ARENA_ALLOC(arena,2*b->nv*sizeof(double));
    for(size_t v=0;v<b->nv;v++) AsmChart_point(b,v,uv+2*v);
    AsmMetricStats measured={0};
    if(AsmMetric_prepare(b,metric)) return 0;
    AsmMetric_measure_encoded_uv64(b,metric,uv,&measured);
    return measured.area>0 && !measured.invalid && AsmMetric_within25(measured.minimum,measured.maximum) &&
        measured.within10>=ASM_CHART_WITHIN10_MIN_FRACTION*measured.area;
}

static int agr_remap_valid(const AsmRun *source,const AsmRun *trial,const size_t *group,
                           size_t root,const AgrRemap *m)
{
    if(m->relation>=source->n_rels || m->side<0 || m->side>1) return 0;
    const AsmRelation *r=source->rels+m->relation;
    if(r->corr_first<0 || r->corr_count<0 || m->observation>=(size_t)r->corr_count ||
       (size_t)r->corr_first+m->observation>=source->n_corr) return 0;
    size_t chart=(size_t)(m->side?r->b:r->a);
    if(chart>=source->n_charts || group[chart]!=root || !AsmChart_registered(trial->charts+chart)) return 0;
    const AsmCorr *p=source->corr+(size_t)r->corr_first+m->observation;
    int32_t expected=m->side?p->vb:p->va;
    if(!acut_remap_point(source->charts+chart,trial->charts+chart,m->side?&p->trim_b:&p->trim_a,&expected)) return 0;
    return expected==m->vertex;
}

static int agr_collect(Arena_T arena,const AsmRun *source,const AsmRun *trial,
                       const size_t *group,size_t root,AgrDelta **result)
{
    *result=NULL;
    if(trial->n_charts!=source->n_charts || trial->n_rels<source->n_rels || trial->n_corr<source->n_corr ||
       trial->n_rels>INT32_MAX || trial->n_corr>INT32_MAX ||
       trial->n_corr-source->n_corr!=2*(trial->n_rels-source->n_rels)) return 0;
    size_t remaps=0,cuts=trial->n_rels-source->n_rels;
    for(size_t i=0;i<source->n_rels;i++) {
        const AsmRelation *a=source->rels+i,*b=trial->rels+i; AsmRelation check=*b; check.continuity=a->continuity;
        if(memcmp(a,&check,sizeof check) || apa_required_source(a)!=apa_required_source(b) ||
           (a->continuity & ~b->continuity) ||
           ((group[a->a]!=root || group[a->b]!=root) && a->continuity!=b->continuity)) return 0;
        if(a->corr_count<0 || (a->corr_count && (a->corr_first<0 ||
           (size_t)a->corr_first+(size_t)a->corr_count>source->n_corr))) return 0;
        for(int k=0;k<a->corr_count;k++) {
            const AsmCorr *u=source->corr+(size_t)a->corr_first+k,*v=trial->corr+(size_t)a->corr_first+k;
            AsmCorr old=*v; old.va=u->va; old.vb=u->vb;
            if(memcmp(u,&old,sizeof old)) return 0;
            for(int side=0;side<2;side++) if((side?u->vb:u->va)!=(side?v->vb:v->va)) {
                AgrRemap m={i,(size_t)k,side?v->vb:v->va,side};
                if(!agr_remap_valid(source,trial,group,root,&m)) return 0;
                remaps++;
            }
        }
    }
    for(size_t i=0;i<cuts;i++) {
        const AsmRelation *r=trial->rels+source->n_rels+i;
        if(r->a<0 || r->a!=r->b || (size_t)r->a>=source->n_charts || group[r->a]!=root ||
           trial->charts[r->a].nv<=source->charts[r->a].nv ||
           !AsmChart_registered(trial->charts+r->a) || !(r->continuity & ASM_CONT_INTRACHART_CUT) ||
           !apa_required_source(r) || r->corr_count!=2 || r->corr_first!=(int32_t)(source->n_corr+2*i)) return 0;
    }
    if(!cuts && !remaps) return 1;
    AgrDelta *d=ARENA_CALLOC(arena,1,sizeof *d); d->cuts=cuts; d->remaps=remaps;
    d->rels=api_copy(arena,trial->rels+source->n_rels,cuts*sizeof(AsmRelation));
    d->corr=api_copy(arena,trial->corr+source->n_corr,2*cuts*sizeof(AsmCorr));
    d->map=ARENA_ALLOC(arena,remaps*sizeof(AgrRemap));
    for(size_t i=0;i<cuts;i++) d->rels[i].corr_first=(int32_t)(2*i);
    size_t at=0;
    for(size_t i=0;i<source->n_rels;i++) {
        const AsmRelation *r=source->rels+i;
        for(int k=0;k<r->corr_count;k++) {
            const AsmCorr *a=source->corr+(size_t)r->corr_first+k,*b=trial->corr+(size_t)r->corr_first+k;
            for(int side=0;side<2;side++) if((side?a->vb:a->va)!=(side?b->vb:b->va))
                d->map[at++]=(AgrRemap){i,(size_t)k,side?b->vb:b->va,side};
        }
    }
    *result=d; return 1;
}

/* A merge is built privately. Different regions may remap opposite sides of
 * one optional observation; neither may overwrite the other region's side. */
static int agr_merge(const AsmRun *source,Arena_T arena,AsmChart *charts,const uint32_t *continuity,
                     const size_t *group,const AgrResult *result,size_t count,const uint8_t *keep,AsmRun *merged)
{
    if(source->n_rels>INT32_MAX || source->n_corr>INT32_MAX) return 0;
    size_t cuts=0;
    uint8_t *owners=ARENA_CALLOC(arena,source->n_charts,1);
    for(size_t k=0;k<count;k++) if(!result[k].status && (!keep || keep[k])) {
        size_t root=result[k].root;
        if(root>=source->n_charts || group[root]!=root || owners[root]) return 0;
        owners[root]=1;
        const AgrDelta *d=result[k].delta; if(!d) continue;
        if(d->cuts>(size_t)INT32_MAX-source->n_rels-cuts ||
           d->cuts>((size_t)INT32_MAX-source->n_corr)/2-cuts) return 0;
        cuts+=d->cuts;
    }
    AsmRun trial=*source; trial.arena=arena; trial.charts=charts;
    trial.n_rels=trial.cap_rels=source->n_rels+cuts; trial.n_corr=trial.cap_corr=source->n_corr+2*cuts;
    trial.rels=ARENA_ALLOC(arena,trial.n_rels*sizeof(AsmRelation));
    trial.corr=ARENA_ALLOC(arena,trial.n_corr*sizeof(AsmCorr));
    if(source->n_rels) memcpy(trial.rels,source->rels,source->n_rels*sizeof(AsmRelation));
    if(source->n_corr) memcpy(trial.corr,source->corr,source->n_corr*sizeof(AsmCorr));
    /* The caller can retain several regions. A private reconstruction
     * imports only the selected owners' updates, including continuity. */
    if(continuity) for(size_t i=0;i<source->n_rels;i++) {
        const AsmRelation *r=source->rels+i;
        if(group[r->a]==group[r->b] && owners[group[r->a]]) trial.rels[i].continuity=continuity[i];
    }
    size_t at=source->n_rels,ca=source->n_corr;
    for(size_t k=0;k<count;k++) if(!result[k].status && (!keep || keep[k]) && result[k].delta) {
        const AgrDelta *d=result[k].delta;
        if((d->cuts && (!d->rels || !d->corr)) || (d->remaps && !d->map)) return 0;
        for(size_t i=0;i<d->remaps;i++) {
            const AgrRemap *m=d->map+i;
            if(i) { const AgrRemap *p=m-1;
                if(m->relation<p->relation || (m->relation==p->relation &&
                   (m->observation<p->observation || (m->observation==p->observation && m->side<=p->side)))) return 0;
            }
            if(!agr_remap_valid(source,&trial,group,result[k].root,m)) return 0;
            AsmCorr *c=trial.corr+(size_t)source->rels[m->relation].corr_first+m->observation;
            if(m->side)c->vb=m->vertex;else c->va=m->vertex;
        }
        for(size_t i=0;i<d->cuts;i++) {
            AsmRelation r=d->rels[i];
            if(r.a<0 || r.a!=r.b || (size_t)r.a>=source->n_charts || group[r.a]!=result[k].root ||
               charts[r.a].nv<=source->charts[r.a].nv ||
               !AsmChart_registered(charts+r.a) || !(r.continuity & ASM_CONT_INTRACHART_CUT) ||
               !apa_required_source(&r) || r.corr_count!=2 || r.corr_first!=(int32_t)(2*i)) return 0;
            r.corr_first=(int32_t)ca; trial.rels[at++]=r;
            memcpy(trial.corr+ca,d->corr+2*i,2*sizeof(AsmCorr)); ca+=2;
        }
    }
    *merged=trial; return 1;
}

static AsmChart agr_copy_chart(Arena_T arena,const AsmChart *source,const AsmChart *chart)
{
    AsmChart out=*chart;
    if(chart->nv!=source->nv) {
        out.xyz=api_copy(arena,chart->xyz,3*chart->nv*sizeof(float));
        out.nrm=api_copy(arena,chart->nrm,3*chart->nv*sizeof(float));
        out.vid=api_copy(arena,chart->vid,chart->nv*sizeof(int32_t));
        out.faces=api_copy(arena,chart->faces,3*chart->nf*sizeof(int32_t));
        out.boundary=api_copy(arena,chart->boundary,chart->nv);
        out.repaired=api_copy(arena,chart->repaired,chart->nv);
    }
    if(chart->uv!=source->uv) out.uv=api_copy(arena,chart->uv,2*chart->nv*sizeof(float));
    out.placed_uv=ARENA_ALLOC(arena,2*chart->nv*sizeof(double));
    for(size_t v=0;v<chart->nv;v++) AsmChart_point(chart,v,out.placed_uv+2*v);
    return out;
}

static int agr_publish(const AsmRun *source,const AsmRun *trial,const size_t *group,size_t root,
                       Arena_T retained,AsmChart *placed,uint32_t *continuity,AgrResult *out)
{
    Arena_T scratch=Arena_new(); Arena_Mark mark=Arena_save(retained); int rc=-1; AgrResult next=*out;
    const char *failure="source graph delta"; size_t bad_chart=SIZE_MAX;
    if(!agr_collect(retained,source,trial,group,root,&next.delta)) goto done;
    next.charts=0; next.represented_area=0;
    for(int d=0;d<2;d++){next.lo[d]=DBL_MAX;next.hi[d]=-DBL_MAX;}
    for(size_t c=0;c<source->n_charts;c++) {
        const AsmChart *a=source->charts+c,*b=trial->charts+c; Arena_Mark check=Arena_save(scratch);
        int valid=AsmChart_registered(b)?group[c]==root && agr_chart_valid(scratch,source,trial,c):agr_inventory_same(a,b);
        Arena_restore(scratch,check);
        if(!valid) { failure="chart preservation or ownership"; bad_chart=c; goto done; }
        if(!AsmChart_registered(b)) continue;
        for(size_t v=0;v<b->nv;v++) {
            double uv[2]; AsmChart_point(b,v,uv);
            for(int d=0;d<2;d++) {
                if(!isfinite(uv[d])) { failure="nonfinite placement"; bad_chart=c; goto done; }
                next.lo[d]=fmin(next.lo[d],uv[d]); next.hi[d]=fmax(next.hi[d],uv[d]);
            }
        }
        next.charts++; next.represented_area+=b->area3d;
    }
    /* No fallible validation remains after the first output owner changes. */
    for(size_t c=0;c<source->n_charts;c++) if(AsmChart_registered(trial->charts+c))
        placed[c]=agr_copy_chart(retained,source->charts+c,trial->charts+c);
    for(size_t i=0;i<source->n_rels;i++) if(group[source->rels[i].a]==root && group[source->rels[i].b]==root)
        continuity[i]=trial->rels[i].continuity;
    *out=next; rc=0;
done:
    if(rc) {
        fprintf(stderr,"[required region] %zu: publication refused, %s",root,failure);
        if(bad_chart!=SIZE_MAX) fprintf(stderr,", chart %zu",bad_chart);
        fputc('\n',stderr); Arena_restore(retained,mark);
    }
    Arena_dispose(&scratch); return rc;
}
