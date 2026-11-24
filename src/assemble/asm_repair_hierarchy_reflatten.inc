/* asm_repair_hierarchy_reflatten.inc -- the hybrid re-flatten's solve (2026-11-02, vesuvius-c-bd;
 * docs/hybrid-bottom-up-reflatten-2026-11-02.md).
 *
 * Included after asm_repair_layers.inc: it composes the layer assembly's own pieces -- the rigid Procrustes seed
 * along the active seams (ala_fit_points / ala_fit_apply), the witness rows and the joint symmetric-Dirichlet SLIM
 * with its source-metric barrier and source-qualified stop (ala_source_solve) -- over one of the bottom-up's local
 * fields. The charts outside the band are held by a spring per vertex (ASM_REPAIR_HIERARCHY_REFLATTEN_PIN) and
 * snapped back to their exact coordinates afterwards, so the state the caller judges is the state it publishes.
 * Work is counted into the bottom-up's allowance and the restoration's measured-pace rule ends a hopeless solve.
 * The caller (ahb_reflatten_join, asm_repair_hierarchy.inc) measures, verifies and judges the result exactly as a
 * correction ladder level; nothing here decides acceptance. */

typedef struct AhbReflattenSeams { const AsmField *field; const uint8_t *active; } AhbReflattenSeams;

/* The worst active seam's rms residual: the violation series of the pace rule. */
static double ahb_reflatten_violation(void *context)
{
    const AhbReflattenSeams *x=context;double worst=0;
    for(size_t s=0;s<x->field->n_seams;s++)if(x->active[s]){
        AsmSeamMeasure m;AsmField_seam(x->field,s,x->field->uv,&m);
        if(m.observations && isfinite(m.rms) && m.rms>worst)worst=m.rms;
    }
    return worst;
}

/* fixed[c] (field-chart indexed) holds chart c; reseed 1 re-lays the free charts outward from the held ones (else from
 * the largest chart) before the solve. Returns 0 with *rep filled, -1 when the solve itself failed (the field then
 * holds its last accepted state); the caller measures either way. */
static int ahb_reflatten_field(Arena_T arena,AsmField *f,const uint8_t *fixed,int reseed,int iterations,
                               double connection_ratio,double work_limit,double *work_used,AhbReflattenReport *rep)
{
    memset(rep,0,sizeof *rep);
    size_t nc=f->run->n_charts,nv=f->nv;
    if(!nv || !f->nf || !nc)return 0;
    uint8_t *active=ARENA_CALLOC(arena,f->n_seams?f->n_seams:1,1);size_t rows=0;
    for(size_t s=0;s<f->n_seams;s++){
        const AsmFieldSeam *seam=f->seams+s;
        if(!seam->required || !seam->complete || !seam->parity)continue;
        if(seam->a<0 || seam->b<0 || (size_t)seam->a>=nc || (size_t)seam->b>=nc)continue;
        if(f->vertex_offset[seam->a]==SIZE_MAX || f->vertex_offset[seam->b]==SIZE_MAX)continue;
        if(fixed[seam->a] && fixed[seam->b])continue;   /* a seam between two held charts cannot move */
        active[s]=1;rep->seams++;
        for(size_t k=0;k<seam->count;k++)if(f->witness[seam->first+k].valid)rows+=2;
    }
    rep->rows=rows;
    if(!rows)return 0;   /* no witnessed seam touches a free chart: nothing to re-flatten */
    /* the held charts: a spring per vertex toward its current coordinates */
    double *pin_w=ARENA_CALLOC(arena,nv,sizeof *pin_w),*pin_uv=ARENA_ALLOC(arena,2*nv*sizeof *pin_uv);
    memcpy(pin_uv,f->uv,2*nv*sizeof *pin_uv);
    for(size_t c=0;c<nc;c++){
        if(!fixed[c] || f->vertex_offset[c]==SIZE_MAX)continue;
        size_t v0=f->vertex_offset[c],n=f->run->charts[c].nv;rep->held++;
        for(size_t v=v0;v<v0+n;v++)pin_w[v]=ASM_REPAIR_HIERARCHY_REFLATTEN_PIN;
    }
    if(reseed){
        /* the layer assembly's rigid seed: the held charts (else the largest chart) stay; every other chart is fitted
         * by Procrustes along the active seams outward from the placed ones, then the Gauss-Seidel sweeps */
        uint8_t *placed=ARENA_CALLOC(arena,nc,1);size_t root=SIZE_MAX,n_placed=0;
        for(size_t c=0;c<nc;c++)if(fixed[c] && f->vertex_offset[c]!=SIZE_MAX){placed[c]=1;n_placed++;}
        if(!n_placed){
            for(size_t c=0;c<nc;c++)
                if(f->vertex_offset[c]!=SIZE_MAX && (root==SIZE_MAX || f->run->charts[c].area3d>f->run->charts[root].area3d))root=c;
            if(root!=SIZE_MAX){placed[root]=1;n_placed++;}
        }
        size_t cap=4*rows+8;double *src=ARENA_ALLOC(arena,cap*sizeof *src),*dst=ARENA_ALLOC(arena,cap*sizeof *dst);
        for(size_t pass=0,grew=1;grew && pass<nc;pass++){
            grew=0;
            for(size_t c=0;c<nc;c++){
                if(placed[c] || f->vertex_offset[c]==SIZE_MAX)continue;
                size_t n=ala_fit_points(f,active,placed,c,src,dst);if(n<3)continue;
                ala_fit_apply(f,c,src,dst,n);placed[c]=1;grew=1;rep->seeded++;
            }
        }
        for(int sweep=0;sweep<ASM_LAYER_POSE_SWEEPS;sweep++)
            for(size_t c=0;c<nc;c++){
                if(!placed[c] || fixed[c] || c==root || f->vertex_offset[c]==SIZE_MAX)continue;
                size_t n=ala_fit_points(f,active,placed,c,src,dst);if(n>=3)ala_fit_apply(f,c,src,dst,n);
            }
        for(size_t c=0;c<nc;c++)if(!placed[c] && f->vertex_offset[c]!=SIZE_MAX)rep->unseated++;
    }
    AlaSystem sys;memset(&sys,0,sizeof sys);
    sys.nv=nv;sys.nf=f->nf;sys.faces=f->faces;sys.metric=f->metric;sys.seam_weight=ASM_LAYER_SEAM_WEIGHT;
    sys.preserve_source_metric=!(connection_ratio>1);
    sys.source_metric_barrier=connection_ratio>1?0:ASM_LAYER_SOURCE_BARRIER_WEIGHT;sys.source_face_chart=f->face_chart;
    sys.pin_w=pin_w;sys.pin_uv=pin_uv;
    size_t *charts=ARENA_ALLOC(arena,nc*sizeof *charts),count=0;
    for(size_t c=0;c<nc;c++)if(f->vertex_offset[c]!=SIZE_MAX)charts[count++]=c;
    AlaQualification qualification={f,active,charts,count,connection_ratio};
    sys.source_qualified=ala_group_qualified;sys.source_qualification_context=&qualification;
    sys.row=ARENA_ALLOC(arena,rows*sizeof *sys.row);
    for(size_t s=0;s<f->n_seams;s++)if(active[s]){
        const AsmFieldSeam *seam=f->seams+s;
        for(size_t k=0;k<seam->count;k++){
            const AsmWitness *w=f->witness+seam->first+k;if(!w->valid)continue;
            for(int dir=0;dir<2;dir++){
                AlaRow *row=sys.row+sys.rows++;
                for(int q=0;q<4;q++){row->v[q]=w->vertex[dir][q];row->c[q]=w->coefficient[dir][q];}
                row->w=.5*w->weight;
            }
        }
    }
    AhbReflattenSeams seams={f,active};
    sys.violation=ahb_reflatten_violation;sys.violation_context=&seams;
    sys.pace_window=ASM_RESTORATION_PROGRESS_STOP?ASM_RESTORATION_PROGRESS_WINDOW:0;
    sys.pace_min_steps=ASM_RESTORATION_PROGRESS_MIN_STEPS;sys.pace_vox=ASM_RESTORATION_PROGRESS_VOX;
    sys.work_limit=work_limit;sys.work_used=work_used;
    AlaSlimStats st;memset(&st,0,sizeof st);
    int rc=ala_source_solve(arena,&sys,f->uv,iterations,ASM_LAYER_SLIM_TOLERANCE,&qualification,&st);
    /* the held charts return to their exact coordinates: the judged state is the published state */
    for(size_t c=0;c<nc;c++){
        if(!fixed[c] || f->vertex_offset[c]==SIZE_MAX)continue;
        size_t v0=f->vertex_offset[c],n=f->run->charts[c].nv;
        memcpy(f->uv+2*v0,pin_uv+2*v0,2*n*sizeof *pin_uv);
    }
    rep->solved=rc==0;rep->iterations=(size_t)(st.iterations>0?st.iterations:0);
    rep->work_expired=st.work_expired;rep->pace_stopped=st.pace_stopped;
    rep->qualified_stop=st.source_qualified_stop;rep->ordinary_accepted=st.source_ordinary_accepted;
    rep->energy_before=st.energy_before;rep->energy_after=st.energy_after;
    rep->violation_before=st.violation_before;rep->violation_after=ahb_reflatten_violation(&seams);
    rep->seconds=st.seconds;rep->evaluations=st.evaluations;rep->factorizations=st.factorizations;
    for(size_t s=0;s<f->n_seams;s++)if(active[s]){AsmSeamMeasure m;AsmField_seam(f,s,f->uv,&m);rep->failing_seams+=!m.pass;}
    for(size_t k=0;k<count;k++)rep->bad_charts+=!apa_chart_metric(f,charts[k]);
    return rc?-1:0;
}
