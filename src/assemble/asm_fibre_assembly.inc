/* Explicit initial assembly evidence and one rigid gauge per connected piece.
 * Numerical quality remains independently checked on every source face and
 * canonical seam. The report deliberately does not promote aggregate evidence
 * to an absolute local-alignment certificate. */
typedef struct AfaWorker { Arena_T arena; ZarrU8 channel[3],raw; int opened,raw_opened,failed; } AfaWorker;
typedef struct AfaState {
    Arena_T arena;AfaWorker *worker;int workers;FILE *file;ZarrU8 raw;int raw_opened;
} AfaState;
typedef struct AfaReader {
    AsmRun *run;const size_t *piece;const AfgTurn *turn;const double *origin;const uint8_t *blocked;
} AfaReader;
typedef struct AfaReport { size_t pieces,measured,family_known,blocked;int requested,qualified;double seconds; } AfaReport;

static int afa_read(void *context,size_t chart,Arena_T arena,AsmChart *out)
{
    const AfaReader *p=context;*out=p->run->charts[chart];size_t root=p->piece[chart];
    if(!out->placed_uv)return -1;
    double *trial=ARENA_ALLOC(arena,2*out->nv*sizeof *trial);
    afg_apply(out->placed_uv,trial,out->nv,p->origin+2*root,p->blocked[root]?0:p->turn[root].radians);
    out->placed_uv=trial;return 0;
}

static int afa_initial_inner(AfaState *state,AsmRun *run,const size_t *piece,const char *dir,
                             const char *raw,const char *fibre,const char *axis_path,int measure_only,AfaReport *report)
{
    size_t nc=run->n_charts,nr=run->n_rels;Arena_T arena=state->arena;char path[2048];
    AsmAxis *axis=AsmAxis_load(arena,axis_path);if(!axis || ZarrU8_open(&state->raw,raw))return -1;
    state->raw_opened=1;state->raw.slot_limit=ASM_SOLID_FIBRE_CACHE_SLOTS;
    state->worker=calloc((size_t)state->workers,sizeof *state->worker);if(!state->worker)return -1;
    const char *channel[3]={"presence","nx","ny"};
    for(int w=0;w<state->workers;w++){
        AfaWorker *worker=state->worker+w;worker->arena=Arena_new_sized((size_t)1<<20);
        if(ZarrU8_clone(&worker->raw,&state->raw))return -1;
        worker->raw_opened=1;worker->raw.slot_limit=ASM_SOLID_FIBRE_CACHE_SLOTS;
        for(int d=0;d<3;d++){
            int result;
            if(!w){snprintf(path,sizeof path,"%s/%s",fibre,channel[d]);result=ZarrU8_open(worker->channel+d,path);}
            else result=ZarrU8_clone(worker->channel+d,state->worker[0].channel+d);
            if(result)return -1;worker->opened++;worker->channel[d].slot_limit=ASM_SOLID_FIBRE_CACHE_SLOTS;
        }
    }
    AfgMoments *chart_m=ARENA_CALLOC(arena,nc?nc:1,sizeof *chart_m),*group_m=ARENA_CALLOC(arena,nc?nc:1,sizeof *group_m);
    AfgMoments *chart_ct=ARENA_CALLOC(arena,nc?nc:1,sizeof *chart_ct);
    AfgTurn *turn=ARENA_CALLOC(arena,nc?nc:1,sizeof *turn);
    AftStats *quality=ARENA_CALLOC(arena,nc?nc:1,sizeof *quality);
    AfcStats *ct_quality=ARENA_CALLOC(arena,nc?nc:1,sizeof *ct_quality);
    CloseupFiberStats *ct_measure=ARENA_CALLOC(arena,nc?nc:1,sizeof *ct_measure);
    double *origin=ARENA_CALLOC(arena,2*(nc?nc:1),sizeof *origin);
    uint8_t *seen=ARENA_CALLOC(arena,nc?nc:1,1),*blocked=ARENA_CALLOC(arena,nc?nc:1,1),*chart_bad=ARENA_CALLOC(arena,nc?nc:1,1);
    if(nc>INT_MAX)return -1;
    int total=(int)nc;
    for(int pass=0;pass<(measure_only?1:2);pass++){
        int ci=0;
#pragma omp parallel for schedule(dynamic,8) num_threads(state->workers)
        for(ci=0;ci<total;ci++){
            int tid=0;
#ifdef _OPENMP
            tid=omp_get_thread_num();
#endif
            AfaWorker *worker=state->worker+tid;AsmChart *ch=run->charts+(size_t)ci;
            if(worker->failed || !AsmChart_registered(ch))continue;
            Arena_Mark mark=Arena_save(worker->arena);
            TRY {
                AftEvidence evidence={worker->channel,worker->channel+1,worker->channel+2,axis};AftChart ctx;
                AfcChart ct;CloseupFiberStats measured={0};
                if(aft_prepare(worker->arena,ch,&evidence,&ctx) || afc_prepare(worker->arena,&worker->raw,ch,&ct,&measured))worker->failed=1;
                else if(!pass){
                    afg_measure(&ctx,ch->placed_uv,chart_m+(size_t)ci);
                    afc_gauge(&ct,&ctx,ch->placed_uv,chart_ct+(size_t)ci);ct_measure[ci]=measured;
                    if(measure_only){
                        ctx.axis=NULL;
                        if(aft_check(&ctx,ch->placed_uv,ch->placed_uv,quality+(size_t)ci)<0 ||
                           afc_check(&ct,ch->placed_uv,ch->placed_uv,ct_quality+(size_t)ci)<0)worker->failed=1;
                    }
                }
                else{
                    size_t root=piece[ci];double *trial=ARENA_ALLOC(worker->arena,2*ch->nv*sizeof *trial);
                    AsmMetricFace *metric=ARENA_ALLOC(worker->arena,(ch->nf?ch->nf:1)*sizeof *metric);
                    afg_apply(ch->placed_uv,trial,ch->nv,origin+2*root,turn[root].radians);
                    if(AsmMetric_prepare(ch,metric))chart_bad[ci]=1;
                    else{
                        AsmMetricStats old={0},next={0};AsmMetric_measure_encoded_uv64(ch,metric,ch->placed_uv,&old);
                        AsmMetric_measure_encoded_uv64(ch,metric,trial,&next);
                        chart_bad[ci]=(uint8_t)(!AsmMetric_preserved(&old,&next) ||
                            !AsmMetric_encoded_faces_preserved(ch,metric,trial));
                    }
                    /* Initial input coordinates were unframed. Local increases
                     * are reported, not misclassified as deformation. Later
                     * transactions must preserve this established frame. */
                    ctx.axis=NULL;if(aft_check(&ctx,ch->placed_uv,trial,quality+(size_t)ci)<0)worker->failed=1;
                    if(afc_check(&ct,ch->placed_uv,trial,ct_quality+(size_t)ci)<0)worker->failed=1;
                }
            } EXCEPT(Arena_Failed) { worker->failed=1; } END_TRY;
            Arena_restore(worker->arena,mark);
        }
        for(int w=0;w<state->workers;w++)if(state->worker[w].failed)return -1;
        if(!pass){
            for(size_t c=0;c<nc;c++)if(AsmChart_registered(run->charts+c)){
                size_t root=piece[c];if(root>=nc)return -1;afg_add(group_m+root,chart_m+c);afg_add(group_m+root,chart_ct+c);
                if(!seen[root]){seen[root]=1;origin[2*root]=run->charts[c].placed_uv[0];origin[2*root+1]=run->charts[c].placed_uv[1];}
            }
            for(size_t c=0;c<nc;c++)if(seen[c]){
                afg_turn(group_m+c,turn+c);report->pieces++;report->measured+=(size_t)turn[c].cross_measured;
                report->family_known+=(size_t)turn[c].family_established;
                if(measure_only)turn[c].radians=0;
            }
        }
    }
    for(size_t c=0;c<nc;c++)if(chart_bad[c])blocked[piece[c]]=1;
    AsmSeamMeasure *before=ARENA_CALLOC(arena,nr?nr:1,sizeof *before),*after=ARENA_CALLOC(arena,nr?nr:1,sizeof *after);
    AfaReader reader={run,piece,turn,origin,blocked};
    if(!measure_only && (AsmField_measure_source_seams(run,before) ||
       AsmField_measure_source_seams_reader(run,NULL,afa_read,&reader,after)))return -1;
    double extent=1;
    for(size_t c=0;c<nc;c++)if(AsmChart_registered(run->charts+c))for(size_t v=0;v<run->charts[c].nv;v++)
        extent=fmax(extent,fmax(fabs(run->charts[c].placed_uv[2*v]),fabs(run->charts[c].placed_uv[2*v+1])));
    for(size_t r=0;!measure_only && r<nr;r++){
        const AsmRelation *rel=run->rels+r;
        if(rel->a<0 || rel->b<0 || (size_t)rel->a>=nc || (size_t)rel->b>=nc)continue;
        if(anp_seam_regressed(before+r,after+r,piece[rel->a]==piece[rel->b],AsmField_relation_required(rel),extent)){
            fprintf(stderr,"[assembly fibre] canonical seam %zu refused the rigid gauge; geometry unchanged\n",r);return -1;
        }
    }
    const char *stem=measure_only?"assembly_fibre_final":"assembly_fibre";
    snprintf(path,sizeof path,"%s/%s_charts.csv",dir,stem);state->file=fopen(path,"wb");if(!state->file)return -1;
    int io=fputs("chart,piece,faces,area,model_measured_area,model_observations,unknown_missing,unknown_presence,unknown_tangent,"
                 "piece_cross_coherence,turn_deg,family_resolved_by_prior,metric_refused,initial_cross_rms_deg,aligned_cross_rms_deg,aligned_cross_max_deg,initial_frame_local_increases,"
                 "ct_measured_area,ct_complement_area,ct_measured_faces,ct_patches,ct_samples,ct_missing_chunks,ct_initial_cross_rms_deg,ct_aligned_cross_rms_deg,ct_aligned_cross_max_deg\n",state->file)>=0;
    for(size_t c=0;c<nc;c++)if(AsmChart_registered(run->charts+c)){
        size_t root=piece[c];AftStats *q=quality+c;const double deg=57.29577951308232;
        double denom=q->measured_area,old=denom>0?sqrt(q->cross_angle2_before/denom)*deg:0;
        double next=denom>0?sqrt((blocked[root]?q->cross_angle2_before:q->cross_angle2_after)/denom)*deg:0;
        AfcStats *cq=ct_quality+c;double ct_denom=cq->measured_area;
        io&=fprintf(state->file,"%zu,%zu,%zu,%.17g,%.17g,%zu,%zu,%zu,%zu,%.17g,%.17g,%d,%d,%.17g,%.17g,%.17g,%zu,"
            "%.17g,%.17g,%zu,%zu,%zu,%zu,%.17g,%.17g,%.17g\n",
            c,root,run->charts[c].nf,chart_m[c].area,chart_m[c].measured_area,chart_m[c].observed,
            chart_m[c].missing,chart_m[c].weak,chart_m[c].transverse,turn[root].coherence,
            blocked[root]?0:turn[root].radians*deg,turn[root].family_established,blocked[root],old,next,
            (blocked[root]?q->cross_max_before:q->cross_max_after)*deg,q->regressed,
            cq->measured_area,chart_ct[c].measured_area,ct_measure[c].faces,ct_measure[c].patches,ct_measure[c].samples,ct_measure[c].chunk_missing,
            ct_denom>0?sqrt(cq->cross_angle2_before/ct_denom)*deg:0,
            ct_denom>0?sqrt((blocked[root]?cq->cross_angle2_before:cq->cross_angle2_after)/ct_denom)*deg:0,
            (blocked[root]?cq->cross_max_before:cq->cross_max_after)*deg)>=0;
    }
    if(fclose(state->file))io=0;state->file=NULL;if(!io)return -1;
    for(size_t c=0;c<nc;c++)if(seen[c])report->blocked+=blocked[c];
    /* All metric and canonical seam checks precede the first UV write. */
    for(size_t c=0;!measure_only && c<nc;c++)if(AsmChart_registered(run->charts+c) && !blocked[piece[c]]){
        AsmChart *ch=run->charts+c;size_t root=piece[c];afg_apply(ch->placed_uv,ch->placed_uv,ch->nv,origin+2*root,turn[root].radians);
    }
    snprintf(path,sizeof path,"%s/%s.json",dir,stem);state->file=fopen(path,"wb");if(!state->file)return -1;
    io=fprintf(state->file,"{\"schema\":\"assembly-initial-fibre-gauge-v2\",\"requested\":true,\"pieces\":%zu,"
        "\"measured_pieces\":%zu,\"family_resolved_by_prior_pieces\":%zu,\"metric_refused_pieces\":%zu,"
        "\"geometry_preserved\":true,\"absolute_alignment_qualified\":false,"
        "\"state\":\"measured_local_quality_requires_review\",\"ct_complement_measured\":true,\"after_pack\":%s,"
        "\"coverage_note\":\"Model and CT support are separate. CT complements unsupported model sites for the rigid gauge. Neither an average nor a scroll prior certifies absolute local alignment or physical family identity.\"}\n",
        report->pieces,report->measured,report->family_known,report->blocked,measure_only?"true":"false")>=0;
    if(fclose(state->file))io=0;state->file=NULL;return io?0:-1;
}

static int afa_measure(AsmRun *run,const size_t *piece,const char *dir,int workers,
                       const char *raw,const char *fibre,const char *axis,int measure_only,AfaReport *report)
{
    memset(report,0,sizeof *report);if(!raw && !fibre && !axis)return 0;
    report->requested=1;if(!raw || !fibre || !axis)return -1;
    double started=ves_clock_sec();AfaState *state=calloc(1,sizeof *state);if(!state)return -1;
    state->workers=workers;int rc=-1;
    TRY {
        state->arena=Arena_new_sized((size_t)1<<20);
        rc=afa_initial_inner(state,run,piece,dir,raw,fibre,axis,measure_only,report);
    } FINALLY {
        if(state->file)fclose(state->file);
        if(state->worker)for(int w=0;w<state->workers;w++){
            for(int c=0;c<state->worker[w].opened;c++)ZarrU8_close(state->worker[w].channel+c);
            if(state->worker[w].raw_opened)ZarrU8_close(&state->worker[w].raw);
            if(state->worker[w].arena)Arena_dispose(&state->worker[w].arena);
        }
        if(state->raw_opened)ZarrU8_close(&state->raw);
        free(state->worker);if(state->arena)Arena_dispose(&state->arena);free(state);
    } END_TRY;
    report->seconds=ves_clock_sec()-started;return rc;
}

static int afa_initial(AsmRun *run,const size_t *piece,const char *dir,int workers,
                       const char *raw,const char *fibre,const char *axis,AfaReport *report)
{return afa_measure(run,piece,dir,workers,raw,fibre,axis,0,report);}

static int afa_final(AsmRun *run,const size_t *piece,const char *dir,int workers,
                     const char *raw,const char *fibre,const char *axis,AfaReport *report)
{return afa_measure(run,piece,dir,workers,raw,fibre,axis,1,report);}
