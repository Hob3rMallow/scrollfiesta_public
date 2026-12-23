/* An alias must be connected back to its original source index by validated
 * cut obligations. Matching XYZ/IDs alone cannot excuse an arbitrary split. */
static int apr_cut_preserved(Arena_T arena, const AsmChart *old, const AsmRun *after, size_t chart)
{
    const AsmChart *next = after->charts+chart;
    if (AsmChart_registered(old) || !AsmChart_registered(next) || next->nv <= old->nv ||
        old->id != next->id || old->comp != next->comp || old->parent != next->parent || old->area3d != next->area3d ||
        !acut_source_same(old,next) || memcmp(old->xyz,next->xyz,3*old->nv*sizeof(float)) ||
        memcmp(old->vid,next->vid,old->nv*sizeof(int32_t))) return 0;
    uint8_t *member = ARENA_CALLOC(arena,after->n_charts,1); member[chart] = 1;
    AsmField *field = AsmField_new_local(arena,after,member,NULL);
    if (!field || !field->material_vertex) return 0;
    size_t offset = field->vertex_offset[chart];
    for (size_t v = 0; v < next->nv; v++) {
        size_t root = (size_t)field->material_vertex[offset+v]-offset;
        if (root >= old->nv || old->vid[root] != next->vid[v] ||
            memcmp(old->xyz+3*root,next->xyz+3*v,3*sizeof(float))) return 0;
    }
    for (size_t k = 0; k < 3*old->nf; k++)
        if (field->material_vertex[offset+(size_t)next->faces[k]] != (int32_t)(offset+(size_t)old->faces[k])) return 0;
    for (size_t i = 0; i < field->n_seams; i++) if (field->seams[i].original_cut) {
        AsmSeamMeasure seam; AsmField_seam(field,i,field->uv,&seam); if (!seam.pass) return 0;
    }
    AsmMetricFace *metric = ARENA_ALLOC(arena,next->nf*sizeof(AsmMetricFace));
    AsmMetricStats measured = {0};
    if (AsmMetric_prepare(next,metric)) return 0;
    AsmMetric_measure_encoded_uv64(next,metric,field->uv+2*offset,&measured);
    return measured.area > 0 && !measured.invalid && AsmMetric_within25(measured.minimum,measured.maximum) &&
        measured.within10 >= ASM_CHART_WITHIN10_MIN_FRACTION*measured.area;
}

/* Cross-check saved checkpoints through the separate original-chart metric
 * evaluator. Aggregate bad-face counts alone cannot prove that each originally
 * strict-valid face kept its certificate. No solver state is trusted here. */
int AsmRepair_preservation(const char *before_path,const char *after_path,const char *report)
{
    double start=ves_clock_sec();Arena_T arena=Arena_new(),scratch=Arena_new();
    AsmRun before={0},after={0};before.arena=after.arena=arena;int rc=-1;
    if(AsmStore_read_run(before_path,&before) || AsmStore_read_run(after_path,&after))goto done;
    size_t source_changed=0,lost_charts=0,checked_faces=0,failed_charts=0,changed_charts=0,first_failed=SIZE_MAX;
    size_t cut_charts=0,cut_faces=0;
    if(before.n_charts!=after.n_charts)source_changed++;
    for(size_t c=0;c<before.n_charts && c<after.n_charts;c++){
        const AsmChart *old=before.charts+c,*next=after.charts+c;
        if(old->nv!=next->nv || old->nf!=next->nf ||
           (old->nv && memcmp(old->xyz,next->xyz,3*old->nv*sizeof(float))) ||
           (old->nf && memcmp(old->faces,next->faces,3*old->nf*sizeof(int32_t)))){
            Arena_Mark mark=Arena_save(scratch);
            if(apr_cut_preserved(scratch,old,&after,c)){cut_charts++;cut_faces+=old->nf;}
            else source_changed++;
            Arena_restore(scratch,mark);continue;
        }
        if(!AsmChart_registered(old))continue;
        if(!AsmChart_registered(next)){lost_charts++;continue;}
        if((old->flags^next->flags)&ASM_CHART_MIRROR){failed_charts++;if(first_failed==SIZE_MAX)first_failed=c;continue;}
        Arena_Mark mark=Arena_save(scratch);
        double *u=ARENA_ALLOC(scratch,2*old->nv*sizeof(double)),*v=ARENA_ALLOC(scratch,2*old->nv*sizeof(double));
        for(size_t k=0;k<old->nv;k++){AsmChart_point(old,k,u+2*k);AsmChart_point(next,k,v+2*k);}
        changed_charts+=memcmp(u,v,2*old->nv*sizeof(double))!=0;
        AsmChart chart=*old;chart.placed_uv=u;AsmMetricFace *metric=ARENA_ALLOC(scratch,old->nf*sizeof(AsmMetricFace));
        int valid=AsmMetric_prepare(&chart,metric)==0;
        AsmMetricStats a={0},b={0};
        if(valid){
            AsmMetric_measure_encoded_uv64(&chart,metric,u,&a);AsmMetric_measure_encoded_uv64(&chart,metric,v,&b);
            valid=AsmMetric_preserved(&a,&b) && AsmMetric_encoded_faces_preserved(&chart,metric,v);
        }
        checked_faces+=old->nf;
        if(!valid){failed_charts++;if(first_failed==SIZE_MAX)first_failed=c;fprintf(stderr,"[repair preservation] chart %zu failed\n",c);}
        Arena_restore(scratch,mark);
    }
    ves_ensure_parent_dir(report);FILE *fp=fopen(report,"wb");if(!fp)goto done;
    int pass=!source_changed && !lost_charts && !failed_charts;
    int ok=fprintf(fp,"{\"passed\":%s,\"checked_original_faces\":%zu,\"source_changed_charts\":%zu,\"lost_charts\":%zu,\"changed_uv_charts\":%zu,\"failed_metric_charts\":%zu,\"first_failed_chart\":%lld,\"new_cut_charts\":%zu,\"checked_new_cut_faces\":%zu,\"seconds\":%.17g}\n",
        pass?"true":"false",checked_faces,source_changed,lost_charts,changed_charts,failed_charts,first_failed==SIZE_MAX?-1:(long long)first_failed,
        cut_charts,cut_faces,ves_clock_sec()-start)>=0;
    if(fclose(fp))ok=0;rc=ok && pass?0:-1;
done:
    Arena_dispose(&scratch);Arena_dispose(&arena);return rc;
}
