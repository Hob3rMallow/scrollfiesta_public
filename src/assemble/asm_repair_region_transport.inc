/* Versioned worker records contain no usable pointers. Unchanged source
 * arrays stay in the parent; only new intrinsic maps and cut charts travel. */
enum {AGP_UV=1,AGP_ALIAS=2,AGP_NORMAL=4,AGP_BOUNDARY=8,AGP_REPAIRED=16};

static int agp_write_result(FILE *file,const AgrResult *result)
{
    AgrResult record=*result; record.delta=NULL;
    const AgrDelta *d=result->delta; uint64_t counts[2]={d?d->cuts:0,d?d->remaps:0};
    if(fwrite(&record,sizeof record,1,file)!=1 || fwrite(counts,sizeof(uint64_t),2,file)!=2) return 0;
    if(!d) return 1;
    return fwrite(d->rels,sizeof(AsmRelation),d->cuts,file)==d->cuts &&
        fwrite(d->corr,sizeof(AsmCorr),2*d->cuts,file)==2*d->cuts &&
        fwrite(d->map,sizeof(AgrRemap),d->remaps,file)==d->remaps;
}

static int agp_read_result(FILE *file,Arena_T arena,const AsmRun *source,AgrResult *result,size_t *extra_bytes)
{
    uint64_t counts[2];
    if(fread(result,sizeof *result,1,file)!=1 || result->delta ||
       fread(counts,sizeof(uint64_t),2,file)!=2 || counts[0]>(uint64_t)INT32_MAX-source->n_rels ||
       counts[0]>((uint64_t)INT32_MAX-source->n_corr)/2 || counts[1]>2*(uint64_t)source->n_corr) return 0;
    if(!counts[0] && !counts[1]) return 1;
    size_t cuts=(size_t)counts[0],maps=(size_t)counts[1];
    apr_bytes_add(extra_bytes,cuts,sizeof(AsmRelation)+2*sizeof(AsmCorr));
    apr_bytes_add(extra_bytes,maps,sizeof(AgrRemap));
    if(*extra_bytes>ASM_REPAIR_PATCH_BYTES) return 0;
    AgrDelta *d=ARENA_CALLOC(arena,1,sizeof *d); d->cuts=cuts; d->remaps=maps;
    d->rels=ARENA_ALLOC(arena,cuts*sizeof(AsmRelation)); d->corr=ARENA_ALLOC(arena,2*cuts*sizeof(AsmCorr));
    d->map=ARENA_ALLOC(arena,maps*sizeof(AgrRemap));
    if(fread(d->rels,sizeof(AsmRelation),cuts,file)!=cuts || fread(d->corr,sizeof(AsmCorr),2*cuts,file)!=2*cuts ||
       fread(d->map,sizeof(AgrRemap),maps,file)!=maps) return 0;
    result->delta=d; return 1;
}

static int agp_write_chart(FILE *file,size_t c,const AsmChart *source,const AsmChart *chart)
{
    uint64_t index=c; AsmChart record=*chart; agp_geometry(&record,NULL);
    uint32_t flags=chart->uv!=source->uv?AGP_UV:0;
    if(chart->nv!=source->nv) flags|=AGP_ALIAS|AGP_UV|(chart->nrm?AGP_NORMAL:0)|
        (chart->boundary?AGP_BOUNDARY:0)|(chart->repaired?AGP_REPAIRED:0);
    if(fwrite(&index,sizeof index,1,file)!=1 || fwrite(&record,sizeof record,1,file)!=1 ||
       fwrite(&flags,sizeof flags,1,file)!=1) return 0;
    if(flags & AGP_ALIAS) {
        if(fwrite(chart->xyz,sizeof(float),3*chart->nv,file)!=3*chart->nv ||
           fwrite(chart->vid,sizeof(int32_t),chart->nv,file)!=chart->nv ||
           fwrite(chart->faces,sizeof(int32_t),3*chart->nf,file)!=3*chart->nf) return 0;
        if((flags & AGP_NORMAL) && fwrite(chart->nrm,sizeof(float),3*chart->nv,file)!=3*chart->nv) return 0;
        if((flags & AGP_BOUNDARY) && fwrite(chart->boundary,1,chart->nv,file)!=chart->nv) return 0;
        if((flags & AGP_REPAIRED) && fwrite(chart->repaired,1,chart->nv,file)!=chart->nv) return 0;
    }
    if((flags & AGP_UV) && fwrite(chart->uv,sizeof(float),2*chart->nv,file)!=2*chart->nv) return 0;
    return fwrite(chart->placed_uv,sizeof(double),2*chart->nv,file)==2*chart->nv;
}

static int agp_read_chart(FILE *file,Arena_T arena,const AsmChart *source,AsmChart *record,size_t *extra_bytes)
{
    uint32_t flags=0; AsmChart check=*record; agp_geometry(&check,NULL);
    if(memcmp(&check,record,sizeof check) || fread(&flags,sizeof flags,1,file)!=1 || (flags & ~31u) ||
       record->id!=source->id || record->cube!=source->cube || record->comp!=source->comp || record->parent!=source->parent ||
       record->nf!=source->nf || record->area3d!=source->area3d || record->flags!=source->flags ||
       !record->placed || record->placement_state<ASM_PLACE_ROOT || record->placement_state>ASM_PLACE_LAYER ||
       !isfinite(record->pose_x) || !isfinite(record->pose_y) || !isfinite(record->pose_theta) ||
       !isfinite(record->placement_rms) || record->nv>INT32_MAX || record->nv>SIZE_MAX/(3*sizeof(float))) return 0;
    if(flags & AGP_ALIAS) {
        if(!(flags & AGP_UV) || record->nv<=source->nv || record->nv-source->nv>3*source->nf ||
           !!(flags & AGP_NORMAL)!=!!source->nrm || !!(flags & AGP_REPAIRED)!=!!source->repaired) return 0;
    } else if(record->nv!=source->nv || (flags & ~AGP_UV)) return 0;
    agp_geometry(record,source);
    if(flags & AGP_UV) apr_bytes_add(extra_bytes,record->nv,2*sizeof(float));
    if(flags & AGP_ALIAS) {
        apr_bytes_add(extra_bytes,record->nv,3*sizeof(float)+sizeof(int32_t)+
            ((flags & AGP_NORMAL)?3*sizeof(float):0)+!!(flags & AGP_BOUNDARY)+!!(flags & AGP_REPAIRED));
        apr_bytes_add(extra_bytes,record->nf,3*sizeof(int32_t));
    }
    if(*extra_bytes>ASM_REPAIR_PATCH_BYTES) return 0;
    if(flags & AGP_ALIAS) {
        record->xyz=ARENA_ALLOC(arena,3*record->nv*sizeof(float)); record->vid=ARENA_ALLOC(arena,record->nv*sizeof(int32_t));
        record->faces=ARENA_ALLOC(arena,3*record->nf*sizeof(int32_t));
        if(fread(record->xyz,sizeof(float),3*record->nv,file)!=3*record->nv ||
           fread(record->vid,sizeof(int32_t),record->nv,file)!=record->nv ||
           fread(record->faces,sizeof(int32_t),3*record->nf,file)!=3*record->nf) return 0;
        record->nrm=NULL; record->boundary=NULL; record->repaired=NULL;
        if(flags & AGP_NORMAL) { record->nrm=ARENA_ALLOC(arena,3*record->nv*sizeof(float));
            if(fread(record->nrm,sizeof(float),3*record->nv,file)!=3*record->nv) return 0; }
        if(flags & AGP_BOUNDARY) { record->boundary=ARENA_ALLOC(arena,record->nv);
            if(fread(record->boundary,1,record->nv,file)!=record->nv) return 0; }
        if(flags & AGP_REPAIRED) { record->repaired=ARENA_ALLOC(arena,record->nv);
            if(fread(record->repaired,1,record->nv,file)!=record->nv) return 0; }
    }
    if(flags & AGP_UV) { record->uv=ARENA_ALLOC(arena,2*record->nv*sizeof(float));
        if(fread(record->uv,sizeof(float),2*record->nv,file)!=2*record->nv) return 0;
        for(size_t v=0;v<2*record->nv;v++) if(!isfinite(record->uv[v])) return 0;
    }
    record->placed_uv=ARENA_ALLOC(arena,2*record->nv*sizeof(double));
    if(fread(record->placed_uv,sizeof(double),2*record->nv,file)!=2*record->nv) return 0;
    for(size_t v=0;v<2*record->nv;v++) if(!isfinite(record->placed_uv[v])) return 0;
    return AsmChart_registered(record);
}

static int agp_validate_delta(const AsmRun *source,const AgpPlan *plan,int worker,
                              AsmChart *charts,const uint32_t *continuity,const AgrResult *part)
{
    Arena_T arena=Arena_new(); AsmRun trial; int okay=0;
    uint8_t *keep=ARENA_CALLOC(arena,plan->count,1);
    for(size_t k=0;k<plan->count;k++) keep[k]=(uint8_t)(plan->owner[k]==worker);
    if(!agr_merge(source,arena,charts,continuity,plan->group,part,plan->count,keep,&trial)) goto done;
    for(size_t c=0;c<source->n_charts;c++) if(AsmChart_registered(charts+c)) {
        Arena_Mark mark=Arena_save(arena);
        int valid=agr_chart_valid(arena,source,&trial,c); Arena_restore(arena,mark);
        if(!valid) goto done;
    }
    okay=1;
done:
    Arena_dispose(&arena); return okay;
}
