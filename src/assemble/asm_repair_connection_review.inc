/* Exhaustive read-only review of the saved connection graph. Every relation
 * and current chart owner is exported; every distinct supported frontier pair
 * receives both the original policy and complete source-normal checks. No
 * ownership, geometry, obligation or admission flag is changed. */
static int hbc_review_rows(const AhbState *s,const AsmWinding *fresh,const AsmWindingChartSpan *spans,
                          HbwCompare *rows,size_t count)
{
    if(count>INT32_MAX)return -1;
    int failed=0,workers=1;
#ifdef _OPENMP
    workers=omp_get_max_threads();if(workers>64)workers=64;
#endif
#pragma omp parallel num_threads(workers) reduction(+:failed)
    {
        Arena_T arena=Arena_new(),scratch=Arena_new();size_t nc=s->run->n_charts;int i=0,total=(int)count;
        size_t *owner=ARENA_ALLOC(arena,nc*sizeof *owner);
        for(size_t c=0;c<nc;c++)owner[c]=SIZE_MAX;
#pragma omp for schedule(dynamic,1)
        for(i=0;i<total;i++){
            HbwCompare *p=rows+(size_t)i;Arena_Mark mark=Arena_save(arena);
            size_t n=s->node[p->a].charts+s->node[p->b].charts;
            size_t *chart=ARENA_ALLOC(arena,n*sizeof *chart);
            size_t used=ahb_node_charts(s,p->a,chart);
            used+=ahb_node_charts(s,p->b,chart+used);p->charts=n;
            if(used!=n){p->failed=1;failed++;Arena_restore(arena,mark);continue;}
            qsort(chart,n,sizeof *chart,ahb_index_order);
            p->failed=AsmWinding_union(s->winding,s->run,scratch,chart,n,s->owner,p->a,p->b,
                s->rel_first,s->rel_list,&p->old_value);
            if(!p->failed)p->failed=AsmWinding_union_chart_barrier(fresh,s->run,scratch,chart,n,s->owner,p->a,p->b,
                s->rel_first,s->rel_list,spans,&p->new_value);
            if(!p->failed){
                for(size_t k=0;k<n;k++)owner[chart[k]]=p->a;
                p->failed=AsmWinding_union_chart_barrier(fresh,s->run,scratch,chart,n,owner,p->a,p->a,
                    s->rel_first,s->rel_list,spans,&p->whole);
                for(size_t k=0;k<n;k++)owner[chart[k]]=SIZE_MAX;
            }
            failed+=(p->failed!=0);Arena_free(scratch);Arena_restore(arena,mark);
            if(i%1000==0)fprintf(stderr,"[orch] status Connection review: evaluated frontier row %d of %zu\n",i+1,count);
        }
        Arena_dispose(&scratch);Arena_dispose(&arena);
    }
    return failed?-1:0;
}

int AsmRepair_reference_connections_case(const char *dir,const char *chain,const char *output)
{
    Arena_T arena=Arena_new(),aux=Arena_new();AsmRun run={0};AhbState state={0};
    HbmResume resume={0};HbrReader reader={0};AsmWinding measured={0};AsmWindingChartSpan *spans=NULL;
    char parent[65],path[2048],tmp[2048],report[2048];FILE *fp=NULL;int rc=-1;
    double started=ves_clock_sec();size_t pairs_n=0,unsupported=0,within=0,excluded=0,cleared=0,retained=0,disagreement=0;
    if(hbm_path(report,output,"review.json"))goto done;
    fp=fopen(report,"rb");if(fp){fclose(fp);fp=NULL;goto done;}
    if(hbr_restore(dir,chain,arena,aux,&run,&state,&resume,&reader,parent) || !state.winding)goto done;
    uint8_t *selected=ARENA_CALLOC(arena,run.n_charts,1);
    for(size_t c=0;c<run.n_charts;c++)selected[c]=(uint8_t)(state.owner[c]!=SIZE_MAX && ahb_active(&state,state.owner[c]));
    HbwCompare *pairs=ARENA_CALLOC(arena,run.n_rels?run.n_rels:1,sizeof *pairs);
    for(size_t r=0;r<run.n_rels;r++){
        const AsmRelation *p=run.rels+r;
        if(p->a<0 || p->b<0 || (size_t)p->a>=run.n_charts || (size_t)p->b>=run.n_charts)goto done;
        if(!selected[p->a] || !selected[p->b]){excluded++;continue;}
        size_t a=state.owner[p->a],b=state.owner[p->b];
        if(a==b){within++;continue;}
        if(p->corr_count<=0){unsupported++;continue;}
        if(a>b){size_t t=a;a=b;b=t;}pairs[pairs_n].a=a;pairs[pairs_n++].b=b;
    }
    qsort(pairs,pairs_n,sizeof *pairs,hbw_pair_order);size_t unique=0;
    for(size_t i=0;i<pairs_n;i++)if(!unique || hbw_pair_order(pairs+i,pairs+unique-1))pairs[unique++]=pairs[i];
    pairs_n=unique;
    fprintf(stderr,"[orch] stage connection_sources: Measuring original normals for %zu frontier pairs\n",pairs_n);
    if(hbs_source_normals(arena,&state,&reader,selected,&measured,&spans) || reader.failed)goto done;
    fprintf(stderr,"[orch] stage connection_frontier: Reviewing all %zu supported frontier pairs\n",pairs_n);
    if(hbc_review_rows(&state,&measured,spans,pairs,pairs_n))goto done;
    ves_mkdir(output);
    if(hbm_path(path,output,"ownership.csv") || snprintf(tmp,sizeof tmp,"%s.tmp",path)>=(int)sizeof tmp)goto done;
    fp=fopen(tmp,"wb");if(!fp)goto done;
    fputs("chart,owner,active,cube,parent,flags,area,vertices,faces,z,y,x,z0,y0,x0,z1,y1,x1,normal_span_valid,normal_lower,normal_upper\n",fp);
    for(size_t c=0;c<run.n_charts;c++){
        const AsmChart *p=run.charts+c;const AsmWindingChartSpan *b=spans+c;
        fprintf(fp,"%zu,%lld,%u,%d,%d,%u,%.17g,%zu,%zu,%.17g,%.17g,%.17g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%u,%.9g,%.9g\n",
            c,state.owner[c]==SIZE_MAX?-1:(long long)state.owner[c],(unsigned)selected[c],p->cube,p->parent,p->flags,p->area3d,
            p->nv,p->nf,p->centroid[0],p->centroid[1],p->centroid[2],p->bbox_lo[0],p->bbox_lo[1],p->bbox_lo[2],
            p->bbox_hi[0],p->bbox_hi[1],p->bbox_hi[2],(unsigned)b->valid,(double)b->lower,(double)b->upper);
    }
    if(hbm_commit_file(fp,!ferror(fp),tmp,path)){fp=NULL;goto done;}fp=NULL;
    if(hbm_path(path,output,"all_relations.csv") || snprintf(tmp,sizeof tmp,"%s.tmp",path)>=(int)sizeof tmp)goto done;
    fp=fopen(tmp,"wb");if(!fp)goto done;
    fputs("relation,a,b,owner_a,owner_b,flags,correspondences,seam_length,rms,normal_gap,mean_gap,old_cross_valid,new_cross_valid\n",fp);
    for(size_t r=0;r<run.n_rels;r++){
        const AsmRelation *p=run.rels+r;size_t a=state.owner[p->a],b=state.owner[p->b];
        fprintf(fp,"%zu,%d,%d,%lld,%lld,%u,%d,%.17g,%.17g,%.17g,%.17g,%u,%u\n",r,p->a,p->b,
            a==SIZE_MAX?-1:(long long)a,b==SIZE_MAX?-1:(long long)b,p->flags,p->corr_count,p->seam_len,p->rms,p->normal_gap,
            p->mean_gap,(unsigned)state.winding->cross[r].valid,(unsigned)measured.cross[r].valid);
    }
    if(hbm_commit_file(fp,!ferror(fp),tmp,path)){fp=NULL;goto done;}fp=NULL;
    if(hbm_path(path,output,"frontier.csv") || snprintf(tmp,sizeof tmp,"%s.tmp",path)>=(int)sizeof tmp)goto done;
    fp=fopen(tmp,"wb");if(!fp)goto done;
    fputs("a,b,charts,area_a,area_b,old_fused,new_fused,whole_fused,new_unreached,whole_unreached,cancelled_folds,cycles,layer_clear,old_fused_a,old_fused_b,new_fused_a,new_fused_b\n",fp);
    for(size_t i=0;i<pairs_n;i++){
        const HbwCompare *p=pairs+i;
        int clear=!p->new_value.fused && !p->whole.fused && !p->new_value.unreached && !p->whole.unreached;
        cleared+=(p->old_value.fused && clear);retained+=(clear!=0);
        disagreement+=(!p->new_value.fused && p->whole.fused);
        fprintf(fp,"%zu,%zu,%zu,%.17g,%.17g,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%d,%d,%d,%d,%d\n",p->a,p->b,p->charts,
            state.node[p->a].area,state.node[p->b].area,p->old_value.fused,p->new_value.fused,p->whole.fused,
            p->new_value.unreached,p->whole.unreached,p->whole.cancelled_folds,p->whole.cycles,clear,
            p->old_value.fused_a,p->old_value.fused_b,p->whole.fused_a,p->whole.fused_b);
    }
    if(hbm_commit_file(fp,!ferror(fp),tmp,path)){fp=NULL;goto done;}fp=NULL;
    if(snprintf(tmp,sizeof tmp,"%s.tmp",report)>=(int)sizeof tmp)goto done;
    fp=fopen(tmp,"wb");if(!fp)goto done;
    fprintf(fp,"{\"schema\":\"native-complete-connection-review-v1\",\"checkpoint_sha256\":\"%s\","
        "\"charts\":%zu,\"relations\":%zu,\"frontier_pairs\":%zu,\"relations_within_root\":%zu,"
        "\"relations_with_excluded_chart\":%zu,\"frontier_relations_without_correspondences\":%zu,"
        "\"layer_clear_pairs\":%zu,\"old_refusals_cleared\":%zu,\"pair_pass_whole_fail\":%zu,"
        "\"charts_read\":%zu,\"seconds\":%.17g,\"geometry_changed\":false,\"published\":false,"
        "\"scope\":\"Every saved relation and current owner; every supported frontier pair. Layer-clear is not geometry acceptance.\"}\n",
        parent,run.n_charts,run.n_rels,pairs_n,within,excluded,unsupported,retained,cleared,disagreement,reader.reads,ves_clock_sec()-started);
    rc=hbm_commit_file(fp,!ferror(fp),tmp,report);fp=NULL;
done:
    if(fp)fclose(fp);hbr_cache_dispose(&reader);Arena_dispose(&aux);Arena_dispose(&arena);return rc;
}
