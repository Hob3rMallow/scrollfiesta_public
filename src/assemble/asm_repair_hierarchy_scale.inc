#include "asm_repair_pair_export.inc"

/* Read-only real-data merge benchmark. The immutable global graph remains in
 * memory, but only the two requested active roots load dense geometry. Root
 * membership is the checkpoint's placement_group, not a fresh graph solve.
 * This harness never publishes an assembly. The source-layer certificate uses
 * the whole checkpoint's axis and local pitch before restriction to two roots;
 * a small window must not silently change either measurement. */
int AsmRepair_window_case(const char *input,const char *index_path,const char *output,const double bounds[6])
{
    Arena_T arena=Arena_new();AsmRun graph={0},part={0};graph.arena=part.arena=arena;int rc=-1;
    for(int d=0;d<3;d++)if(!isfinite(bounds[2*d]) || !isfinite(bounds[2*d+1]) || !(bounds[2*d+1]>bounds[2*d]))goto done;
    AsmStoreIndex *index=AsmStore_open_index(arena,input,index_path);
    if(!index || AsmStore_index_graph(index,&graph,NULL))goto done;
    uint8_t *keep=ARENA_CALLOC(arena,graph.n_charts,1);size_t selected=0;
    for(size_t c=0;c<graph.n_charts;c++){
        int inside=1;for(int d=0;d<3;d++){
            double x=graph.charts[c].centroid[d];inside=inside && isfinite(x) && x>=bounds[2*d] && x<bounds[2*d+1];
        }
        keep[c]=(uint8_t)inside;selected+=(size_t)inside;
    }
    size_t *global=NULL;if(!selected || AsmStore_write_index_subset(output,index,&graph,keep,&part,&global))goto done;
    /* Selection owns a whole source chart by its centroid, so adjacent
     * half-open windows never duplicate or cut a chart's original faces. */
    char path[2048],tmp[2048];
    if(snprintf(path,sizeof path,"%s.charts.csv",output)>=(int)sizeof path || snprintf(tmp,sizeof tmp,"%s.tmp",path)>=(int)sizeof tmp)goto done;
    FILE *fp=fopen(tmp,"wb");if(!fp)goto done;int okay=fputs("local,source,source_group\n",fp)>=0;size_t faces=0;
    for(size_t c=0;c<part.n_charts;c++){
        faces+=part.charts[c].nf;
        if(fprintf(fp,"%zu,%zu,%d\n",c,global[c],graph.charts[global[c]].placement_group)<0)okay=0;
    }
    if(hbm_commit_file(fp,okay,tmp,path))goto done;
    size_t external=0;for(size_t i=0;i<graph.n_rels;i++)external+=keep[graph.rels[i].a]!=keep[graph.rels[i].b];
    if(snprintf(path,sizeof path,"%s.window.json",output)>=(int)sizeof path || snprintf(tmp,sizeof tmp,"%s.tmp",path)>=(int)sizeof tmp)goto done;
    fp=fopen(tmp,"wb");if(!fp)goto done;char key[65];okay=!hbm_tail(index_path,key);
    if(okay)okay=fprintf(fp,"{\"schema\":\"assembly-window-v1\",\"source_index_sha256\":\"%s\",\"charts\":%zu,\"faces\":%zu,"
        "\"bounds_zyx\":[%.17g,%.17g,%.17g,%.17g,%.17g,%.17g],\"external_relations\":%zu,\"global_certificate\":false}\n",
        key,part.n_charts,faces,bounds[0],bounds[1],bounds[2],bounds[3],bounds[4],bounds[5],external)>=0;
    if(hbm_commit_file(fp,okay,tmp,path))goto done;
    fprintf(stderr,"[assembly window] %zu charts, %zu faces; %zu external relations remain in the parent graph\n",part.n_charts,faces,external);
    rc=0;
done:
    Arena_dispose(&arena);return rc;
}

static int ahb_bench_geometry(void *context,size_t chart,Arena_T arena,AsmChart *out)
{
    return AsmStore_index_chart((const AsmStoreIndex *)context,chart,arena,out);
}

int AsmRepair_pair_bench_case(const char *input,const char *index_path,const char *pairs,const char *output,double seconds)
{
    Arena_T graph_arena=Arena_new(),arena=Arena_new();AsmRun graph={0};graph.arena=graph_arena;
    int rc=-1,old_threads=AsmField_threads(1);FILE *in=NULL,*out=NULL,*layers=NULL;uint8_t *has_uv=NULL;
    double connection_ratio=0;size_t escalation=0;
    const char *ratio_env=getenv("VES_ASSEMBLY_PAIR_METRIC_RATIO"),*level_env=getenv("VES_ASSEMBLY_PAIR_ESCALATE");
    if(ratio_env && *ratio_env){
        char *end=NULL;connection_ratio=strtod(ratio_env,&end);
        if(end==ratio_env || *end || !isfinite(connection_ratio) || !(connection_ratio>1))goto done;
    }
    if(level_env && *level_env){
        char *end=NULL;unsigned long level=strtoul(level_env,&end,10);
        if(end==level_env || *end || level>ASM_REPAIR_HIERARCHY_BUDGET_LEVELS)goto done;
        escalation=(size_t)level;
    }
    fprintf(stderr,"[pair bench] recovery metric ratio %.9g (0 = historical regimen); escalation %zu; original within10/25 audit remains literal\n",connection_ratio,escalation);
    AsmStoreIndex *index=AsmStore_open_index(graph_arena,input,index_path);
    if(!index || AsmStore_index_graph(index,&graph,&has_uv))goto done;
    char hits[2048],path[2048],tmp[2048],key[65];AsmWinding whole={0};AsmWindingStats stats={0};
    if(ahb_sibling_path(input,"stage2_layer_hits.csv",hits,sizeof hits) || hbm_tail(index_path,key))goto done;
    fprintf(stderr,"[pair bench] measuring source-layer certificate over all %zu charts; geometry read in bounded batches\n",graph.n_charts);
    if(AsmWinding_build_reader(graph_arena,&graph,hits,&whole,&stats,ahb_bench_geometry,index) || !stats.pairs_valid){
        fprintf(stderr,"[pair bench] no complete source-layer certificate; refusing diagnostic without it\n");goto done;
    }
    fprintf(stderr,"[pair bench] global source context: %zu valid layer pairs, %zu walls, %zu crossings; %.3f s\n",
        stats.pairs_valid,stats.pairs_wall,stats.rels_valid,stats.seconds);
    ves_ensure_parent_dir(output);
    if(snprintf(path,sizeof path,"%s.winding.json",output)>=(int)sizeof path ||
       snprintf(tmp,sizeof tmp,"%s.tmp",path)>=(int)sizeof tmp)goto done;
    FILE *receipt=fopen(tmp,"wb");if(!receipt)goto done;
    int recorded=fprintf(receipt,"{\"schema\":\"pair-bench-global-winding-v1\",\"source_index_sha256\":\"%s\","
        "\"charts\":%zu,\"relations\":%zu,\"pairs_valid\":%zu,\"walls\":%zu,\"crossings\":%zu,"
        "\"axis_zyx\":[%.17g,%.17g,%.17g],\"seconds\":%.9g,\"fold_witnesses\":%zu,\"diagnostic_only\":true}\n",
        key,whole.n_charts,whole.n_rels,stats.pairs_valid,stats.pairs_wall,stats.rels_valid,
        whole.axis[0],whole.axis[1],whole.axis[2],stats.seconds,stats.fold_witnesses)>=0;
    if(hbm_commit_file(receipt,recorded,tmp,path))goto done;
    in=fopen(pairs,"rb");if(!in)goto done;ves_ensure_parent_dir(output);out=fopen(output,"wb");if(!out)goto done;
    if(snprintf(path,sizeof path,"%s.layers.csv",output)>=(int)sizeof path || !(layers=fopen(path,"wb")))goto done;
    int okay=fputs("left,right,chart_a,chart_b,area_a,area_b\n",layers)>=0 &&
        fputs("left,right,charts,faces,read_seconds,survey_seconds,fix_seconds,status,uv_candidate,reason,rigid_conflicts,best_conflicts,rigid_contact_area,best_contact_area,refit,surface_proposal,source_layer_certificate,required_interface,source_layer_conflicts,source_loss_lower_bound,layer_tested,layer_fused,layer_duplicates,layer_unreached,layer_cycles,pairs_recorded,layer_cancelled_folds,connection_metric_ratio,escalation\n",out)>=0;
    char line[256];size_t cases=0;int chart_pairs=0;
    while(okay && fgets(line,sizeof line,in)){
        if(!cases && !strncmp(line,"left,right",10))continue;
        if(!cases && !strncmp(line,"chart_a,chart_b",15)){chart_pairs=1;continue;}
        unsigned long long left=0,right=0;char extra;
        if(sscanf(line,"%llu,%llu %c",&left,&right,&extra)!=2 || left==right || left>INT32_MAX || right>INT32_MAX){okay=0;break;}
        if(chart_pairs){
            if(left>=graph.n_charts || right>=graph.n_charts ||
               graph.charts[left].placement_group<0 || graph.charts[right].placement_group<0){okay=0;break;}
            unsigned long long a=left,b=right;
            left=(unsigned long long)graph.charts[a].placement_group;right=(unsigned long long)graph.charts[b].placement_group;
            fprintf(stderr,"[pair bench] source charts %llu + %llu -> active roots %llu + %llu\n",a,b,left,right);
            if(left==right){fprintf(stderr,"[pair bench] same root: no cross-root recovery needed here\n");continue;}
        }
        Arena_free(arena);uint8_t *keep=ARENA_CALLOC(arena,graph.n_charts,1);size_t sides[2]={0,0};
        for(size_t c=0;c<graph.n_charts;c++){
            const AsmChart *ch=graph.charts+c;
            if(!has_uv[c] || !ch->placed || ch->placement_state==ASM_PLACE_NONE || (ch->flags&ASM_CHART_EXCLUDED_MASK))continue;
            if(ch->placement_group==(int32_t)left){keep[c]=1;sides[0]++;}
            else if(ch->placement_group==(int32_t)right){keep[c]=1;sides[1]++;}
        }
        if(!sides[0] || !sides[1]){fprintf(stderr,"[pair bench] %llu + %llu are not two populated active roots\n",left,right);okay=0;break;}
        double started=ves_clock_sec();AsmRun run={0};run.arena=arena;size_t *global=NULL;
        if(AsmStore_index_subset(index,&graph,keep,&run,&global)){okay=0;break;}
        double read_seconds=ves_clock_sec()-started;AhbState state={0};
        if(ahb_init(&state,&run,arena)){okay=0;break;}
        state.connection_metric_ratio=connection_ratio;
        AsmWinding winding={0};
        if(AsmWinding_subset(arena,&whole,&graph,&run,global,&winding)){okay=0;break;}
        state.winding=&winding;
        const char *rejoin=getenv("VES_ASSEMBLY_PAIR_SOURCE_REJOIN");
        if(rejoin && *rejoin && strtol(rejoin,NULL,10)){
            size_t cross=0,layer=ahb_rejoin_start(&run,1,1,&cross);ahb_index(&state);
            fprintf(stderr,"[pair bench] diagnostic source obligations: %zu layer-cut, %zu cross-wrap; full global layer certificate retained\n",layer,cross);
        }
        size_t roots[2]={SIZE_MAX,SIZE_MAX},faces=0;
        for(size_t c=0;c<run.n_charts;c++){
            int side=graph.charts[global[c]].placement_group==(int32_t)right;
            if(!run.charts[c].placed_uv){okay=0;break;}
            faces+=run.charts[c].nf;ahb_leaf_register(&state,c,run.charts[c].placed_uv);
            if(roots[side]==SIZE_MAX)roots[side]=c;
            else{
                AhbPlan p={0};p.x=p.anchor=roots[side];p.y=p.core=c;
                roots[side]=ahb_publish_rigid(&state,&p);if(roots[side]==SIZE_MAX){okay=0;break;}
            }
        }
        if(!okay)break;
        size_t sole=0;ahb_join_prepare(&state,&sole);
        state.budget_level=escalation;
        if(escalation)state.work_budget=1;
        size_t *all=ARENA_ALLOC(arena,run.n_charts*sizeof *all);
        for(size_t c=0;c<run.n_charts;c++)all[c]=c;
        int32_t *fused=ARENA_ALLOC(arena,2*ASM_WINDING_FUSED_CAP*sizeof *fused);size_t nfused=0;
        AsmWindingVerdict layers_verdict={0};
        if(AsmWinding_union_fused(&winding,&run,arena,all,run.n_charts,state.owner,roots[0],roots[1],
             state.rel_first,state.rel_list,&layers_verdict,fused,ASM_WINDING_FUSED_CAP,state.duplicates,&nfused)){okay=0;break;}
        for(size_t k=0;k<nfused;k++){
            size_t a=(size_t)fused[2*k],b=(size_t)fused[2*k+1];
            if(fprintf(layers,"%llu,%llu,%zu,%zu,%.17g,%.17g\n",left,right,global[a],global[b],
                 run.charts[a].area3d,run.charts[b].area3d)<0)okay=0;
        }
        if(!okay || fflush(layers)){okay=0;break;}
        AhbPlan p={0};p.x=roots[0];p.y=roots[1];AhbWork work=ahb_work(arena,run.n_charts);AhbFix fix={0};
        double deadline=ves_clock_sec()+seconds;ahb_survey(&state,&p,&work,deadline,1,0);p.origin=p.anchor;
        if(p.status==1)ahb_fix_compute(&state,&p,&work,deadline,1,&fix);
        const AhbEval *best=p.status==1?&fix.out.best:&p.eval;
        int candidate=p.status==0 || (p.status==1 && ahb_fix_accepted(&state,&p,&fix));
        const char *reason=p.status==1?fix.out.reason:p.reason;if(!reason)reason="unavailable";
        okay=fprintf(out,"%llu,%llu,%zu,%zu,%.9g,%.9g,%.9g,%d,%d,%s,%zu,%zu,%.9g,%.9g,%d,%d,global_context_diagnostic_only,%zu,%zu,%.17g,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%.17g,%zu\n",
            left,right,run.n_charts,faces,read_seconds,p.seconds,fix.seconds,p.status,candidate,reason,
            ahb_conflicts(&p.eval),ahb_conflicts(best),p.eval.contact_area,best->contact_area,p.refit,ahb_surface_enabled(),
            p.interface,p.fused,p.layer_loss_bound,layers_verdict.tested,layers_verdict.fused,layers_verdict.double_surface,
            layers_verdict.unreached,layers_verdict.cycles,nfused,layers_verdict.cancelled_folds,connection_ratio,escalation)>=0 && !fflush(out);
        fprintf(stderr,"[pair bench] %llu + %llu: %zu charts / %zu faces; read %.3f, survey %.3f, correction %.3f s; UV candidate %d (%s)\n",
            left,right,run.n_charts,faces,read_seconds,p.seconds,fix.seconds,candidate,reason);
        const char *export_root=getenv("VES_ASSEMBLY_PAIR_EXPORT");
        if(okay && export_root && *export_root && (p.status==0 || (p.status==1 && fix.computed))){
            if(ahb_pair_export(&state,&p,NULL,global,export_root,left,right,"rigid") ||
               (p.status==1 && ahb_pair_export(&state,&p,&fix,global,export_root,left,right,"best")))okay=0;
        }
        ahb_fix_free(&fix);ahb_verdict_free(&p.verdict);cases++;
    }
    if(ferror(in))okay=0;if(okay && cases)rc=0;
done:
    if(in && fclose(in))rc=-1;if(out && fclose(out))rc=-1;if(layers && fclose(layers))rc=-1;
    AsmField_threads(old_threads);Arena_dispose(&arena);Arena_dispose(&graph_arena);return rc;
}
