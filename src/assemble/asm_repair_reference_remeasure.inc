/* Read-only A/B of cached versus directly observed seam azimuths. The same
 * hierarchy, layer witnesses and geometry are used on both sides. This is a
 * diagnostic, not permission to publish a geometry or a proposed connection. */
typedef struct HbwCompare {
    size_t a,b,charts;
    AsmWindingVerdict old_value,new_value,whole;
    int failed;
} HbwCompare;

static int hbw_pair_order(const void *a,const void *b)
{
    const HbwCompare *x=a,*y=b;
    if(x->a!=y->a)return x->a<y->a?-1:1;
    return x->b<y->b?-1:x->b>y->b;
}

static int hbw_policy(const AsmWinding *w,const AhbState *s,Arena_T scratch,const size_t *chart,size_t n,
    const size_t *owner,size_t a,size_t b,AsmWindingVerdict *value,int policy)
{
    if(policy&4)return AsmWinding_union_barrier(w,s->run,scratch,chart,n,owner,a,b,s->rel_first,s->rel_list,value,policy&1);
    if(policy&2)return AsmWinding_union_fold_band(w,s->run,scratch,chart,n,owner,a,b,s->rel_first,s->rel_list,value,policy&1);
    if(policy&1)return AsmWinding_union_consensus(w,s->run,scratch,chart,n,owner,a,b,s->rel_first,s->rel_list,value);
    return AsmWinding_union(w,s->run,scratch,chart,n,owner,a,b,s->rel_first,s->rel_list,value);
}

static int hbw_compare_rows(const AhbState *s,const AsmWinding *fresh,HbwCompare *rows,size_t count,int consensus)
{
    if(count>INT32_MAX)return -1;
    int failed=0,workers=1;
#ifdef _OPENMP
    workers=omp_get_max_threads();if(workers>64)workers=64;
#endif
#pragma omp parallel num_threads(workers) reduction(+:failed)
    {
        Arena_T arena=Arena_new(),scratch=Arena_new();size_t nc=s->run->n_charts;
        size_t *owner=ARENA_ALLOC(arena,nc*sizeof *owner);
        for(size_t c=0;c<nc;c++)owner[c]=SIZE_MAX;
        int total=(int)count,i;
#pragma omp for schedule(dynamic,1)
        for(i=0;i<total;i++){
            HbwCompare *p=rows+i;size_t n=s->node[p->a].charts;
            if(p->a!=p->b)n+=s->node[p->b].charts;
            Arena_Mark mark=Arena_save(arena);size_t *chart=ARENA_ALLOC(arena,n*sizeof *chart);
            size_t used=ahb_node_charts(s,p->a,chart);
            if(p->a!=p->b)used+=ahb_node_charts(s,p->b,chart+used);
            if(used!=n){p->failed=1;failed++;Arena_restore(arena,mark);continue;}
            qsort(chart,n,sizeof *chart,ahb_index_order);p->charts=n;
            p->failed=AsmWinding_union(s->winding,s->run,scratch,chart,n,s->owner,p->a,p->b,
                s->rel_first,s->rel_list,&p->old_value);
            if(!p->failed)p->failed=hbw_policy(fresh,s,scratch,chart,n,s->owner,p->a,p->b,&p->new_value,consensus);
            /* Admission and the subsequent whole-root check must agree. */
            if(p->a!=p->b && !p->failed){
                for(size_t k=0;k<n;k++)owner[chart[k]]=p->a;
                p->failed=hbw_policy(fresh,s,scratch,chart,n,owner,p->a,p->a,&p->whole,consensus);
                for(size_t k=0;k<n;k++)owner[chart[k]]=SIZE_MAX;
            }else p->whole=p->new_value;
            failed+=(p->failed!=0);Arena_free(scratch);Arena_restore(arena,mark);
        }
        Arena_dispose(&scratch);Arena_dispose(&arena);
    }
    return failed?-1:0;
}

static void hbw_compare_json(FILE *fp,const AhbState *s,const HbwCompare *rows,size_t count)
{
    size_t old_fused=0,new_fused=0,cleared=0,introduced=0,disagreement=0,unreached_old=0,unreached_new=0;
    fputs("{\"count\":",fp);fprintf(fp,"%zu,\"changes\":[",count);int comma=0;
    for(size_t i=0;i<count;i++){
        const HbwCompare *p=rows+i;
        old_fused+=p->old_value.fused;new_fused+=p->new_value.fused;
        cleared+=(p->old_value.fused && !p->new_value.fused);
        introduced+=(!p->old_value.fused && p->new_value.fused);
        disagreement+=(!p->new_value.fused && p->whole.fused);
        unreached_old+=p->old_value.unreached;unreached_new+=p->new_value.unreached;
        if((p->a!=p->b || !p->whole.fused) && p->old_value.fused==p->new_value.fused && p->new_value.fused==p->whole.fused &&
           p->old_value.unreached==p->new_value.unreached)continue;
        fprintf(fp,"%s{\"a\":%zu,\"b\":%zu,\"charts\":%zu,\"area_a\":%.17g,\"area_b\":%.17g,\"old\":",
            comma?",":"",p->a,p->b,p->charts,s->node[p->a].area,s->node[p->b].area);comma=1;
        hbw_verdict(fp,&p->old_value);fputs(",\"new\":",fp);hbw_verdict(fp,&p->new_value);
        fputs(",\"whole\":",fp);hbw_verdict(fp,&p->whole);fputc('}',fp);
    }
    fprintf(fp,"],\"old_fused_pairs\":%zu,\"new_fused_pairs\":%zu,\"cleared_rows\":%zu,"
        "\"newly_refused_rows\":%zu,\"pair_pass_whole_fail\":%zu,\"old_unreached\":%zu,\"new_unreached\":%zu}",
        old_fused,new_fused,cleared,introduced,disagreement,unreached_old,unreached_new);
}

static int hbw_remeasure_selftest(void)
{
    AsmChart chart[2]={0};AsmRelation rel={0};rel.a=0;rel.b=1;rel.seam_len=10;
    AsmRun run={0};run.charts=chart;run.n_charts=2;run.rels=&rel;run.n_rels=1;
    size_t owner[]={0,1},next[]={SIZE_MAX,SIZE_MAX},first[]={0,1,2},list[]={0,0};
    AsmWindingCross old_cross={0},new_cross={0};old_cross.valid=new_cross.valid=1;new_cross.cross=3.14159265f;
    AsmWindingPair pair={0};pair.a=0;pair.b=1;pair.wall=pair.valid=1;pair.via=-1;
    AsmWinding old={0};old.n_charts=2;old.n_rels=old.n_pairs=1;old.cross=&old_cross;
    old.pair=&pair;old.pair_first=first;old.pair_list=list;AsmWinding fresh=old;fresh.cross=&new_cross;
    AhbNode node[2]={0};for(size_t n=0;n<2;n++){node[n].head=node[n].tail=n;node[n].charts=1;}
    AhbState s={0};s.run=&run;s.winding=&old;s.node=node;s.nodes=2;s.owner=owner;s.next=next;s.rel_first=first;s.rel_list=list;
    HbwCompare row={0};row.b=1;
    int bad=hbw_compare_rows(&s,&fresh,&row,1,0) || row.charts!=2 || row.old_value.fused!=1 ||
        row.new_value.fused || row.whole.fused || row.new_value.folds!=1 || owner[0]!=0 || owner[1]!=1 || old_cross.cross!=0;
    bad|=hbw_compare_rows(&s,&fresh,&row,1,1) || row.new_value.fused || row.whole.fused || row.new_value.folds!=1;
    bad|=hbw_compare_rows(&s,&old,&row,1,1) || row.new_value.fused!=1 || row.whole.fused!=1;
    row.a=row.b=0;bad|=hbw_compare_rows(&s,&fresh,&row,1,1) || row.charts!=1 || row.old_value.tested || row.new_value.tested;
    fprintf(stderr,"  reference seam remeasurement comparison preserves ownership: %s\n",bad?"FAIL":"passed");return bad;
}

static int hbw_compare_case(const char *dir,const char *chain,const char *output,int remeasure,int consensus)
{
    Arena_T arena=Arena_new(),aux=Arena_new();AsmRun run={0};AhbState state={0};HbmResume resume={0};HbrReader reader={0};
    AsmWinding fresh={0};AsmWindingStats stats={0};char parent[65],tmp[2048];FILE *fp=NULL;int rc=-1;
    double started=ves_clock_sec();
    if(hbr_restore(dir,chain,arena,aux,&run,&state,&resume,&reader,parent) || !state.winding)goto done;
    fresh=*state.winding;
    if(remeasure && (AsmWinding_remeasure_crosses(arena,&run,state.winding,hbr_read_chart,&reader,&fresh,&stats) || reader.failed))goto done;
    size_t changed=0,lost=0,gained=0,old_valid=0,new_valid=0;
    for(size_t r=0;r<run.n_rels;r++){
        const AsmWindingCross *a=state.winding->cross+r,*b=fresh.cross+r;
        old_valid+=(a->valid!=0);new_valid+=(b->valid!=0);lost+=(a->valid && !b->valid);gained+=(!a->valid && b->valid);
        if(a->valid && b->valid && fabs(((double)a->lift_a+a->cross-a->lift_b)-((double)b->lift_a+b->cross-b->lift_b))>1e-5)changed++;
    }
    HbwCompare *roots=ARENA_CALLOC(arena,state.roots,sizeof *roots);size_t nr=0;
    for(size_t n=0;n<state.nodes;n++)if(ahb_active(&state,n)){if(nr>=state.roots)goto done;roots[nr].a=roots[nr].b=n;nr++;}
    if(nr!=state.roots)goto done;
    fprintf(stderr,"[orch] stage winding_compare_roots: Comparing %zu unchanged roots\n",nr);
    if(hbw_compare_rows(&state,&fresh,roots,nr,consensus))goto done;
    HbwCompare *pairs=ARENA_CALLOC(arena,run.n_rels?run.n_rels:1,sizeof *pairs);size_t np=0;
    for(size_t r=0;r<run.n_rels;r++){
        const AsmRelation *p=run.rels+r;
        if(p->a<0 || p->b<0 || (size_t)p->a>=run.n_charts || (size_t)p->b>=run.n_charts || p->corr_count<=0)continue;
        size_t a=state.owner[p->a],b=state.owner[p->b];
        if(a==b || a==SIZE_MAX || b==SIZE_MAX || !ahb_active(&state,a) || !ahb_active(&state,b))continue;
        if(a>b){size_t t=a;a=b;b=t;}pairs[np].a=a;pairs[np].b=b;np++;
    }
    qsort(pairs,np,sizeof *pairs,hbw_pair_order);size_t unique=0;
    for(size_t i=0;i<np;i++)if(!unique || hbw_pair_order(pairs+i,pairs+unique-1))pairs[unique++]=pairs[i];
    np=unique;fprintf(stderr,"[orch] stage winding_compare_interfaces: Comparing %zu neighbouring root pairs\n",np);
    if(hbw_compare_rows(&state,&fresh,pairs,np,consensus))goto done;
    if(snprintf(tmp,sizeof tmp,"%s.tmp",output)>=(int)sizeof tmp)goto done;
    ves_ensure_parent_dir(output);fp=fopen(tmp,"wb");if(!fp)goto done;
    fprintf(fp,"{\"schema\":\"reference-observed-seam-comparison-v1\",\"checkpoint_sha256\":\"%s\","
        "\"geometry_changed\":false,\"layer_witnesses_changed\":false,\"seams_remeasured\":%s,\"consensus_frame\":%s,\"fold_band\":%s,\"fold_barrier\":%s,\"charts_read\":%zu,\"wall_seconds\":%.17g,"
        "\"seams\":{\"total\":%zu,\"old_valid\":%zu,\"new_valid\":%zu,\"changed_offset\":%zu,\"lost_support\":%zu,\"gained_support\":%zu},\"roots\":",
        parent,remeasure?"true":"false",(consensus&1)?"true":"false",(consensus&2)?"true":"false",(consensus&4)?"true":"false",reader.reads,ves_clock_sec()-started,run.n_rels,old_valid,new_valid,changed,lost,gained);
    hbw_compare_json(fp,&state,roots,nr);fputs(",\"interfaces\":",fp);hbw_compare_json(fp,&state,pairs,np);
    fputs(",\"scope\":\"Winding-only comparison; geometry, contact, seam and metric acceptance still required.\"}\n",fp);
    rc=hbm_commit_file(fp,!ferror(fp),tmp,output);fp=NULL;
    fprintf(stderr,"[assembly winding remeasure] %zu changed offsets, %zu unsupported; %.3f seconds\n",changed,lost,ves_clock_sec()-started);
done:
    if(fp)fclose(fp);hbr_cache_dispose(&reader);Arena_dispose(&aux);Arena_dispose(&arena);return rc;
}

int AsmRepair_reference_remeasure_case(const char *dir,const char *chain,const char *output)
{return hbw_compare_case(dir,chain,output,1,0);}

int AsmRepair_reference_frame_case(const char *dir,const char *chain,const char *output)
{return hbw_compare_case(dir,chain,output,0,1);}

int AsmRepair_reference_fold_band_case(const char *dir,const char *chain,const char *output)
{return hbw_compare_case(dir,chain,output,0,2);}

int AsmRepair_reference_barrier_case(const char *dir,const char *chain,const char *output)
{return hbw_compare_case(dir,chain,output,0,5);}
