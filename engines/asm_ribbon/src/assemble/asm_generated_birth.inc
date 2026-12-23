/* The contact check reads only its group's charts and their intrachart cuts.
 * Keep their vertex/face order and original correspondence ranges. Give the
 * proposed birth the last chart slot. All mesh storage remains shared. */
static int agj_birth_view(Arena_T arena,const AsmRun *run,const size_t **members,size_t n,
                          const AgjCutIndex *cuts,AsmRun *view)
{
    const size_t *charts=*members;
    if(run->n_charts>INT32_MAX || run->n_charts+1>SIZE_MAX/sizeof(AsmChart) || n>run->n_charts)return -1;
    *view=*run;
    size_t n_cut=0;
    for(size_t k=0;cuts && k<n;k++){
        size_t id=charts[k];
        if(id>=run->n_charts)return -1;
        /* The pass supplies sorted, distinct members. Preserve the general
         * contact check's duplicate detection for other callers. */
        if(k && id<=charts[k-1]){cuts=NULL;break;}
        if(cuts->start)n_cut+=cuts->start[id+1]-cuts->start[id];
    }
    view->n_charts=(cuts?n:run->n_charts)+1;
    view->charts=ARENA_ALLOC(arena,view->n_charts*sizeof *view->charts);
    if(cuts){
        size_t *local=ARENA_ALLOC(arena,(n?n:1)*sizeof *local);
        view->rels=n_cut?ARENA_ALLOC(arena,n_cut*sizeof *view->rels):NULL;view->n_rels=0;
        for(size_t k=0;k<n;k++){
            size_t id=charts[k];local[k]=k;view->charts[k]=run->charts[id];view->charts[k].id=(int32_t)k;
            if(cuts->start)for(size_t j=cuts->start[id];j<cuts->start[id+1];j++){
                AsmRelation *r=view->rels+view->n_rels++;
                *r=run->rels[cuts->list[j]];r->a=r->b=(int32_t)k;
            }
        }
        *members=local;
    }else if(run->n_charts)memcpy(view->charts,run->charts,run->n_charts*sizeof *view->charts);
    return 0;
}

/* A membrane has not become retained material until this complete-domain
 * check passes. Existing charts keep their original boundaries/aliases; the
 * candidate keeps its own full topology, never artificial per-tile rims. */
static int agj_birth_check(Arena_T arena,const AsmRun *run,const size_t *charts,size_t n,
                           const AlfOut *candidate,AgjContactStats *stats,size_t *metric_bad,const AgjCutIndex *cuts)
{
    memset(stats,0,sizeof *stats);*metric_bad=0;if(!candidate->nf)return 0;
    Arena_Mark mark=Arena_save(arena);int rc=-1;
    AsmRun view;
    if(agj_birth_view(arena,run,&charts,n,cuts,&view))goto out;
    size_t id=view.n_charts-1;
    AsmChart *birth=view.charts+id;memset(birth,0,sizeof *birth);
    birth->id=(int32_t)id;birth->parent=-1;birth->placed=1;birth->placement_state=ASM_PLACE_ROOT;
    birth->nv=candidate->nv;birth->nf=candidate->nf;birth->xyz=candidate->xyz;
    birth->faces=candidate->faces;birth->placed_uv=candidate->uv;
    /* Registration requires the chart's local coordinate storage even though
     * every query below uses its unquantized placed coordinates. */
    if(birth->nv>INT32_MAX || birth->nv>SIZE_MAX/(2*sizeof(float)))goto out;
    birth->uv=ARENA_ALLOC(arena,2*birth->nv*sizeof *birth->uv);
    for(size_t v=0;v<2*birth->nv;v++)birth->uv[v]=(float)birth->placed_uv[v];
    for(size_t t=0;t<birth->nf;t++){
        AsmChart face=*birth;face.nf=1;face.faces=birth->faces+3*t;AsmMetricFace ref;double lo=0,hi=0;
        if(AsmMetric_prepare(&face,&ref)||!agj_fine_sigma(birth->placed_uv,face.faces,&ref,&lo,&hi)||
           !AsmMetric_in_band(lo,hi,1.0/ASM_SOLID_FILL_SIGMA,ASM_SOLID_FILL_SIGMA)){
            if(!*metric_bad){
#pragma omp critical(agj_fine_log)
                {
                    fprintf(stderr,"[generated birth metric] first bad face %zu sigma %.17g %.17g;",t,lo,hi);
                    for(int k=0;k<3;k++){size_t v=(size_t)face.faces[k];fprintf(stderr," xyz %.9g %.9g %.9g uv %.17g %.17g;",
                        birth->xyz[3*v],birth->xyz[3*v+1],birth->xyz[3*v+2],birth->placed_uv[2*v],birth->placed_uv[2*v+1]);}
                    fputc('\n',stderr);
                }
            }
            (*metric_bad)++;
        }
    }
    AgjContactTransfer contact;
    if(agj_contact_new(arena,&view,charts,n,&id,1,&contact))goto out;
    size_t first_birth=contact.nf-candidate->nf;
    /* The isolated candidate baseline must itself be clear. Existing source
     * contacts are ledgered separately and cannot veto an unrelated birth. */
    size_t self=0;for(size_t k=0;k<contact.n_hits;k++)self+=contact.hits[k].a>=first_birth;
    rc=agj_contact_check(&contact,stats) || self || *metric_bad;
    if(self)stats->new_pairs+=self;
out:
    Arena_restore(arena,mark);return rc;
}

static void agj_birth_out_free(AlfOut *out)
{free(out->xyz);free(out->uv);free(out->faces);free(out->chart);memset(out,0,sizeof *out);}

/* Reject an unsafe coarse proposal before it becomes material, then rebuild
 * the actual uncovered fine domain from retained triangles and observed CT.
 * This keeps every existing source/grow/fill face and all fixed XYZ anchors. */
static int agj_birth_fine_fallback(Arena_T arena,const AsmRun *run,const size_t *charts,size_t n,
                                  int32_t group,const ApgEvidence *ev,const ApgHash *hash,AlfOut *proposal,
                                  int coarse_incomplete,const AgjCutIndex *cuts)
{
    AgjContactStats contact;size_t metric=0;
    int refused=agj_birth_check(arena,run,charts,n,proposal,&contact,&metric,cuts);
    if(refused<0)return -1;
    if(!refused&&!coarse_incomplete)return 0;
    size_t old_faces=proposal->nf;AlfOut fine={0};AlfStats fill={0};
    int rc=alf_piece(arena,run,charts,n,&fine,&fill,ev,hash,NULL,group,NULL,NULL,0,NULL,1);
    if(rc){agj_birth_out_free(&fine);return -1;}
    AgjContactStats after;size_t fine_metric=0;
    int fine_bad=agj_birth_check(arena,run,charts,n,&fine,&after,&fine_metric,cuts);
#pragma omp critical(agj_fine_log)
    fprintf(stderr,"[generated birth] group %d: coarse %zu faces, %zu new/worsened material pairs, %zu metric failures, incomplete %d; fine %zu faces, %zu new/worsened pairs, %zu metric failures, %zu frame-unknown holes; %s\n",
        group,old_faces,contact.new_pairs+contact.worsened,metric,coarse_incomplete,fine.nf,
        after.new_pairs+after.worsened,fine_metric,fill.holes_frame_unknown,fine_bad?"UNQUALIFIED; retained material unchanged":"fine proposal accepted");
    if(fine_bad){agj_birth_out_free(&fine);return -1;}
    agj_birth_out_free(proposal);*proposal=fine;return 0;
}

/* SOLID has finished moving every chart and rebuilding the shared hash. Each
 * worker owns only its group's proposal; retained charts and the hash are read
 * only. Fine fallback needs private evidence handles as well as scratch.
 * Merge proposals in group order only after all workers succeed. */
static int agj_birth_groups(const AsmRun *run,size_t n_pieces,const size_t *members,
                            const size_t *first,const size_t *count,const ApgEvidence *ev,
                            const ApgHash *hash,AlfOut *mems,const uint8_t *incomplete,
                            const uint8_t *gactive,AsmProgress *progress)
{
    int bad=0;
    size_t *start=NULL,*list=NULL;
    /* (gw4) largest first, as the SOLID pass: agj_groups_largest_first; the merges stay in group order (the caller) */
    size_t *border=NULL,n_border=0;
    if(agj_groups_largest_first(run,members,first,count,gactive,n_pieces,&border,&n_border))return -1;
    const long nbq=(long)n_border;
    /* A malformed global cut must still reach the original validator. */
    int indexed=!run->n_rels || !agj_cut_index_build(run,&start,&list);
    const AgjCutIndex cuts={start,list};
#pragma omp parallel num_threads(alf_threads()) reduction(|:bad)
    {
        Arena_T arena=Arena_new();ApgEvidence evidence={0};long bq=0;
        /* bad is thread-private until the reduction: a failed worker skips
         * further groups, and no unsynchronized shared failure flag is read. */
        if(ev && apg_evidence_clone(ev,&evidence))bad=1;
#pragma omp for schedule(dynamic,1)
        for(bq=0;bq<nbq;bq++){
            const long p=(long)border[bq];
            if(bad || (!mems[p].nf&&!incomplete[p]))continue;
            if(agj_birth_fine_fallback(arena,run,members+first[p],count[p],(int32_t)p,
                                      ev?&evidence:NULL,hash,mems+p,incomplete[p],indexed?&cuts:NULL))bad=1;
            alf_arena_renew(&arena);
            if(!bad)AsmProgress_step(progress,1);
        }
        apg_evidence_free(&evidence);Arena_dispose(&arena);
    }
    free(start);free(list);free(border);return bad?-1:0;
}

static int agj_birth_selftest(void)
{
    int failures=0;
    {
        int32_t face[]={0,1,2};double uv[]={0,0,1,0,0,1},hi,lo,area;
        float collapsed[]={0,0,0,1,0,0,2,0,0};
        agj_face_sigma(collapsed,face,uv,&hi,&lo,&area);
        int bad=AsmMetric_in_band(lo,hi,.5,2)||area!=0;
        float tiny[]={0,0,0,1e-8f,0,0,0,1e-8f,0};
        double tiny_uv[]={0,0,1e-8f,0,0,1e-8f};
        agj_face_sigma(tiny,face,tiny_uv,&hi,&lo,&area);
        bad|=!AsmMetric_in_band(lo,hi,1,1)||!(area>0);
        fprintf(stderr,"  generated birth rank: collapsed is invalid, tiny isometry retained: %s\n",bad?"FAIL":"ok");
        failures+=bad;
    }
    for(int test=0;test<4;test++){
        Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;
        float xyz[]={0,0,0,20,0,0,20,20,0,0,20,0};int32_t faces[]={0,1,2,0,2,3};
        double source_uv[]={0,0,20,0,20,20,0,20},birth_uv[8];float local[]={0,0,20,0,20,20,0,20};
        AsmChart ch={0};ch.id=0;ch.parent=-1;ch.placed=1;ch.placement_state=ASM_PLACE_ROOT;
        ch.nv=4;ch.nf=2;ch.xyz=xyz;ch.faces=faces;ch.uv=local;ch.placed_uv=source_uv;
        run.charts=&ch;run.n_charts=1;size_t id=0;
        for(int k=0;k<4;k++){birth_uv[2*k]=source_uv[2*k]+(test==1?30:test==2?20:0);birth_uv[2*k+1]=source_uv[2*k+1];}
        if(test==3)for(int k=0;k<8;k++)birth_uv[k]*=3;
        AlfOut birth={xyz,birth_uv,faces,NULL,4,2,4,2};AgjContactStats st;size_t metric=0;
        int rc=agj_birth_check(arena,&run,&id,1,&birth,&st,&metric,NULL),want=test==0||test==3;
        int bad=rc!=want||(test==0&&!st.new_pairs)||(test==3&&!metric);
        if(bad)fprintf(stderr,"  generated birth control %d FAIL (rc %d, pairs %zu, metric %zu)\n",test,rc,st.new_pairs,metric);
        failures+=bad;Arena_dispose(&arena);
    }
    fprintf(stderr,"  generated birth complete-boundary contacts, native metric, disjoint and seam controls: %s\n",failures?"FAIL":"ok");
    return failures;
}
