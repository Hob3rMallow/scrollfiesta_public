/* A scheduling scope around one sheet. Source arrays, relations, exterior
 * placements and collision context are never removed to make a hole easier. */
typedef struct AssScope {
    size_t anchor,root,charts,represented;
    double represented_area;
} AssScope;

static int ass_scope(Arena_T arena,const AsmRun *run,int selected,uint8_t *targets,uint8_t *fixed,AssScope *out)
{
    size_t nc=run->n_charts;memset(out,0,sizeof *out);out->anchor=out->root=SIZE_MAX;
    if(!nc || selected< -1 || (selected>=0 && (size_t)selected>=nc))return 0;
    size_t *source=ARENA_ALLOC(arena,nc*sizeof *source),*piece=ARENA_ALLOC(arena,nc*sizeof *piece);
    double *area=ARENA_CALLOC(arena,nc,sizeof *area);
    for(size_t c=0;c<nc;c++)source[c]=piece[c]=c;
    for(size_t i=0;i<run->n_rels;i++){
        const AsmRelation *r=run->rels+i;if(!arl_edge(r))continue;
        if(r->a<0 || r->b<0 || (size_t)r->a>=nc || (size_t)r->b>=nc)return 0;
        size_t a=apr_root(source,(size_t)r->a),b=apr_root(source,(size_t)r->b);
        source[a>b?a:b]=a<b?a:b;
        if(AsmChart_registered(run->charts+r->a) && AsmChart_registered(run->charts+r->b)){
            a=apr_root(piece,(size_t)r->a);b=apr_root(piece,(size_t)r->b);piece[a>b?a:b]=a<b?a:b;
        }
    }
    for(size_t c=0;c<nc;c++)if(AsmChart_registered(run->charts+c))area[apr_root(piece,c)]+=run->charts[c].area3d;
    size_t wanted=selected>=0?apr_root(source,(size_t)selected):SIZE_MAX;
    size_t anchor=selected>=0 && AsmChart_registered(run->charts+selected)?(size_t)selected:SIZE_MAX;double best=0;
    if(anchor==SIZE_MAX)for(size_t c=0;c<nc;c++)if(AsmChart_registered(run->charts+c) &&
        (wanted==SIZE_MAX || apr_root(source,c)==wanted) && area[apr_root(piece,c)]>best){
        anchor=c;best=area[apr_root(piece,c)];
    }
    if(anchor==SIZE_MAX)return 0;out->anchor=anchor;out->root=apr_root(source,anchor);
    size_t main_piece=apr_root(piece,anchor);
    for(size_t c=0;c<nc;c++){
        /* Missing charts stay potential targets, but only the chosen
         * represented piece may seed their frontier. Other pieces can
         * share the same source component through a missing branch. */
        targets[c]=(uint8_t)(apr_root(source,c)==out->root &&
            (!AsmChart_registered(run->charts+c) || apr_root(piece,c)==main_piece));
        fixed[c]=(uint8_t)!targets[c];
        if(targets[c]){
            out->charts++;
            if(AsmChart_registered(run->charts+c)){out->represented++;out->represented_area+=run->charts[c].area3d;}
        }
    }
    return out->represented>0;
}

/* Compare actual exterior coordinates, including in-place vertex writes.
 * A field may re-encode a rigid pose without changing its coordinates. */
static void ass_exterior_key(const AsmRun *run,const uint8_t *targets,char key[65])
{
    VesSha256 hash;VesSha256_init(&hash);
    for(size_t c=0;c<run->n_charts;c++)if(!targets[c]){
        const AsmChart *ch=run->charts+c;
        uint64_t state[]={c,ch->nv,ch->nf,ch->flags,AsmChart_registered(ch)};
        VesSha256_update(&hash,state,sizeof state);
        if(AsmChart_registered(ch))for(size_t v=0;v<ch->nv;v++){
            double p[2];AsmChart_point(ch,v,p);VesSha256_update(&hash,p,sizeof p);
        }
    }
    VesSha256_hex(&hash,key);
}

static int ass_resume(AsmRun *run,const char *dir,int write)
{
    char path[2048];if(snprintf(path,sizeof path,"%s/sheet_resume.bin",dir)>=(int)sizeof path)return -1;
    FILE *file=fopen(path,write?"wb":"rb");if(!file)return write?-1:0;
    int okay=1;
    if(write)okay=!run->repair_resume_size || fwrite(run->repair_resume,1,run->repair_resume_size,file)==run->repair_resume_size;
    else{
        okay=!fseek(file,0,SEEK_END);long bytes=okay?ftell(file):-1;
        if(bytes<0 || (size_t)bytes>ASM_REPAIR_PATCH_BYTES || fseek(file,0,SEEK_SET))okay=0;
        if(okay){
            uint8_t *blob=ARENA_ALLOC(run->arena,(size_t)bytes+1);
            okay=fread(blob,1,(size_t)bytes,file)==(size_t)bytes;
            if(okay){run->repair_resume=blob;run->repair_resume_size=(size_t)bytes;}
        }
    }
    if(fclose(file))okay=0;return okay?0:-1;
}

int AsmRepair_sheet_case(const char *input,const char *dir,double seconds,int mode,int selected)
{
    if(!input || !dir || !(seconds>0) || !isfinite(seconds) || mode<0 || mode>4 || selected< -1)return -1;
    double started=ves_clock_sec();Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;
    int rc=-1;char path[2048],before[65],after[65];ves_mkdir(dir);
    if(AsmStore_read_run(input,&run) || !run.continuity_ready || ass_resume(&run,dir,0))goto done;
    size_t nc=run.n_charts;
    uint8_t *targets=ARENA_CALLOC(arena,nc,1),*fixed=ARENA_CALLOC(arena,nc,1),*present=ARENA_CALLOC(arena,nc,1);
    AssScope scope;
    if(!ass_scope(arena,&run,selected,targets,fixed,&scope))goto done;
    /* A cavity can be absent from the selected-source component precisely
     * because all its original boundary observations were deferred. Make
     * missing charts available to the boundary scheduler, which requires
     * two distinct represented neighbors in the selected growing piece.
     * All represented exterior charts remain fixed and fully audited. */
    if(mode==4)for(size_t c=0;c<nc;c++)if(!AsmChart_registered(run.charts+c) && AsmChart_in_layout(run.charts+c)){
        if(!targets[c])scope.charts++;
        targets[c]=1;fixed[c]=0;
    }
    for(size_t c=0;c<nc;c++)present[c]=(uint8_t)AsmChart_registered(run.charts+c);
    ass_exterior_key(&run,targets,before);
    fprintf(stderr,"[sheet scope] anchor %zu, required region %zu: %zu represented / %zu source charts, %.9g vox2; complete exterior retained\n",
            scope.anchor,scope.root,scope.represented,scope.charts,scope.represented_area);
    double load_seconds=ves_clock_sec()-started,work_started=ves_clock_sec(),setup_seconds=0;
    if(mode==0){
        if(apf_run_scoped(NULL,dir,seconds,2,-1,8,2,0,0,&run,0,NULL,0,24,targets))goto done;
    }else if(mode==1 || mode==3 || mode==4){
        ArlStats stats={0};
        int result=mode>=3?asi_work_scoped_mode(&run,dir,seconds,&stats,targets,fixed,mode==4):
            arl_work_scoped(&run,dir,seconds,-1,&stats,targets,fixed);
        if(result)goto done;
        setup_seconds=stats.setup_seconds;
    }else{
        AsmRepairOpts policy;AsmRepair_defaults(&policy);policy.compact=1;
        policy.threads=ASM_REGION_REFINE_CONTACT_THREADS;policy.admission_metric_margin=ASM_REGION_REFINE_METRIC_MARGIN;
        policy.admission_targets=targets;policy.fixed_charts=fixed;
        AsmField_threads(policy.threads);Arena_T field_arena=Arena_new();
        AsmField *field=AsmField_new(field_arena,&run);
        if(!field || AsmContacts_refit(field->contacts,field->uv)){Arena_dispose(&field_arena);goto done;}
        setup_seconds=ves_clock_sec()-work_started;ArrStats stats={0};
        int result=arr_work(&run,dir,ves_clock_sec()+seconds,DBL_MIN,&policy,field,&stats);
        Arena_dispose(&field_arena);if(result)goto done;
    }
    double work_seconds=ves_clock_sec()-work_started;
    ass_exterior_key(&run,targets,after);
    if(strcmp(before,after)){fprintf(stderr,"[sheet scope] exterior changed; refusing output\n");goto done;}
    size_t added=0;double added_area=0;
    for(size_t c=0;c<nc;c++){
        int registered=AsmChart_registered(run.charts+c);
        if(present[c] && !registered)goto done;
        if(!present[c] && registered){if(!targets[c])goto done;added++;added_area+=run.charts[c].area3d;}
    }
    if(ass_resume(&run,dir,1))goto done;
    AsmAuditStats audit={0};double finalize=ves_clock_sec();
    if(added){
        snprintf(path,sizeof path,"%s/proposal.asr",dir);
        if(AsmStore_write_run(path,&run) || AsmAudit_checkpoint(&run,dir,&audit))goto done;
    }
    snprintf(path,sizeof path,"%s/sheet_repair.json",dir);FILE *report=fopen(path,"wb");if(!report)goto done;
    int okay=fprintf(report,"{\"schema\":\"native-scoped-sheet-repair-v1\",\"mode\":\"%s\",\"anchor_chart\":%zu,\"required_region\":%zu,"
        "\"scope_charts\":%zu,\"represented_charts_before\":%zu,\"represented_area_before\":%.17g,"
        "\"admitted_charts\":%zu,\"added_source_area\":%.17g,\"exterior_unchanged\":true,\"exterior_uv_sha256\":\"%s\","
        "\"previously_represented_retained\":true,\"complete_collision_context\":true,\"connected_required_front_only\":%s,\"work_budget_seconds\":%.17g,"
        "\"load_seconds\":%.17g,\"setup_seconds_measured\":%s,\"setup_seconds\":%.17g,\"work_and_setup_seconds\":%.17g,"
        "\"finalize_seconds\":%.17g,\"wall_seconds\":%.17g,\"audit_performed\":%s,\"geometry_qualified\":%s}\n",
        mode==0?"growth":mode==1?"loops":mode==3?"sources":mode==4?"boundaries":"neighborhoods",scope.anchor,scope.root,scope.charts,scope.represented,scope.represented_area,
        added,added_area,before,mode==4?"false":"true",seconds,load_seconds,mode==0?"false":"true",setup_seconds,work_seconds,ves_clock_sec()-finalize,ves_clock_sec()-started,
        added?"true":"false",audit.geometry_qualified?"true":"false")>=0;
    if(fclose(report))okay=0;if(okay)rc=0;
done:
    Arena_dispose(&arena);return rc;
}
