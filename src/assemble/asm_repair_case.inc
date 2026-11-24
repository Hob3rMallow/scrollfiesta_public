/* Small, versioned binary interchange for differential tests. The normal
 * executable and tests call the same apr_schedule/apr_solve implementation. */
static int apr_case(const char *input,const char *output,int iterations,int clearance_iterations,int clearance_method,int closure_iterations,int restoration_only,double grid_step)
{
    if(!input || !output || !strcmp(input,output) || iterations<0 || iterations>256 || clearance_iterations<0 || clearance_iterations>256 || clearance_method<0 || clearance_method>3 || closure_iterations<0 || closure_iterations>256)return -1;
    FILE *fp=fopen(input,"rb");if(!fp)return -1;
    Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;AsmField *field=NULL;
    int rc=-1;char magic[8];uint64_t head[3];uint8_t *fixed=NULL;size_t remaining=0;
    if(fseek(fp,0,SEEK_END))goto done;long bytes=ftell(fp);
    if(bytes<32 || bytes>512*1024*1024 || fseek(fp,0,SEEK_SET))goto done;remaining=(size_t)bytes;
#define APC_READ(ptr,count) do{size_t amount=(size_t)(count);if(amount>remaining/sizeof *(ptr) || fread((ptr),sizeof *(ptr),amount,fp)!=amount)goto done;remaining-=amount*sizeof *(ptr);}while(0)
    APC_READ(magic,8);APC_READ(head,3);
    if(memcmp(magic,"ASMCSP01",8) || !head[0] || head[0]>INT32_MAX || head[1]>INT32_MAX || head[2]>INT32_MAX ||
        head[0]>remaining/24 || head[1]>remaining/24 || head[2]>remaining/104)goto done;
    run.n_charts=(size_t)head[0];run.charts=ARENA_CALLOC(arena,run.n_charts,sizeof(AsmChart));fixed=ARENA_CALLOC(arena,run.n_charts,1);
    for(size_t c=0;c<run.n_charts;c++){
        uint64_t sizes[3];APC_READ(sizes,3);
        if(!sizes[0] || !sizes[1] || sizes[0]>INT32_MAX || sizes[1]>INT32_MAX || sizes[2]>1)goto done;
        if(sizes[0]*28+sizes[1]*12>remaining)goto done;
        AsmChart *chart=run.charts+c;chart->id=(int32_t)c;chart->parent=-1;chart->component=(int32_t)c;
        chart->nv=(size_t)sizes[0];chart->nf=(size_t)sizes[1];fixed[c]=(uint8_t)sizes[2];
        chart->xyz=ARENA_ALLOC(arena,3*chart->nv*sizeof(float));chart->faces=ARENA_ALLOC(arena,3*chart->nf*sizeof(int32_t));
        chart->uv=ARENA_ALLOC(arena,2*chart->nv*sizeof(float));chart->placed_uv=ARENA_ALLOC(arena,2*chart->nv*sizeof(double));
        APC_READ(chart->xyz,3*chart->nv);APC_READ(chart->faces,3*chart->nf);APC_READ(chart->placed_uv,2*chart->nv);
        for(size_t v=0;v<2*chart->nv;v++)chart->uv[v]=(float)chart->placed_uv[v];
        chart->placed=1;chart->placement_state=ASM_PLACE_ROOT;
    }
    field=AsmField_new(arena,&run);if(!field)goto done;
    field->n_seams=(size_t)head[1];field->n_witness=(size_t)head[2];
    field->seams=ARENA_CALLOC(arena,field->n_seams?field->n_seams:1,sizeof(AsmFieldSeam));
    field->witness=ARENA_CALLOC(arena,field->n_witness?field->n_witness:1,sizeof(AsmWitness));
    size_t at=0;
    for(size_t i=0;i<field->n_seams;i++){
        uint64_t record[3];APC_READ(record,3);
        if(record[0]>=run.n_charts || record[1]>=run.n_charts || record[0]==record[1] || record[2]>field->n_witness-at)goto done;
        AsmFieldSeam *seam=field->seams+i;seam->a=(int32_t)record[0];seam->b=(int32_t)record[1];seam->first=at;seam->count=(size_t)record[2];
        seam->relation=i;seam->complete=seam->parity=seam->source_run=seam->required=1;
        for(size_t k=0;k<seam->count;k++){
            AsmWitness *w=field->witness+at++;APC_READ(w->vertex[0],8);APC_READ(w->coefficient[0],8);APC_READ(&w->weight,1);
            if(!(w->weight>0) || !isfinite(w->weight))goto done;
            for(int side=0;side<2;side++){
                double sum=0,first=0;for(int q=0;q<4;q++){
                    int32_t v=w->vertex[side][q];
                    if(v<0 || (size_t)v>=field->nv || !isfinite(w->coefficient[side][q]))goto done;
                    int32_t c=field->vertex_chart[v];if(c!=seam->a && c!=seam->b)goto done;
                    sum+=w->coefficient[side][q];
                    if(c==seam->a)first+=w->coefficient[side][q];
                }
                if(fabs(sum)>1e-10 || fabs(fabs(first)-1)>1e-10)goto done;
            }
            w->valid=w->required=1;
        }
    }
    if(at!=field->n_witness || fgetc(fp)!=EOF || ferror(fp))goto done;
    if(fclose(fp)){fp=NULL;goto done;}fp=NULL;
    AsmRepairOpts opts;AsmRepair_defaults(&opts);opts.iterations=iterations;opts.fixed_charts=fixed;opts.regional=opts.admission=0;opts.clearance_iterations=clearance_iterations;
    opts.clearance_method=clearance_method;
    opts.closure_iterations=closure_iterations;
    opts.restoration_only=restoration_only;
    opts.restoration_grid_step=grid_step;
    AsmRepairStats stats={0};stats.first_metric_chart=-1;if(apr_schedule(field,&opts,&stats))goto done;
    fp=fopen(output,"wb");if(!fp)goto done;
    uint64_t sizes[2]={(uint64_t)field->nv,(uint64_t)field->nf};
    int ok=fwrite("ASMCUV01",1,8,fp)==8 && fwrite(sizes,sizeof(uint64_t),2,fp)==2 &&
        fwrite(field->xyz,sizeof(float),3*field->nv,fp)==3*field->nv && fwrite(field->faces,sizeof(int32_t),3*field->nf,fp)==3*field->nf &&
        fwrite(field->uv,sizeof(double),2*field->nv,fp)==2*field->nv;
    if(fclose(fp))ok=0;fp=NULL;if(!ok)goto done;
    char path[2048];if(snprintf(path,sizeof path,"%s.json",output)>=(int)sizeof path)goto done;
    fp=fopen(path,"wb");if(!fp)goto done;
    ok=fprintf(fp,"{\"energy_before\":%.17g,\"energy_after\":%.17g,\"overlap_before\":%.17g,\"overlap_after\":%.17g,\"contacts_before\":%zu,\"contacts_after\":%zu,\"constrained_steps\":%zu,\"accepted_rigid\":%zu,\"accepted_deformation\":%zu,\"clearance_steps\":%zu,\"closure_steps\":%zu,\"post_closure_clearance_steps\":%zu,\"restoration_steps\":%zu,\"restoration_trials\":%zu,\"restoration_skipped_contacts\":%zu,\"restoration_levels\":%zu,\"restoration_max_coordinates\":%zu,\"restoration_grid_step\":%.17g,\"stretch_levels\":%zu,\"stretch_steps\":%zu,\"stretch_pressure_increases\":%zu,\"initialization_trials\":%zu,\"initialization_steps\":%zu,\"initialization_constraints\":%zu,\"initialization_separated\":%zu,\"forest_trials\":%zu,\"forest_initialized\":%zu,\"forest_entry_restarts\":%zu}\n",
        stats.energy_before,stats.energy_after,stats.overlap_before,stats.overlap_after,stats.contacts_before,stats.contacts_after,stats.constrained_steps,stats.accepted_rigid,stats.accepted_deformation,stats.clearance_steps,stats.closure_steps,stats.post_closure_clearance_steps,stats.restoration_steps,stats.restoration_trials,stats.restoration_skipped_contacts,stats.restoration_levels,stats.restoration_max_coordinates,grid_step,stats.stretch_levels,stats.stretch_steps,stats.stretch_pressure_increases,stats.initialization_trials,stats.initialization_steps,stats.initialization_constraints,stats.initialization_separated,stats.forest_trials,stats.forest_initialized,stats.forest_entry_restarts)>=0;
    if(fclose(fp))ok=0;fp=NULL;if(!ok)goto done;rc=0;
done:
    if(fp)fclose(fp);Arena_dispose(&arena);return rc;
#undef APC_READ
}
int AsmRepair_case(const char *input,const char *output,int iterations,int clearance_iterations,int clearance_method,int closure_iterations)
{return apr_case(input,output,iterations,clearance_iterations,clearance_method,closure_iterations,0,0);}
int AsmRepair_restoration_case(const char *input,const char *output,int iterations,double grid_step,int mode)
{if(!isfinite(grid_step) || grid_step<0 || mode<1 || mode>6)return -1;return apr_case(input,output,iterations,0,0,iterations,mode,grid_step);}

/* The same complete-component admission used by the normal stage six,
 * selectable for diagnosis from a full native checkpoint. */
int AsmRepair_layer_admission_case(const char *input,const char *dir,int chart,int iterations,
                                  const AsmPlaceOpts *place,const AsmConflictOpts *conflict)
{
    if(!input || !dir || chart<0 || iterations<0 || iterations>256)return -1;
    Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;int rc=-1;FILE *trace=NULL;char path[2048];
    if(AsmStore_read_run(input,&run) || (size_t)chart>=run.n_charts || AsmChart_registered(run.charts+chart))goto done;
    uint8_t *core=ARENA_CALLOC(arena,run.n_charts,1);core[chart]=1;
    int changed=1;while(changed){changed=0;for(size_t i=0;i<run.n_rels;i++){
        const AsmRelation *r=run.rels+i;if(!apa_source(r) || AsmChart_registered(run.charts+r->a) || AsmChart_registered(run.charts+r->b))continue;
        if(core[r->a]!=core[r->b] && (core[r->a] || core[r->b])){core[r->a]=core[r->b]=1;changed=1;}
    }}
    if(snprintf(path,sizeof path,"%s/admission_trace.jsonl",dir)>=(int)sizeof path)goto done;
    ves_ensure_parent_dir(path);trace=fopen(path,"wb");if(!trace)goto done;
    AsmRepairOpts opts;AsmRepair_defaults(&opts);opts.iterations=iterations;opts.regional=opts.admission=opts.source_trials=0;
    opts.layer_place=place;opts.layer_conflict=conflict;
    if(!iterations)opts.clearance_iterations=opts.closure_iterations=0;
    size_t anchors=0;AsmRepairStats stats={0};const char *reason;
    /* the diagnostic runs the same local-field path as the stage: the incumbent whole field is
     * what the candidate is probed against, and the chart boxes choose its context */
    ApaBox *boxes=ARENA_ALLOC(arena,run.n_charts*sizeof(ApaBox));apa_chart_boxes(&run,boxes);
    AsmField *incumbent=AsmField_new(arena,&run);if(!incumbent)goto done;
    ApaOverlay overlay;memset(&overlay,0,sizeof overlay);overlay.arena=arena;
    ApaReport rep;memset(&rep,0,sizeof rep);
    int accepted=apa_attempt(&run,&opts,core,&anchors,&stats,&reason,trace,boxes,incumbent,&overlay,&rep,0);
    fprintf(trace,"{\"phase\":\"result\",\"seed\":%d,\"accepted\":%s,\"reason\":\"%s\",\"fixed_source_anchors\":%zu,\"admitted_charts\":%zu}\n",chart,accepted?"true":"false",reason,anchors,stats.admitted_charts);
    fprintf(stderr,"[admission case] chart %d: %s (%zu anchors)\n",chart,reason,anchors);
    if(ferror(trace))goto done;if(fclose(trace)){trace=NULL;goto done;}trace=NULL;
    if(accepted){
        snprintf(path,sizeof path,"%s/admitted.asr",dir);if(AsmStore_write_run(path,&run))goto done;
        AsmField *field=AsmField_new(arena,&run);if(!field || AsmField_write(field,dir))goto done;
    }
    rc=0;
done:
    if(trace)fclose(trace);Arena_dispose(&arena);return rc;
}

int AsmRepair_admission_case(const char *input,const char *dir,int chart,int iterations)
{return AsmRepair_layer_admission_case(input,dir,chart,iterations,NULL,NULL);}

int AsmRepair_region_case(const char *input,const char *dir,int chart,int iterations,int component_scope)
{
    if(!input || !dir || chart<0 || iterations<0 || iterations>256 || component_scope<0 || component_scope>1)return -1;
    Arena_T arena=Arena_new();AsmRun run={0};run.arena=arena;int rc=-1;FILE *trace=NULL;char path[2048];
    if(AsmStore_read_run(input,&run) || (size_t)chart>=run.n_charts || !AsmChart_registered(run.charts+chart))goto done;
    AsmField *f=AsmField_new(arena,&run);if(!f)goto done;
    uint8_t *core=ARENA_CALLOC(arena,run.n_charts,1),*fixed=ARENA_ALLOC(arena,run.n_charts);
    size_t count=0;
    if(component_scope){
        size_t *parent=ARENA_ALLOC(arena,run.n_charts*sizeof(size_t));apr_source_components(f,parent);
        size_t root=apr_root(parent,(size_t)chart);
        for(size_t c=0;c<run.n_charts;c++){
            core[c]=(uint8_t)(apr_root(parent,c)==root);
            count+=core[c] && f->vertex_offset[c]!=SIZE_MAX;
        }
    }else count=apr_causal_core(f,(size_t)chart,(size_t)chart,core,ASM_SOURCE_TRIAL_CONTEXT_HOPS);
    for(size_t c=0;c<run.n_charts;c++)fixed[c]=(uint8_t)!core[c];
    if(snprintf(path,sizeof path,"%s/region_trace.jsonl",dir)>=(int)sizeof path)goto done;
    ves_ensure_parent_dir(path);trace=fopen(path,"wb");if(!trace)goto done;
    fprintf(stderr,"[region case] chart %d: %zu moving charts; %s; complete fixed sheet context\n",chart,count,
        component_scope?"complete source component":"causal source core");
    fprintf(trace,"{\"phase\":\"region_scope\",\"seed\":%d,\"scope\":\"%s\",\"moving_charts\":%zu}\n",
        chart,component_scope?"complete_source_component":"causal_core",count);
    apa_trace(f,core,"before_repair",trace);
    AsmRepairOpts opts;AsmRepair_defaults(&opts);opts.iterations=iterations;opts.fixed_charts=fixed;
    opts.regional=opts.admission=opts.source_trials=0;if(!iterations)opts.clearance_iterations=opts.closure_iterations=0;
    AsmRepairStats stats={0};stats.first_metric_chart=-1;if(apr_solve(f,&opts,&stats))goto done;
    apa_trace(f,core,"after_repair",trace);
    size_t bad=0,failed=0;uint8_t *active=ARENA_CALLOC(arena,f->nf,1);
    for(size_t c=0;c<run.n_charts;c++)if(core[c] && f->face_offset[c]!=SIZE_MAX){
        bad+=!apa_chart_metric(f,c);memset(active+f->face_offset[c],1,run.charts[c].nf);
    }
    for(size_t i=0;i<f->n_seams;i++)if(f->seams[i].required && (core[f->seams[i].a] || core[f->seams[i].b])){
        AsmSeamMeasure m;AsmField_seam(f,i,f->uv,&m);failed+=!m.pass;
    }
    AsmContactStats contacts={0};AsmContacts_active_faces(f->contacts,active);
    if(AsmContacts_measure(f->contacts,f->uv,NULL,NULL,NULL,&contacts))goto done;
    fprintf(trace,"{\"phase\":\"result\",\"seed\":%d,\"moving_charts\":%zu,\"bad_metric_charts\":%zu,\"failed_incident_seams\":%zu,\"contact_pairs\":%zu,\"contact_area\":%.17g,\"qualified_region\":%s,\"clearance_steps\":%zu,\"closure_steps\":%zu,\"post_closure_clearance_steps\":%zu,\"restoration_steps\":%zu,\"restoration_trials\":%zu,\"restoration_skipped_contacts\":%zu,\"restoration_levels\":%zu,\"restoration_max_coordinates\":%zu,\"stretch_levels\":%zu,\"stretch_steps\":%zu,\"stretch_pressure_increases\":%zu,\"initialization_trials\":%zu,\"initialization_steps\":%zu,\"initialization_constraints\":%zu,\"initialization_separated\":%zu,\"forest_trials\":%zu,\"forest_initialized\":%zu,\"forest_entry_restarts\":%zu}\n",
        chart,count,bad,failed,contacts.pairs,contacts.area,bad || failed || contacts.pairs?"false":"true",
        stats.clearance_steps,stats.closure_steps,stats.post_closure_clearance_steps,stats.restoration_steps,stats.restoration_trials,stats.restoration_skipped_contacts,
        stats.restoration_levels,stats.restoration_max_coordinates,stats.stretch_levels,stats.stretch_steps,stats.stretch_pressure_increases,stats.initialization_trials,stats.initialization_steps,stats.initialization_constraints,stats.initialization_separated,stats.forest_trials,stats.forest_initialized,stats.forest_entry_restarts);
    if(ferror(trace))goto done;if(fclose(trace)){trace=NULL;goto done;}trace=NULL;
    if(AsmField_commit(f,&run))goto done;
    snprintf(path,sizeof path,"%s/repaired.asr",dir);if(AsmStore_write_run(path,&run) || AsmField_write(f,dir))goto done;
    rc=0;
done:
    if(trace)fclose(trace);Arena_dispose(&arena);return rc;
}
