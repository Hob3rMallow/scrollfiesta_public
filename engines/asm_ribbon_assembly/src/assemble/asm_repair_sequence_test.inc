static int ags_fixture(Arena_T arena,AsmRun *run)
{
    enum {N=9,NV=N*N,NF=2*(N-1)*(N-1),NC=5};
    memset(run,0,sizeof *run);run->arena=arena;run->n_charts=NC;
    run->charts=ARENA_CALLOC(arena,NC,sizeof *run->charts);
    int32_t *faces=ARENA_ALLOC(arena,3*NF*sizeof *faces);uint8_t *boundary=ARENA_ALLOC(arena,NV);
    for(int y=0;y<N;y++)for(int x=0;x<N;x++){
        int v=y*N+x;boundary[v]=(uint8_t)(!x || !y || x==N-1 || y==N-1);
        if(x+1<N && y+1<N){int32_t tri[]={v,v+1,v+N+1,v,v+N+1,v+N};memcpy(faces+6*(y*(N-1)+x),tri,sizeof tri);}
    }
    for(int c=0;c<NC;c++){
        AsmChart *ch=run->charts+c;ch->id=c;ch->parent=-1;ch->nv=NV;ch->nf=NF;ch->area3d=64;
        ch->xyz=ARENA_ALLOC(arena,3*NV*sizeof *ch->xyz);ch->uv=ARENA_ALLOC(arena,2*NV*sizeof *ch->uv);
        ch->vid=ARENA_ALLOC(arena,NV*sizeof *ch->vid);ch->faces=faces;ch->boundary=boundary;
        for(int y=0;y<N;y++)for(int x=0;x<N;x++){
            int v=y*N+x;ch->vid[v]=v;ch->xyz[3*v]=(float)(10*c+x);ch->xyz[3*v+1]=(float)y;ch->xyz[3*v+2]=0;
            ch->uv[2*v]=(float)x;ch->uv[2*v+1]=(float)y;
        }
        if(c!=1 && c!=4){ch->placed=1;ch->placement_state=ASM_PLACE_ROOT;}
        ch->pose_x=c==0?100:c==2?117.8:c==3?127.8:1000;ch->pose_y=200;
    }
    for(int i=0;i<3;i++){
        AsmRelation r={0};r.a=i==0?0:i==1?2:1;r.b=i==0?1:i==1?3:4;
        r.corr_first=(int32_t)run->n_corr;r.corr_count=N;r.n_corr=N;
        for(int y=0;y<N;y++){AsmCorr w={0};w.va=y*N+N-1;w.vb=y*N;AsmRun_push_corr(run,&w);}
        AsmRun_push_rel(run,&r);
    }
    return AsmContinuity_prepare(run);
}

static int ags_same_file(const char *one,const char *two)
{
    FILE *a=fopen(one,"rb"),*b=fopen(two,"rb");int okay=a && b;
    if(okay)for(;;){
        unsigned char x[4096],y[4096];size_t nx=fread(x,1,sizeof x,a),ny=fread(y,1,sizeof y,b);
        if(nx!=ny || memcmp(x,y,nx)){okay=0;break;}if(!nx)break;
    }
    if(a){if(ferror(a))okay=0;if(fclose(a))okay=0;}
    if(b){if(ferror(b))okay=0;if(fclose(b))okay=0;}return okay;
}

#include "asm_repair_process_regions_test.inc"
#include "asm_repair_region_refine_test.inc"

/* Exercise actual deformation on two different private fields, not just
 * the rigid-only seed fixture. Concurrency must preserve the serial result
 * while the native solver's shared scratch state has exactly one owner. */
static int ags_solver_owner_control(void)
{
    Arena_T arena[4]={0};AsmRun run[4]={{0}};int failures=0,bad=0,k=0;
    char root[256],path[512],one[512],many[512];
    snprintf(root,sizeof root,VES_SELFTEST_DIR "/asm_solver_owner_%d",ves_getpid());ves_mkdir(VES_SELFTEST_DIR);ves_mkdir(root);
    for(int i=0;i<4;i++){
        arena[i]=Arena_new();if(ags_fixture(arena[i],run+i)){failures++;goto done;}
        if(i%2){run[i].charts[2].pose_x-=.2;run[i].charts[3].pose_x-=.2;}
        apr_test_scale(run+i,32);
    }
    AsmField_threads(1);
    {
        AsmField *field=AsmField_new(arena[0],run);AsmRepairOpts request,local;AsmRepair_defaults(&request);
        request.iterations=2;request.deadline=ves_clock_sec()-1;request.admission_solver_deadline=request.deadline;local=request;
        AsmRepairStats stats={0};ApaReport report={0};
        if(!field)failures++;else{
            size_t bytes=2*field->nv*sizeof(double);double *saved=ARENA_ALLOC(arena[0],bytes);memcpy(saved,field->uv,bytes);
            if(apa_solve_owned(field,&local,&request,&stats,&report) || !stats.deadline_reached ||
               request.deadline>request.admission_solver_deadline || memcmp(saved,field->uv,bytes))failures++;
        }
    }
    for(int i=0;i<2;i++){
        snprintf(path,sizeof path,"%s/case_%d",root,i);
        if(apf_run(NULL,path,20,2,-1,8,2,0,0,run+i,ves_clock_sec()+30,NULL,0,0))failures++;
    }
#pragma omp parallel for num_threads(2) reduction(+:bad)
    for(k=2;k<4;k++){
        char output[512];snprintf(output,sizeof output,"%s/case_%d",root,k);
        if(apf_run(NULL,output,20,2,-1,8,2,0,0,run+k,ves_clock_sec()+30,NULL,0,0))bad++;
    }
    failures+=bad;AsmField_threads(24);
    for(int i=0;i<4;i++){
        snprintf(path,sizeof path,"%s/case_%d.asr",root,i);if(AsmStore_write_run(path,run+i))failures++;
        snprintf(path,sizeof path,"%s/case_%d/frontier_admission.csv",root,i);
        FILE *file=fopen(path,"rb");int solved=0;char line[2048];
        if(!file)failures++;else{
            while(fgets(line,sizeof line,file))if(strstr(line,",repair,")){
                char *last=strrchr(line,',');if(!last)continue;*last=0;last=strrchr(line,',');
                if(last && strtod(last+1,NULL)>0)solved=1;
            }
            if(ferror(file))failures++;if(fclose(file))failures++;
        }
        if(!solved)failures++;
        snprintf(path,sizeof path,"%s/case_%d",root,i);failures+=agp_transfer_control(run+i,path);
        AsmField *field=AsmField_new(arena[i],run+i);AsmContactStats contacts={0};
        if(!field || AsmContacts_measure(field->contacts,field->uv,NULL,NULL,NULL,&contacts) || contacts.pairs)failures++;
        else{
            for(size_t c=0;c<run[i].n_charts;c++)if(AsmChart_registered(run[i].charts+c) && !apa_chart_metric(field,c))failures++;
            for(size_t s=0;s<field->n_seams;s++){
                const AsmFieldSeam *seam=field->seams+s;AsmSeamMeasure measure;
                if(seam->required && apa_present(run+i,seam->a,seam->b)){
                    AsmField_seam(field,s,field->uv,&measure);if(!measure.pass)failures++;
                }
            }
        }
    }
    for(int i=0;i<2;i++){
        snprintf(one,sizeof one,"%s/case_%d.asr",root,i);snprintf(many,sizeof many,"%s/case_%d.asr",root,i+2);
        if(!ags_same_file(one,many))failures++;
    }
done:
    AsmField_threads(24);for(int i=0;i<4;i++)if(arena[i])Arena_dispose(arena+i);
    if(!failures)ves_selftest_clean(root);
    fprintf(stderr,"  concurrent private repair solver ownership: %s (%d failures)\n",failures?"FAIL":"ok",failures);return failures;
}

static int ags_fresh_control(void)
{
    Arena_T arena=Arena_new(),after_arena=Arena_new();AsmRun source={0},after={0};after.arena=after_arena;
    int failures=0;char root[256],input[512],output[512],path[512];
    snprintf(root,sizeof root,VES_SELFTEST_DIR "/asm_required_layout_%d",ves_getpid());ves_mkdir(VES_SELFTEST_DIR);ves_mkdir(root);
    if(ags_fixture(arena,&source)){failures++;goto done;}
    source.n_cubes=source.n_charts;source.pile=ARENA_CALLOC(arena,source.n_cubes,sizeof *source.pile);
    for(size_t c=0;c<source.n_charts;c++){
        AsmChart *ch=source.charts+c;ch->cube=(int32_t)c;
        snprintf(source.pile[c].path,sizeof source.pile[c].path,"%s/cube_%zu.vmesh",root,c);
        if(MeshBin_write(source.pile[c].path,ch->xyz,ch->nv,ch->faces,ch->nf,NULL)){failures++;goto done;}
    }
    /* The old chart-0 map is collapsed, and its old placement competes with
     * chart 2. A fresh layout must use the original intrinsic maps instead. */
    source.charts[0].placed_uv=ARENA_CALLOC(arena,2*source.charts[0].nv,sizeof(double));
    snprintf(input,sizeof input,"%s/source.asr",root);snprintf(output,sizeof output,"%s/fresh",root);
    if(AsmStore_write_run(input,&source) || AsmRepair_required_layout_case(input,output,5,128,100)){
        failures++;goto done;
    }
    snprintf(path,sizeof path,"%s/proposal.asr",output);
    if(AsmStore_read_run(path,&after) || after.n_charts!=source.n_charts || after.n_rels!=source.n_rels){failures++;goto done;}
    for(size_t c=0;c<source.n_charts;c++){
        const AsmChart *a=source.charts+c,*b=after.charts+c;
        if(!AsmChart_registered(b) || a->nv!=b->nv || a->nf!=b->nf || a->flags!=b->flags || a->cube!=b->cube ||
           memcmp(a->xyz,b->xyz,3*a->nv*sizeof(float)) || memcmp(a->uv,b->uv,2*a->nv*sizeof(float)) ||
           memcmp(a->faces,b->faces,3*a->nf*sizeof(int32_t)) || memcmp(a->vid,b->vid,a->nv*sizeof *a->vid))failures++;
    }
    for(size_t i=0;i<source.n_rels;i++)if(apa_required_source(source.rels+i)!=apa_required_source(after.rels+i) ||
        source.rels[i].flags!=after.rels[i].flags)failures++;
    snprintf(path,sizeof path,"%s/readback",root);ves_mkdir(path);AsmAuditStats audit={0};
    if(AsmAudit_checkpoint(&after,path,&audit) || !audit.geometry_qualified || audit.fractured_source_regions ||
       audit.source_area!=audit.represented_area || audit.strict_bad_faces || audit.overlapping_pairs)failures++;
    /* One worker and several workers must publish the identical packed
     * geometry and full source audit, despite their private seed frames. */
    {
        char serial[512],parallel[512],one[768],many[768];
        snprintf(serial,sizeof serial,"%s/regions_one",root);snprintf(parallel,sizeof parallel,"%s/regions_many",root);
        if(AsmRepair_required_regions_case(input,serial,180,128,1) ||
           AsmRepair_required_regions_case(input,parallel,180,128,4))failures++;
        const char *names[]={"proposal.asr","stage7_audit.json","stage7_charts.csv","stage7_seams.csv","stage7_contacts.csv","proposal.png"};
        for(size_t i=0;i<sizeof names/sizeof *names;i++){
            snprintf(one,sizeof one,"%s/%s",serial,names[i]);snprintf(many,sizeof many,"%s/%s",parallel,names[i]);
            if(!ags_same_file(one,many))failures++;
        }
        Arena_T check_arena=Arena_new();AsmRun check={0};check.arena=check_arena;
        snprintf(many,sizeof many,"%s/proposal.asr",parallel);snprintf(one,sizeof one,"%s/regions_readback",root);ves_mkdir(one);
        AsmAuditStats verified={0};
        if(AsmStore_read_run(many,&check) || AsmAudit_checkpoint(&check,one,&verified) || !verified.geometry_qualified ||
           verified.source_faces!=640 || verified.represented_faces!=640 || verified.fractured_source_regions ||
           verified.unresolved_present_repair_seams)failures++;
        Arena_dispose(&check_arena);
        if(AsmRepair_required_regions_case(input,parallel,170,128,4)!=-1 ||
           AsmRepair_required_regions_case(input,parallel,180,128,0)!=-1 ||
           AsmRepair_required_regions_case(input,parallel,180,NAN,4)!=-1)failures++;
    }
    snprintf(path,sizeof path,"%s/source_after.asr",root);
    if(AsmStore_write_run(path,&source) || !ags_same_file(input,path))failures++;
done:
    Arena_dispose(&after_arena);Arena_dispose(&arena);
    if(!failures)ves_selftest_clean(root);
    fprintf(stderr,"  native fresh required-region layout and concurrent region replay: %s (%d failures)\n",failures?"FAIL":"ok",failures);return failures;
}

static int ags_automatic_control(void)
{
    Arena_T arena=Arena_new();AsmRun run={0};int failures=0;char root[256],path[512];
    if(ags_fixture(arena,&run)){Arena_dispose(&arena);return 1;}
    snprintf(root,sizeof root,VES_SELFTEST_DIR "/asm_automatic_sequence_%d",ves_getpid());ves_mkdir(VES_SELFTEST_DIR);ves_mkdir(root);
    AgsStep step;AgsStats stats={0};ags_line("neighborhoods 3",&step);
    /* ags_work must create step_00 itself, just as the full-crop replay
     * does. A parser-only control missed this output-directory failure. */
    if(ags_work(&run,root,&step,1,ves_clock_sec()+5,NULL,&stats,NULL) || stats.completed!=1)failures++;
    snprintf(path,sizeof path,"%s/step_00/stage6_repair.json",root);FILE *report=fopen(path,"rb");
    if(!report)failures++;else fclose(report);
    snprintf(path,sizeof path,"%s/step_00/stage6_repaired.vmesh",root);report=fopen(path,"rb");
    if(report){failures++;fclose(report);}
    snprintf(path,sizeof path,"%s/step_00/stage6_progress.asr",root);report=fopen(path,"rb");
    if(report){failures++;fclose(report);}
    for(size_t c=0;c<run.n_charts;c++)if(!AsmChart_registered(run.charts+c))failures++;
    fprintf(stderr,"  normal automatic repair replay without chart IDs or precreated step directory: %s\n",failures?"FAIL":"ok");
    if(!failures)ves_selftest_clean(root);
    Arena_dispose(&arena);return failures;
}

static int ags_selftest(void)
{
    int failures=ags_fresh_control()+ags_solver_owner_control()+agp_process_selftest()+arr_selftest()+ags_automatic_control();AgsStep step;
    const char *bad[]={"", "frontier 1 2 all 2", "frontier nan 2 required-first 2", "frontier 1 257 required-first 2",
        "frontier 1 2 required-first 4", "frontier 1 2 required-first 2 extra", "joint -1 none 1 2 2",
        "joint 1 1 1 2 2", "joint 1 2, 1 2 2", "joint 1 none -1 2 2", "joint 1 none 1x 2 2",
        "joint 9999999999999999999999999999 none 1 2 2", "neighborhoods nan", "neighborhoods 0", "neighborhoods 5 extra"};
    for(size_t i=0;i<sizeof bad/sizeof *bad;i++)failures+=ags_line(bad[i],&step)!=0;
    failures+=!ags_line("joint 1 2 5 8 2",&step) || !step.joint || step.chart!=1 || strcmp(step.moving,"2");
    failures+=!ags_line("joint 3112 2268,3049,3114,3978,3980,4840,4844,3921,4772,4919,3987,5643,3872,4068 120 64 0",&step) ||
        !step.joint || step.chart!=3112 || strcmp(step.moving,"2268,3049,3114,3978,3980,4840,4844,3921,4772,4919,3987,5643,3872,4068");
    failures+=!ags_line("frontier 5 2 required-first 2",&step) || step.joint || step.policy!=8;
    failures+=!ags_line("neighborhoods 15",&step) || step.joint!=2 || step.seconds!=15;
    Arena_T arena=Arena_new(),roundtrip=Arena_new();AsmRun direct={0},serial={0},loaded={0};loaded.arena=roundtrip;
    if(ags_fixture(arena,&direct) || ags_fixture(arena,&serial)){failures++;goto done;}
    apr_test_scale(&direct,32);apr_test_scale(&serial,32);
    AgsStep plan[2];ags_line("joint 1 2 5 8 2",plan);ags_line("frontier 5 2 required-first 2",plan+1);
    char root[256],path[512],other[512],checkpoint[512];snprintf(root,sizeof root,VES_SELFTEST_DIR "/asm_sequence_%d",ves_getpid());
    ves_mkdir(VES_SELFTEST_DIR);ves_mkdir(root);
    AgsStats stats;AsmChart original[5];memcpy(original,direct.charts,sizeof original);
    if(ags_work(&direct,root,plan,2,ves_clock_sec()-1,NULL,&stats,NULL) || stats.completed || !stats.expired || memcmp(original,direct.charts,sizeof original))failures++;
    snprintf(path,sizeof path,"%s/direct",root);ves_mkdir(path);
    if(ags_work(&direct,path,plan,2,ves_clock_sec()+15,NULL,&stats,NULL) || stats.completed!=2 || stats.expired){failures++;goto done;}
    for(size_t c=0;c<5;c++)if(!AsmChart_registered(direct.charts+c))failures++;
    double before[2],after[2];AsmChart_point(original+2,0,before);AsmChart_point(direct.charts+2,0,after);
    if(hypot(after[0]-before[0],after[1]-before[1])<=1e-5)failures++;
    snprintf(path,sizeof path,"%s/serial_joint",root);
    if(ajf_run(NULL,path,1,"2",5,8,2,&serial,ves_clock_sec()+15,0)){failures++;goto done;}
    snprintf(checkpoint,sizeof checkpoint,"%s/intermediate.asr",root);
    if(AsmStore_write_run(checkpoint,&serial) || AsmStore_read_run(checkpoint,&loaded)){failures++;goto done;}
    snprintf(path,sizeof path,"%s/serial_frontier",root);
    if(apf_run(NULL,path,5,2,-1,8,2,0,0,&loaded,ves_clock_sec()+15,NULL,0,24)){failures++;goto done;}
    snprintf(path,sizeof path,"%s/direct.asr",root);snprintf(other,sizeof other,"%s/serial.asr",root);
    if(AsmStore_write_run(path,&direct) || AsmStore_write_run(other,&loaded) || !ags_same_file(path,other))failures++;
    AsmField *field=AsmField_new(arena,&direct);AsmContactStats contacts={0};
    if(!field || AsmContacts_measure(field->contacts,field->uv,NULL,NULL,NULL,&contacts) || contacts.pairs)failures++;
    else{
        for(size_t c=0;c<5;c++)if(!apa_chart_metric(field,c))failures++;
        for(size_t i=0;i<field->n_seams;i++){AsmSeamMeasure m;AsmField_seam(field,i,field->uv,&m);if(!m.pass)failures++;}
    }
    snprintf(path,sizeof path,"%s/direct/step_00/proposal.asr",root);FILE *unexpected=fopen(path,"rb");
    if(unexpected){failures++;fclose(unexpected);}
    snprintf(path,sizeof path,"%s/direct/step_01/stage7_audit.json",root);unexpected=fopen(path,"rb");
    if(unexpected){failures++;fclose(unexpected);}
    snprintf(path,sizeof path,"%s/plan.txt",root);FILE *file=fopen(path,"wb");
    if(!file)failures++;else{
        fputs("# bounded native sequence\n\njoint 1 2 5 8 2\nfrontier 5 2 required-first 2\n",file);fclose(file);
        AgsStep *parsed=ARENA_ALLOC(arena,AGS_MAX_STEPS*sizeof *parsed);size_t n=0;
        if(ags_read(path,parsed,&n) || n!=2 || memcmp(parsed,plan,sizeof plan))failures++;
        file=fopen(path,"wb");if(!file)failures++;else{
            for(size_t i=0;i<=AGS_MAX_STEPS;i++)fputs("frontier 5 2 required-first 2\n",file);fclose(file);
            if(!ags_read(path,parsed,&n))failures++;
        }
    }
done:
    Arena_dispose(&roundtrip);Arena_dispose(&arena);
    if(!failures)ves_selftest_clean(root);     /* any goto before root is set counted a failure */
    fprintf(stderr,"  native repair sequence: %s (%d failures)\n",failures?"FAIL":"ok",failures);return failures;
}
