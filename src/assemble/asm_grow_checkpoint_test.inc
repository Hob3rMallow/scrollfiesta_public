static int agc_test_fixture(AsmRun *run,const char *dir,int checkpointed)
{
    enum{K=21};char path[1024];ves_mkdir(dir);
    for(int c=0;c<2;c++){
        AsmChart ch;agj_test_grid(run->arena,&ch,K,40,30,(float)(30+21*c),0,1,1,400*c,0);
        ch.id=c;ch.parent=-1;ch.area3d=400;
        ch.vid=ARENA_CALLOC(run->arena,ch.nv,sizeof *ch.vid);
        for(size_t v=0;v<ch.nv;v++)ch.vid[v]=(int32_t)v;
        ch.nrm=ARENA_CALLOC(run->arena,3*ch.nv,sizeof(float));ch.boundary=ARENA_CALLOC(run->arena,ch.nv,1);
        for(int y=0;y<K;y++)for(int x=0;x<K;x++){
            size_t v=(size_t)y*K+x;ch.nrm[3*v]=1;
            ch.boundary[v]=(uint8_t)(x==0||x==K-1||y==0||y==K-1||
                ((x==7||x==13)&&y>=7&&y<=13)||((y==7||y==13)&&x>=7&&x<=13));
        }
        size_t nf=0;
        for(size_t t=0;t<ch.nf;t++){
            int32_t v=ch.faces[3*t];int x=v%K,y=v/K;
            if(x>=7&&x<13&&y>=7&&y<13)continue;
            memcpy(ch.faces+3*nf++,ch.faces+3*t,3*sizeof(int32_t));
        }
        ch.nf=nf;AsmRun_push_chart(run,&ch);
    }
    run->chart_layer_d=ARENA_CALLOC(run->arena,2,sizeof(double));run->chart_layer_d[0]=run->chart_layer_d[1]=12;
    snprintf(path,sizeof path,"%s/region_pack.csv",dir);FILE *f=fopen(path,"wb");if(!f)return -1;
    int bad=fprintf(f,"chart,protected_region,du,dv,origin_u,origin_v,cosine,sine,sequence,approx_turn_lo,approx_turn_hi,source_supported_charts,mirror\n"
        "0,0,0,0,0,0,1,0,0,0,1,1,0\n1,1,400,0,0,0,1,0,1,0,1,1,0\n")<0;
    if(fclose(f))bad=1;
    if(checkpointed){
        AgcHeader h={0};agc_abi(&h);h.bytes=sizeof h;snprintf(h.identity,sizeof h.identity,"checkpoint-selftest");
        run->repair_resume=ARENA_ALLOC(run->arena,sizeof h);run->repair_resume_size=sizeof h;memcpy(run->repair_resume,&h,sizeof h);
    }
    return bad?-1:0;
}
static int agc_test_same_file(const char *a,const char *b)
{
    FILE *fa=fopen(a,"rb"),*fb=fopen(b,"rb");int same=1;uint8_t aa[4096],bb[4096];
    if(!fa||!fb){same=!fa&&!fb;goto done;}
    for(;;){size_t na=fread(aa,1,sizeof aa,fa),nb=fread(bb,1,sizeof bb,fb);
        if(na!=nb||memcmp(aa,bb,na)){same=0;break;}if(!na)break;}
    if(ferror(fa)||ferror(fb))same=0;
done:if(fa)fclose(fa);if(fb)fclose(fb);return same;
}
#include "asm_grow_absorption_checkpoint_test.inc"
static int agc_selftest(void)
{
    char dir[512],reference[700],restart[700],path[1024],other[1024];int fails=0;
    if(ves_selftest_dir(dir,sizeof dir,"grow_checkpoint"))return 1;
    snprintf(reference,sizeof reference,"%s/reference",dir);snprintf(restart,sizeof restart,"%s/restart",dir);
    ZarrU8 ct={0},prob={0};ApgEvidence ev={0};uint8_t *vol=malloc((size_t)128*128*128);
    if(!vol)return 1;
    for(int channel=0;channel<2;channel++){
        for(int z=0;z<128;z++){
            double p=exp(-(double)(z-40)*(z-40)/(2*1.5*1.5));uint8_t value=(uint8_t)lrint(channel?60+80*p:70*p);
            memset(vol+(size_t)z*128*128,value,128*128);
        }
        snprintf(path,sizeof path,"%s/%s.zarr",dir,channel?"ct":"prob");
        if(apg_test_zarr(path,vol)||ZarrU8_open(channel?&ct:&prob,path)){fails++;goto done;}
    }
    ev.ct=&ct;ev.prob=&prob;
    fails+=agc_absorption_selftest(&ev);if(fails)goto done;
    for(int targeted=0;targeted<2;targeted++){
    char resume_identity[65]="checkpoint-selftest";
    snprintf(reference,sizeof reference,"%s/reference%d",dir,targeted);snprintf(restart,sizeof restart,"%s/restart%d",dir,targeted);
    AgtSample samples[64]={0};AgtTargetIn tin={0};tin.s=samples;tin.n=64;tin.voxel_um=8;
    snprintf(tin.candidate,sizeof tin.candidate,"checkpoint-selftest");
    tin.rect[0]=tin.rect[1]=-5;tin.rect[2]=tin.rect[3]=25;
    for(int y=0;y<8;y++)for(int x=0;x<8;x++){
        AgtSample *s=samples+8*y+x;s->u=2*x;s->v=2*y;s->p[0]=40;s->p[1]=30+2*y;s->p[2]=30+2*x;s->n[0]=1;
        s->chart=s->vert=-1;
    }
    const AgtTargetIn *target=targeted?&tin:NULL;
    {
        AsmRun run={0};run.arena=Arena_new();double w=500,h=20;size_t regions=0;
        int bad=agc_test_fixture(&run,reference,0)||alf_run_growjoin(&run,reference,&ev,32,&w,&h,&regions,target)||
                AsmField_write_run(&run,reference);
        Arena_dispose(&run.arena);if(bad){fails++;goto done;}
    }
    {
        const int phases[]={AGC_LOAD,AGC_JOIN,AGC_SOLID,AGC_BIRTHS,AGC_GROWTH,AGC_JOIN,AGC_SOLID,AGC_BIRTHS,AGC_FINAL};
        const int rounds[]={0,0,0,0,1,1,1,1,-1};size_t generated=0;
        for(size_t attempt=0;attempt<=sizeof phases/sizeof phases[0];attempt++){
            AsmRun run={0};run.arena=Arena_new();AgcHeader header={0};double w=500,h=20;size_t regions=0;
            int bad=attempt?agc_open(restart,resume_identity,&run,&header)!=1:agc_test_fixture(&run,restart,1);
            if(!bad&&attempt){
                w=header.width;h=header.height;generated+=header.n_surf;
                bad|=header.phase!=phases[attempt-1];
                if(header.phase==AGC_GROWTH){
                    snprintf(resume_identity,sizeof resume_identity,"checkpoint-migrated-selftest");
                    bad|=agc_adopt_growth_identity(&run,&header,resume_identity)!=0;
                    AgcHeader verify;bad|=agc_header(&run,&verify)!=0 || strcmp(verify.identity,resume_identity)!=0;
                }else bad|=agc_adopt_growth_identity(&run,&header,"must-not-migrate")!=-1;
                if(header.phase==AGC_SOLID && header.round==1){  /* (2026-10-28) an exact parent's migration at any phase */
                    AgcHeader stale=header;stale.round++;
                    bad|=agc_adopt_identity(&run,&stale,"must-not-migrate")!=-1;
                    snprintf(resume_identity,sizeof resume_identity,"checkpoint-exact-parent-selftest");
                    bad|=agc_adopt_identity(&run,&header,resume_identity)!=0;
                    AgcHeader verify;bad|=agc_header(&run,&verify)!=0 || strcmp(verify.identity,resume_identity)!=0;
                }
                for(int k=0;k<AGC_LOGS;k++){
                    snprintf(path,sizeof path,"%s/%s",restart,agc_logs[k]);FILE *f=fopen(path,k==AGC_LOGS-1?"wb":"ab");
                    if(!f)bad=1;else{fputs("uncommitted phase output\n",f);fclose(f);}
                }
            }
            int stop=attempt<sizeof phases/sizeof phases[0];
            agc_test_stop_phase=stop?phases[attempt]:-1;agc_test_stop_round=stop?rounds[attempt]:-1;
            int result=bad?-1:alf_run_growjoin(&run,restart,&ev,32,&w,&h,&regions,target);
            if(!bad)bad|=stop?result==0:result!=0;
            if(!bad&&!stop)bad=AsmField_write_run(&run,restart);
            if(!bad)for(int k=0;k<AGC_LOGS;k++){
                snprintf(path,sizeof path,"%s/%s",restart,agc_logs[k]);FILE *f=fopen(path,"rb");char line[4096];
                if(f){while(fgets(line,sizeof line,f))if(strstr(line,"uncommitted phase output"))bad=1;fclose(f);}
            }
            Arena_dispose(&run.arena);
            fprintf(stderr,"  post-assembly checkpoint restart %zu (%s): %s\n",attempt,stop?agc_names[phases[attempt]]:"export",bad?"FAIL":"ok");
            if(bad){fails++;goto done;}
        }
        if(!generated)fails++;
    }
    {
        const char *files[]={"stage6_fill.vmesh","stage6_grow.vmesh","stage6_filled.vmesh","stage6_repaired.vmesh",
            "stage6_fill_chart.i32","stage6_grow_chart.i32","region_pack.csv","grow_rims.csv"};
        for(size_t k=0;k<sizeof files/sizeof files[0];k++){
            snprintf(path,sizeof path,"%s/%s",reference,files[k]);snprintf(other,sizeof other,"%s/%s",restart,files[k]);
            if(!agc_test_same_file(path,other)){fprintf(stderr,"  checkpoint parity FAIL: %s\n",files[k]);fails++;}
        }
        if(targeted){
            const char *suffix[]={".vmesh","_chart.i32","_attr.u8","_pack.csv"};
            for(size_t k=0;k<sizeof suffix/sizeof suffix[0];k++){
                snprintf(path,sizeof path,"%s/target_piece_checkpoint-selftest%s",reference,suffix[k]);
                snprintf(other,sizeof other,"%s/target_piece_checkpoint-selftest%s",restart,suffix[k]);
                FILE *f=fopen(path,"rb");int present=f!=NULL;if(f)fclose(f);
                if(!present||!agc_test_same_file(path,other)){fprintf(stderr,"  checkpoint target parity FAIL: %s\n",suffix[k]);fails++;}
            }
        }
    }
    {
        AsmRun run={0};run.arena=Arena_new();AgcHeader h;
        fails+=agc_open(restart,"wrong-inputs",&run,&h)!=-1;Arena_dispose(&run.arena);
        /* An interrupted temporary write must leave the committed checkpoint readable. */
        snprintf(path,sizeof path,"%s/checkpoints/final.asr.tmp",restart);FILE *f=fopen(path,"wb");
        if(!f)fails++;else{fputs("partial",f);fclose(f);}
        run=(AsmRun){0};run.arena=Arena_new();fails+=agc_open(restart,resume_identity,&run,&h)!=1;Arena_dispose(&run.arena);
        snprintf(path,sizeof path,"%s/checkpoints/final.asr",restart);f=fopen(path,"r+b");
        if(!f)fails++;else{fputc('X',f);fclose(f);}
        run=(AsmRun){0};run.arena=Arena_new();fails+=agc_open(restart,resume_identity,&run,&h)!=-1;Arena_dispose(&run.arena);
    }
    }
done:
    agc_test_stop_phase=agc_test_stop_round=-1;free(vol);ZarrU8_close(&ct);ZarrU8_close(&prob);
    fprintf(stderr,"[checkpoint selftest] phase restarts, generated ownership, exact exports, input mismatch, interrupted write and corruption: %d failures\n",fails);
    if(!fails)(void)ves_selftest_clean(dir);return fails;
}
/* the join rows of one round in a grow_joins.csv (-1: unreadable) */
static long agc_test_round_rows(const char *dir,int round)
{
    char path[1024],line[4096],prefix[16];snprintf(path,sizeof path,"%s/grow_joins.csv",dir);snprintf(prefix,sizeof prefix,"%d,",round);
    FILE *f=fopen(path,"rb");if(!f)return -1;long n=0;
    while(fgets(line,sizeof line,f))n+=!strncmp(line,prefix,strlen(prefix));
    fclose(f);return n;
}
/* (2026-10-27) FINISH: the probe reads only "FINISH <exe>"; the identity with FINISH naming this very executable equals the
 * plain one (another file does not); the same run stopped after round 1's GROWTH and resumed under a plain STOP (the
 * engine's own graceful stop: round 1 completes, then the final fill) is the reference; stopped after round 1's GROWTH and
 * resumed under FINISH (its join fronts dropped; this fixture's round 1 joins nothing), and stopped after round 1's BIRTHS
 * and resumed under FINISH (straight to the final fill), both export byte for byte what the reference exports. */
static int agc_finish_selftest(void)
{
    char dir[512],arm_dir[3][700],path[1024],self[2048];int fails=0;
    if(ves_selftest_dir(dir,sizeof dir,"grow_checkpoint_finish"))return 1;
    snprintf(path,sizeof path,"%s/STOP",dir);FILE *f=fopen(path,"wb");if(f){fputs("stop\n",f);fclose(f);}
    agc_finish_probe(dir);fails+=agc_finish!=0;
    f=fopen(path,"wb");if(f){fputs("FINISH /engines/the_writer\r\n",f);fclose(f);}
    agc_finish_probe(dir);fails+=!agc_finish || strcmp(agc_finish_exe,"/engines/the_writer")!=0;
    remove(path);agc_finish_probe(dir);fails+=agc_finish!=0;
    /* (join_fast_v1) BENCH: the writer named, FINISH off; an empty name is no directive */
    f=fopen(path,"wb");if(f){fputs("BENCH /engines/the_writer\n",f);fclose(f);}
    agc_finish_probe(dir);fails+=!agc_bench || agc_finish || strcmp(agc_finish_exe,"/engines/the_writer")!=0;
    f=fopen(path,"wb");if(f){fputs("BENCH \n",f);fclose(f);}
    agc_finish_probe(dir);fails+=agc_bench || agc_finish;
    remove(path);agc_finish_probe(dir);fails+=agc_bench || agc_finish;
    fprintf(stderr,"  FINISH / BENCH probe: %s\n",fails?"FAIL":"ok");
#ifdef _WIN32
    DWORD sn=GetModuleFileNameA(NULL,self,sizeof self);int have_self=sn>0 && sn<sizeof self;
#else
    ssize_t sn=readlink("/proc/self/exe",self,sizeof self-1);int have_self=sn>0;if(have_self)self[sn]=0;
#endif
    char input[1024],axis[1024],plain[65],named[65];snprintf(input,sizeof input,"%s/input.asr",dir);snprintf(axis,sizeof axis,"%s/axis.csv",dir);
    f=fopen(input,"wb");if(f){for(int k=0;k<128;k++)fputc(k,f);fclose(f);}
    f=fopen(axis,"wb");if(f){fputs("z,y,x\n0,1,2\n",f);fclose(f);}
    int bad=!have_self || agc_identity(input,axis,NULL,NULL,NULL,NULL,NULL,0,1,plain);
    bad=bad || agc_identity_engine(input,axis,NULL,NULL,NULL,NULL,NULL,0,1,self,named) || strcmp(plain,named)!=0;
    bad=bad || agc_identity_engine(input,axis,NULL,NULL,NULL,NULL,NULL,0,1,input,named) || strcmp(plain,named)==0;
    fprintf(stderr,"  FINISH identity (this executable reproduces the key, another file does not): %s\n",bad?"FAIL":"ok");
    fails+=bad;
    ZarrU8 ct={0},prob={0};ApgEvidence ev={0};uint8_t *vol=malloc((size_t)128*128*128);
    if(!vol){fails++;goto done;}
    for(int channel=0;channel<2;channel++){
        for(int z=0;z<128;z++){
            double p=exp(-(double)(z-40)*(z-40)/(2*1.5*1.5));uint8_t value=(uint8_t)lrint(channel?60+80*p:70*p);
            memset(vol+(size_t)z*128*128,value,128*128);
        }
        snprintf(path,sizeof path,"%s/%s.zarr",dir,channel?"ct":"prob");
        if(apg_test_zarr(path,vol)||ZarrU8_open(channel?&ct:&prob,path)){fails++;goto done;}
    }
    ev.ct=&ct;ev.prob=&prob;
    /* arm 0: GROWTH(1) + plain STOP (the reference); arm 1: GROWTH(1) + FINISH; arm 2: BIRTHS(1) + FINISH */
    const int stop_phase[3]={AGC_GROWTH,AGC_GROWTH,AGC_BIRTHS};const char *stop_text[3]={"stop\n","FINISH /engines/a\n","FINISH /engines/a\n"};
    const char *names[3]={"plain","grown","born"};
    bad=0;
    for(int arm=0;arm<3;arm++){
        snprintf(arm_dir[arm],sizeof arm_dir[arm],"%s/%s",dir,names[arm]);
        AsmRun run={0};run.arena=Arena_new();double w=500,h=20;size_t regions=0;
        agc_test_stop_phase=stop_phase[arm];agc_test_stop_round=1;
        bad=bad||agc_test_fixture(&run,arm_dir[arm],1)||alf_run_growjoin(&run,arm_dir[arm],&ev,32,&w,&h,&regions,NULL)==0;
        agc_test_stop_phase=agc_test_stop_round=-1;Arena_dispose(&run.arena);
        snprintf(path,sizeof path,"%s/STOP",arm_dir[arm]);f=fopen(path,"wb");if(f){fputs(stop_text[arm],f);fclose(f);}else bad=1;
    }
    size_t dropped=0;
    for(int arm=0;!bad&&arm<3;arm++){
        AsmRun run={0};run.arena=Arena_new();AgcHeader header={0};size_t regions=0;
        agc_finish_probe(arm_dir[arm]);agc_finish_dropped=0;
        bad=agc_finish!=(arm>0)||agc_open(arm_dir[arm],"checkpoint-selftest",&run,&header)!=1||header.phase!=stop_phase[arm]||header.round!=1;
        double w=header.width,h=header.height;
        bad=bad||alf_run_growjoin(&run,arm_dir[arm],&ev,32,&w,&h,&regions,NULL)!=0||AsmField_write_run(&run,arm_dir[arm]);
        if(arm==1)dropped=agc_finish_dropped;
        agc_finish=0;agc_finish_exe[0]=0;Arena_dispose(&run.arena);
    }
    long rows[3];for(int arm=0;arm<3;arm++)rows[arm]=bad?-1:agc_test_round_rows(arm_dir[arm],1);
    bad=bad||rows[0]<0||rows[1]!=rows[0]||rows[2]!=rows[0];
    const char *files[]={"stage6_fill.vmesh","stage6_grow.vmesh","stage6_filled.vmesh","stage6_repaired.vmesh",
        "stage6_fill_chart.i32","stage6_grow_chart.i32","region_pack.csv","grow_rims.csv","grow_joins.csv"};
    for(int arm=1;!bad&&arm<3;arm++)for(size_t k=0;!bad&&k<sizeof files/sizeof files[0];k++){
        char other[1024];snprintf(path,sizeof path,"%s/%s",arm_dir[0],files[k]);snprintf(other,sizeof other,"%s/%s",arm_dir[arm],files[k]);
        if(!agc_test_same_file(path,other)){fprintf(stderr,"  FINISH parity FAIL (%s): %s\n",names[arm],files[k]);bad=1;}
    }
    fprintf(stderr,"  FINISH resumes after round 1's growth (%zu join front records dropped) and after its births, round-1 join rows "
                    "%ld / %ld (plain STOP resume %ld), exports byte-identical to the plain STOP resume: %s\n",
            dropped,rows[1],rows[2],rows[0],bad?"FAIL":"ok");
    fails+=bad;
    {   /* (2026-10-28) CONTINUE: the fixture run whole (the reference) against the same run ended by a plain STOP after round
         * 0 (its final fill and exports done, latest = the final pass) and continued from round 0's births: the exports and
         * ledgers byte for byte; refused while the STOP is there, and at a births checkpoint of the last round */
        char full[800],cont[800];int cbad=0;
        snprintf(full,sizeof full,"%s/continue_whole",dir);snprintf(cont,sizeof cont,"%s/continue_stopped",dir);
        {
            AsmRun run={0};run.arena=Arena_new();double w=500,h=20;size_t regions=0;
            cbad=agc_test_fixture(&run,full,1)||alf_run_growjoin(&run,full,&ev,32,&w,&h,&regions,NULL)!=0||AsmField_write_run(&run,full);
            Arena_dispose(&run.arena);
        }
        {
            AsmRun run={0};run.arena=Arena_new();double w=500,h=20;size_t regions=0;
            cbad=cbad||agc_test_fixture(&run,cont,1);
            snprintf(path,sizeof path,"%s/STOP",cont);f=fopen(path,"wb");if(f){fputs("stop\n",f);fclose(f);}else cbad=1;
            cbad=cbad||alf_run_growjoin(&run,cont,&ev,32,&w,&h,&regions,NULL)!=0||AsmField_write_run(&run,cont);
            Arena_dispose(&run.arena);
        }
        cbad=cbad||agc_continue_check_dir(cont)!=-1;
        snprintf(path,sizeof path,"%s/STOP",cont);remove(path);
        cbad=cbad||agc_continue_check_dir(cont)!=0;
        int latest_final=0;
        {
            AsmRun run={0};run.arena=Arena_new();AgcHeader header={0};
            latest_final=!cbad && agc_open(cont,"checkpoint-selftest",&run,&header)==1 && header.phase==AGC_FINAL;
            Arena_dispose(&run.arena);
        }
        cbad=cbad||!latest_final;
        {
            AsmRun run={0};run.arena=Arena_new();AgcHeader header={0};size_t regions=0;
            agc_continue=1;
            cbad=cbad||agc_open(cont,"checkpoint-selftest",&run,&header)!=1||header.phase!=AGC_BIRTHS||header.round!=0||
                 !header.final_fill||agc_continue_check_header(&header)!=0;
            double w=header.width,h=header.height;
            cbad=cbad||alf_run_growjoin(&run,cont,&ev,32,&w,&h,&regions,NULL)!=0||AsmField_write_run(&run,cont);
            agc_continue=0;Arena_dispose(&run.arena);
        }
        AgcHeader last={0};last.phase=AGC_BIRTHS;last.final_fill=1;last.round=ASM_GROWJOIN_ROUNDS;
        cbad=cbad||agc_continue_check_header(&last)!=-1;
        for(size_t k=0;!cbad&&k<sizeof files/sizeof files[0];k++){
            char other[1024];snprintf(path,sizeof path,"%s/%s",full,files[k]);snprintf(other,sizeof other,"%s/%s",cont,files[k]);
            if(!agc_test_same_file(path,other)){fprintf(stderr,"  CONTINUE parity FAIL: %s\n",files[k]);cbad=1;}
        }
        fprintf(stderr,"  CONTINUE after a plain STOP's final fill (latest = the final pass, round 0's births resumed, final_fill "
                       "cleared) exports and ledgers byte-identical to the run never stopped; refused with a STOP present and "
                       "at the last round: %s\n",cbad?"FAIL":"ok");
        fails+=cbad;
    }
done:
    agc_finish=0;agc_finish_exe[0]=0;agc_test_stop_phase=agc_test_stop_round=-1;
    free(vol);ZarrU8_close(&ct);ZarrU8_close(&prob);
    fprintf(stderr,"[checkpoint selftest] FINISH probe, identity and resumes without the round's joins: %d failures\n",fails);
    if(!fails)(void)ves_selftest_clean(dir);return fails;
}
