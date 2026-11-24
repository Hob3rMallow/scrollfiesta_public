/* (2026-11-02, vesuvius-c-4c) apc_feasible against the full sweep it replaces: one 20,000-face repair solved with the
 * probes serial (VesPool 1 core) and pooled (4 cores), every probe audited against apc_constraints(p,0) <= 1. The two
 * results must be bit-identical, no probe may disagree with its sweep, and the pooled solve must have borrowed. */
static int apc_probe_control(void)
{
    enum { N=101, NV=N*N, NF=2*(N-1)*(N-1) };
    float *xyz=(float *)malloc(3*NV*sizeof *xyz),*uv=(float *)malloc(2*NV*sizeof *uv);
    int32_t *faces=(int32_t *)malloc(3*NF*sizeof *faces);double *first=(double *)malloc(2*NV*sizeof *first);
    int fails=0;
    if(!xyz || !uv || !faces || !first){free(xyz);free(uv);free(faces);free(first);fprintf(stderr,"  feasibility probes: FAIL (allocation)\n");return 1;}
    for(int y=0;y<N;y++)for(int x=0;x<N;x++){int v=y*N+x;double angle=.008*x;
        xyz[3*v]=(float)(sin(angle)/.008);xyz[3*v+1]=(float)y;xyz[3*v+2]=(float)((1-cos(angle))/.008);
        uv[2*v]=(float)(x+1.4*sin(3.141592653589793*x/(N-1))*sin(3.141592653589793*y/(N-1)));uv[2*v+1]=(float)y;
        if(x+1<N && y+1<N){int at=6*(y*(N-1)+x);int32_t tri[]={v,v+1,v+N+1,v,v+N+1,v+N};memcpy(faces+at,tri,sizeof tri);}}
    int saved_cores=VesPool_cores(),saved_audit=apc_probe_audit,saved_force=apr_pool_selftest_force;apc_probe_audit=1;apr_pool_selftest_force=1;
    long long before[APC_PROBE_COUNTS],after[APC_PROBE_COUNTS],pooled_before=0,loops_before=apr_pool_runs;AsmRepair_probe_counts(before);
    for(int pass=0;pass<2 && !fails;pass++){
        VesPool_configure(pass?4:1);
        if(pass){long long c[APC_PROBE_COUNTS];AsmRepair_probe_counts(c);pooled_before=c[2];}
        Arena_T arena=Arena_new();AsmChart chart={0};chart.id=0;chart.parent=-1;chart.nv=NV;chart.nf=NF;chart.xyz=xyz;chart.uv=uv;
        chart.faces=faces;chart.placed=1;chart.placement_state=ASM_PLACE_ROOT;
        AsmRun run={0};run.arena=arena;run.charts=&chart;run.n_charts=1;
        AsmRepairOpts opts;AsmRepair_defaults(&opts);opts.iterations=3;AsmRepairStats st;
        if(AsmRepair_run(&run,&opts,NULL,&st) || !chart.placed_uv)fails++;
        else if(!pass)memcpy(first,chart.placed_uv,2*NV*sizeof *first);
        else if(memcmp(first,chart.placed_uv,2*NV*sizeof *first))fails++;
        Arena_dispose(&arena);
    }
    AsmRepair_probe_counts(after);
    VesPool_configure(saved_cores);apc_probe_audit=saved_audit;apr_pool_selftest_force=saved_force;
    long long probes=after[0]-before[0],audited=after[3]-before[3],mismatches=after[4]-before[4],pooled=after[2]-pooled_before;
    long long cuts=after[5]-before[5],cuts_audited=after[6]-before[6],cut_mismatches=after[7]-before[7],loops=apr_pool_runs-loops_before;
    if(!(audited>0) || audited!=probes || mismatches || !(pooled>0) || !(cuts_audited>0) || cuts_audited!=cuts || cut_mismatches || !(loops>0))fails++;
    fprintf(stderr,"  probes, cut sweeps and face loops pooled vs serial (%d faces, serial and pooled solves bit-identical): %lld probes, "
        "%lld last-violator exits, %lld pooled, %lld mismatches; %lld cut sweeps, %lld mismatches; %lld pooled face loops: %s\n",NF,probes,
        after[1]-before[1],pooled,mismatches,cuts,cut_mismatches,loops,fails?"FAIL":"ok");
    free(xyz);free(uv);free(faces);free(first);
    return fails;
}
